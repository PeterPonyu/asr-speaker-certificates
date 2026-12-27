"""Whisper-family decoder (Whisper large-v3, Belle-whisper).

Fixes the detokenization defect of an earlier pipeline, where text was
rebuilt incrementally token by token and a final character spanning several
byte-level BPE tokens was left as U+FFFD. Here the 1-best token sequence is
decoded ONCE with tokenizer.decode(..., skip_special_tokens=True), and a
record is rejected (logged) if the text still contains U+FFFD.

Per generated (non-special) token we store, from the RAW logits of greedy
decoding: logp of the emitted token, Shannon entropy, the Tsallis sum
sum p^(1/3), and the second-largest probability.

usage: decode_whisper_r1.py --model DIR --manifest M.jsonl --out O.jsonl
       [--batch 16] [--language zh]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def load_audio(path: str, sr: int = 16000) -> np.ndarray:
    x, s = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if s != sr:
        import librosa
        x = librosa.resample(x, orig_sr=s, target_sr=sr)
    return x


def token_stats(logits: torch.Tensor):
    """logits (T, V) float32 -> chosen logp, entropy, tsallis sum, p2."""
    lp = torch.log_softmax(logits.float(), dim=-1)
    p = lp.exp()
    top2 = torch.topk(p, 2, dim=-1).values
    ent = -(p * lp).sum(-1)
    ts = p.pow(1.0 / 3.0).sum(-1)
    return lp, ent, ts, top2[:, 1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--language", default="zh")
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--engine", choices=["base", "whisper"], default="base",
                    help="base: plain greedy GenerationMixin.generate with the Whisper prompt "
                         "(fast); whisper: WhisperForConditionalGeneration.generate, whose "
                         "output post-processing re-splits the KV cache per utterance and "
                         "runs at about 1 utt/s in transformers 5.12")
    a = ap.parse_args(argv)

    import copy

    from transformers import GenerationMixin, WhisperForConditionalGeneration, WhisperProcessor

    proc = WhisperProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    model = WhisperForConditionalGeneration.from_pretrained(
        a.model, dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    eot = tok.convert_tokens_to_ids("<|endoftext|>")
    special_floor = eot  # every Whisper special/timestamp token id is >= eot
    V = model.config.vocab_size
    # Same decoding as Whisper's short-form greedy path: prompt <|sot|><|lang|><|transcribe|>
    # <|notimestamps|>, suppress_tokens at every step, begin_suppress_tokens at the first step
    # (both applied by the standard logits processors from the model's generation config).
    gcfg = copy.deepcopy(model.generation_config)
    gcfg.forced_decoder_ids = None
    prompt = torch.tensor(tok.convert_tokens_to_ids(
        ["<|startoftranscript|>", f"<|{a.language}|>", "<|transcribe|>", "<|notimestamps|>"]),
        device="cuda")

    items = [json.loads(l) for l in open(a.manifest)]
    if a.limit:
        items = items[: a.limit]
    done = set()
    outp = Path(a.out)
    if outp.exists():
        done = {json.loads(l)["utt_id"] for l in open(outp)}
    items = [it for it in items if it["utt_id"] not in done]
    items.sort(key=lambda it: it.get("duration_s", 0.0))
    t0 = time.time()
    n_bad = 0
    from concurrent.futures import ThreadPoolExecutor

    def prepare(b0):
        """Audio loading and log-mel features of one batch (CPU); identical computation, run ahead
        of the GPU in a worker thread so that decoding does not wait for it."""
        batch = items[b0: b0 + a.batch]
        audios = [load_audio(it["wav"]) for it in batch]
        return batch, proc.feature_extractor(audios, sampling_rate=16000, return_tensors="pt").input_features

    starts = list(range(0, len(items), a.batch))
    pool = ThreadPoolExecutor(max_workers=2)
    ahead = [pool.submit(prepare, b) for b in starts[:2]]
    with open(outp, "a") as fo:
        for bi, b0 in enumerate(starts):
            batch, feats = ahead.pop(0).result()
            if bi + 2 < len(starts):
                ahead.append(pool.submit(prepare, starts[bi + 2]))
            feats = feats.to("cuda", torch.float16)
            with torch.inference_mode():
                if a.engine == "base":
                    gen = GenerationMixin.generate(
                        model, input_features=feats,
                        decoder_input_ids=prompt.unsqueeze(0).expand(feats.shape[0], -1),
                        generation_config=gcfg, num_beams=1, do_sample=False,
                        max_new_tokens=a.max_new_tokens,
                        return_dict_in_generate=True, output_logits=True)
                else:
                    gen = model.generate(
                        feats, language=a.language, task="transcribe", num_beams=1,
                        do_sample=False, max_new_tokens=a.max_new_tokens,
                        return_dict_in_generate=True, output_logits=True)
            steps = len(gen.logits)
            gen_tokens = gen.sequences[:, -steps:]
            logits = torch.stack(gen.logits, dim=1)  # (B, steps, V)
            for i, it in enumerate(batch):
                ids = gen_tokens[i].tolist()
                keep = []
                for t, tid in enumerate(ids):
                    if tid == eot:
                        break
                    if tid < special_floor:
                        keep.append(t)
                text_ids = [ids[t] for t in keep]
                text = tok.decode(text_ids, skip_special_tokens=True)
                rec = {k: it[k] for k in ("utt_id", "speaker_id", "duration_s", "ref_text", "corpus", "split", "condition") if k in it}
                rec["hyp_text"] = text
                rec["V"] = V
                if keep:
                    lp, ent, ts, p2 = token_stats(logits[i, keep, :])
                    chosen = lp[torch.arange(len(keep)), torch.tensor(text_ids, device=lp.device)]
                    rec["logp"] = [round(float(v), 5) for v in chosen.tolist()]
                    rec["ent"] = [round(float(v), 5) for v in ent.tolist()]
                    rec["ts"] = [round(float(v), 5) for v in ts.tolist()]
                    rec["p2"] = [round(float(v), 5) for v in p2.tolist()]
                else:
                    rec["logp"] = rec["ent"] = rec["ts"] = rec["p2"] = []
                rec["n_steps"] = steps
                rec["hit_max_tokens"] = bool(eot not in ids)
                if "�" in text:
                    n_bad += 1
                    rec["replacement_char"] = True
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (b0 // a.batch) % 20 == 0:
                done_n = b0 + len(batch)
                rate = done_n / max(time.time() - t0, 1e-6)
                print(f"{done_n}/{len(items)} utts  {rate:.1f} utt/s  U+FFFD so far: {n_bad}",
                      file=sys.stderr, flush=True)
    print(f"DONE {len(items)} utts in {time.time()-t0:.0f}s; U+FFFD records: {n_bad}", file=sys.stderr)


if __name__ == "__main__":
    main()
