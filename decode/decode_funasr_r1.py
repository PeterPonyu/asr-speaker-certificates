"""FunASR decoder: SeACo-Paraformer-large and SenseVoice-Small.

Both models are run through funasr.AutoModel.generate on explicit batches of
in-memory waveforms; a hook captures the per-token (Paraformer) or per-frame
(SenseVoice CTC) log-posterior tensor that FunASR computes internally, and
the greedy path is replayed exactly as FunASR does to align statistics with
the emitted tokens. For every emitted text token we store the log-probability
of the emitted token, the Shannon entropy, the Tsallis sum sum p^(1/3) and
the second-largest probability.

Paraformer: decoder log-softmax [B, N, V]; tokens = argmax over the first
            pre_token_length positions, minus sos/eos/blank.
SenseVoice: CTC log-softmax [B, T, V]; greedy path = argmax per frame,
            consecutive repeats collapsed, blanks removed; the first four
            output frames carry the language/emotion/event/ITN tags and are
            excluded. A token's statistics are read at the frame (within its
            run) where its posterior is largest. Decoded with use_itn=False.

usage: decode_funasr_r1.py --backbone {paraformer,sensevoice} --model DIR
       --manifest M.jsonl --out O.jsonl [--batch 32]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

TAG_RE = re.compile(r"<\|[^|]*\|>")


def load16k(path: str) -> np.ndarray:
    x, s = sf.read(path, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if s != 16000:
        import librosa
        x = librosa.resample(x, orig_sr=s, target_sr=16000)
    return x


def stats_rows(lp_rows: torch.Tensor):
    """lp_rows (n, V) log-probs -> entropy, tsallis sum, p2 (lists)."""
    p = lp_rows.float().exp()
    ent = -(p * lp_rows.float()).sum(-1)
    ts = p.pow(1.0 / 3.0).sum(-1)
    p2 = torch.topk(p, 2, dim=-1).values[:, 1]
    return ent, ts, p2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["paraformer", "sensevoice"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)

    from funasr import AutoModel
    am = AutoModel(model=a.model, device="cuda", disable_update=True, log_level="ERROR")
    inner = am.model
    tokenizer = am.kwargs["tokenizer"]
    cap = {}

    if a.backbone == "paraformer":
        if hasattr(inner, "_seaco_decode_with_ASF"):  # SeACo-Paraformer
            orig = inner._seaco_decode_with_ASF

            def hooked(encoder_out, encoder_out_lens, pre_acoustic_embeds, pre_token_length, **kw):
                out = orig(encoder_out, encoder_out_lens, pre_acoustic_embeds, pre_token_length, **kw)
                cap["lp"] = out.detach()
                cap["ntok"] = pre_token_length.detach().cpu().tolist()
                return out
            inner._seaco_decode_with_ASF = hooked
        else:  # plain Paraformer: decoder log-softmax from cal_decoder_with_predictor
            orig = inner.cal_decoder_with_predictor

            def hooked(encoder_out, encoder_out_lens, sematic_embeds, ys_pad_lens):
                out = orig(encoder_out, encoder_out_lens, sematic_embeds, ys_pad_lens)
                cap["lp"] = out[0].detach()
                cap["ntok"] = ys_pad_lens.detach().cpu().tolist()
                return out
            inner.cal_decoder_with_predictor = hooked
        skip = {inner.sos, inner.eos, inner.blank_id}
        gen_kw = {}
    else:
        orig_ls = inner.ctc.log_softmax

        def hooked_ls(x):
            out = orig_ls(x)
            cap["lp"] = out.detach()
            return out
        inner.ctc.log_softmax = hooked_ls

        def enc_hook(module, inp, out):
            cap["lens"] = out[1].detach().cpu().tolist()
        inner.encoder.register_forward_hook(enc_hook)
        gen_kw = {"language": "zh", "use_itn": False}

    items = [json.loads(l) for l in open(a.manifest)]
    if a.limit:
        items = items[: a.limit]
    outp = Path(a.out)
    done = {json.loads(l)["utt_id"] for l in open(outp)} if outp.exists() else set()
    items = [it for it in items if it["utt_id"] not in done]
    items.sort(key=lambda it: it.get("duration_s", 0.0))
    t0, n_mis = time.time(), 0
    with open(outp, "a") as fo:
        for b0 in range(0, len(items), a.batch):
            batch = items[b0: b0 + a.batch]
            wavs = [load16k(it["wav"]) for it in batch]
            keys = [it["utt_id"] for it in batch]
            cap.clear()
            with torch.inference_mode():
                res = am.generate(input=wavs, key=keys, batch_size=len(wavs), disable_pbar=True, **gen_kw)
            by_key = {r["key"]: r for r in res}
            lp_all = cap.get("lp")
            V = int(lp_all.shape[-1]) if lp_all is not None else None
            for i, it in enumerate(batch):
                r = by_key.get(it["utt_id"], {})
                rec = {k: it[k] for k in ("utt_id", "speaker_id", "duration_s", "ref_text", "corpus", "split", "condition") if k in it}
                rec["V"] = V
                text_funasr = TAG_RE.sub("", r.get("text", "") or "")
                tok_ids, rows = [], []
                if lp_all is not None:
                    if a.backbone == "paraformer":
                        n = int(cap["ntok"][i])
                        x = lp_all[i, :n, :]
                        ids = x.argmax(-1).tolist()
                        for t, tid in enumerate(ids):
                            if tid not in skip:
                                tok_ids.append(tid)
                                rows.append(t)
                        sel = x[rows] if rows else x[:0]
                    else:
                        T = int(cap["lens"][i])
                        x = lp_all[i, :T, :]
                        path = x.argmax(-1).tolist()
                        t = 4  # skip the four tag frames
                        while t < T:
                            tid = path[t]
                            u = t
                            while u + 1 < T and path[u + 1] == tid:
                                u += 1
                            if tid != inner.blank_id:
                                seg = x[t:u + 1, tid]
                                rows.append(t + int(torch.argmax(seg).item()))
                                tok_ids.append(tid)
                            t = u + 1
                        sel = x[rows] if rows else x[:0]
                if a.backbone == "paraformer":
                    toks = tokenizer.ids2tokens(tok_ids)
                    from funasr.utils import postprocess_utils
                    text_mine = postprocess_utils.sentence_postprocess(toks)[0] if toks else ""
                else:
                    text_mine = TAG_RE.sub("", tokenizer.decode(tok_ids)) if tok_ids else ""
                rec["hyp_text"] = text_funasr
                rec["hyp_text_replay"] = text_mine
                if text_mine.replace(" ", "") != text_funasr.replace(" ", ""):
                    n_mis += 1
                    rec["replay_mismatch"] = True
                if rows:
                    chosen = sel[torch.arange(len(rows)), torch.tensor(tok_ids, device=sel.device)]
                    ent, ts, p2 = stats_rows(sel)
                    rec["logp"] = [round(float(v), 5) for v in chosen.tolist()]
                    rec["ent"] = [round(float(v), 5) for v in ent.tolist()]
                    rec["ts"] = [round(float(v), 5) for v in ts.tolist()]
                    rec["p2"] = [round(float(v), 5) for v in p2.tolist()]
                else:
                    rec["logp"] = rec["ent"] = rec["ts"] = rec["p2"] = []
                fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (b0 // a.batch) % 25 == 0:
                done_n = b0 + len(batch)
                print(f"{done_n}/{len(items)}  {done_n/max(time.time()-t0,1e-6):.1f} utt/s  replay mismatches {n_mis}",
                      file=sys.stderr, flush=True)
    print(f"DONE {len(items)} in {time.time()-t0:.0f}s; replay mismatches {n_mis}", file=sys.stderr)


if __name__ == "__main__":
    main()
