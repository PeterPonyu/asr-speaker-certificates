"""Build decode manifests (one JSON line per utterance).

Fields: utt_id, speaker_id, duration_s, ref_text, wav, corpus, split, condition.

aishell  : lhotse shards (yuekai/aishell on the Hugging Face hub) for the
           official dev (40 speakers) and test (20 speakers) splits. Every
           utterance is cross-checked against the earlier decodes
           (same utterance set, same reference after removing spaces, same
           duration to 1 ms) and the check is written to the manifest dir.
thchs30  : the official THCHS-30 test split (10 speakers, 2,495 utterances).
stcmds   : utterances recovered from the ST-CMDS archive prefix (random member
           order, so the prefix samples utterances across all speakers).
"""
from __future__ import annotations

import os

import argparse
import gzip
import io
import json
import tarfile
from pathlib import Path

import soundfile as sf

ROOT = Path(os.environ.get("ASR_CORPORA", "data/corpora"))
FROZEN = Path(os.environ.get("PREVIOUS_DECODES", "data/previous_decodes"))


def aishell(out: Path, only_split=None):
    yk = ROOT / "downloads" / "yuekai"
    wavroot = ROOT / "aishell1_yuekai"
    wavroot.mkdir(parents=True, exist_ok=True)
    frozen = {}
    for split in ("dev", "test"):
        fp = FROZEN / f"decode_aishell_paraformer_{split}.jsonl"  # optional identity check
        for l in (open(fp) if fp.exists() else []):
            r = json.loads(l)
            frozen[r["utt_id"]] = r
    for split, shards in (("test", ["aishell_cuts_test.00000000"]),
                          ("dev", ["aishell_cuts_dev.00000000"])):  # Amendment 1: first dev shard
        if only_split and split != only_split:
            continue
        check = {"n": 0, "missing_in_frozen": 0, "ref_mismatch": 0, "dur_mismatch": 0}
        with open(out / f"aishell_{split}.jsonl", "w") as fo:
            for sh in shards:
                cuts = {}
                for l in gzip.open(yk / f"{sh}.jsonl.gz", "rt"):
                    c = json.loads(l)
                    src = c["recording"]["sources"][0]["source"]
                    cuts[Path(src).name] = c
                with tarfile.open(yk / f"{sh}.tar.gz", "r|gz") as tf:
                    for m in tf:
                        name = Path(m.name).name
                        if not name.endswith(".wav") or name not in cuts:
                            continue
                        c = cuts[name]
                        sup = c["supervisions"][0]
                        uid = sup["id"]
                        dst = wavroot / split / sup["speaker"] / f"{uid}.wav"
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        if not dst.exists():
                            dst.write_bytes(tf.extractfile(m).read())
                        info = sf.info(str(dst))
                        dur = info.frames / info.samplerate
                        ref = sup["text"].replace(" ", "")
                        check["n"] += 1
                        fr = frozen.get(uid)
                        if fr is None:
                            check["missing_in_frozen"] += 1
                        else:
                            if fr["ref_text"].replace(" ", "") != ref:
                                check["ref_mismatch"] += 1
                            if abs(float(fr["duration_s"]) - dur) > 1e-3:
                                check["dur_mismatch"] += 1
                        fo.write(json.dumps({"utt_id": uid, "speaker_id": sup["speaker"],
                                             "duration_s": round(dur, 4), "ref_text": ref,
                                             "wav": str(dst), "corpus": "aishell1", "split": split,
                                             "condition": "clean"}, ensure_ascii=False) + "\n")
        json.dump(check, open(out / f"aishell_{split}_integrity_check.json", "w"), indent=1)
        print(f"aishell {split} integrity:", check)


def thchs30(out: Path):
    base = Path(os.environ.get("ASR_CORPORA", "data/corpora")) / "thchs30"
    n = 0
    with open(out / "thchs30_test.jsonl", "w") as fo:
        for w in sorted((base / "test").glob("*.wav")):
            trn = base / "data" / (w.name + ".trn")
            if not trn.exists():
                continue
            ref = open(trn, encoding="utf-8").readline().strip().replace(" ", "")
            info = sf.info(str(w))
            spk = w.stem.split("_")[0]
            fo.write(json.dumps({"utt_id": "THCHS_" + w.stem, "speaker_id": spk,
                                 "duration_s": round(info.frames / info.samplerate, 4),
                                 "ref_text": ref, "wav": str(w.resolve()), "corpus": "thchs30",
                                 "split": "test", "condition": "clean"}, ensure_ascii=False) + "\n")
            n += 1
    print("thchs30 utterances:", n)


def stcmds(out: Path):
    arc = ROOT / "downloads" / "stcmds_prefix.tar.gz"
    wavroot = ROOT / "stcmds"
    wavroot.mkdir(parents=True, exist_ok=True)
    texts, wavs = {}, {}
    try:
        with tarfile.open(arc, "r|gz") as tf:
            for m in tf:
                name = Path(m.name).name
                stem, ext = name.rsplit(".", 1) if "." in name else (name, "")
                if ext == "txt":
                    texts[stem] = tf.extractfile(m).read().decode("utf-8").strip()
                elif ext == "wav":
                    dst = wavroot / f"{stem}.wav"
                    if not dst.exists():
                        dst.write_bytes(tf.extractfile(m).read())
                    wavs[stem] = dst
    except (tarfile.ReadError, EOFError, OSError, gzip.BadGzipFile) as e:
        print("prefix ended:", type(e).__name__)
    n = 0
    with open(out / "stcmds.jsonl", "w") as fo:
        for stem in sorted(set(texts) & set(wavs)):
            try:
                info = sf.info(str(wavs[stem]))
            except Exception:
                continue  # last member may be truncated
            spk = stem[8:15]   # participant number + platform letter (Amendment 13)
            fo.write(json.dumps({"utt_id": "STCMDS_" + stem, "speaker_id": spk,
                                 "duration_s": round(info.frames / info.samplerate, 4),
                                 "ref_text": texts[stem].replace(" ", ""), "wav": str(wavs[stem]),
                                 "corpus": "stcmds", "split": "all", "condition": "clean"},
                                ensure_ascii=False) + "\n")
            n += 1
    print("stcmds utterances with text+audio:", n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["aishell", "thchs30", "stcmds"])
    ap.add_argument("--split", default=None)
    ap.add_argument("--out", default="manifests")
    a = ap.parse_args()
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    if a.which == "aishell":
        aishell(o, a.split)
    else:
        {"thchs30": thchs30, "stcmds": stcmds}[a.which](o)
