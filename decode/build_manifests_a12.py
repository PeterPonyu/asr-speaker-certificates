"""Decode manifests for the Amendment 12 corpora (protocol/PROTOCOL.md).

commonvoice : Common Voice 17.0 zh-CN dev and test (CC0-1.0). The MP3 clips are read from the two tar shards
              by member name (only *.mp3 basenames are used, so no member can write outside the audio folder),
              converted to 16 kHz mono 16-bit WAV with ffmpeg, and listed with client_id as speaker_id and the
              prompted sentence as reference. Every tsv row must have its clip; the counts are written to
              manifests/commonvoice_integrity.json.
stcmds_full : every utterance of the full ST-CMDS archive with both its audio and its transcript member; the
              utterance ids, speaker ids and text handling are those of decode/build_manifests.py (stcmds).
"""
from __future__ import annotations

import os

import argparse
import csv
import json
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

ROOT = Path(os.environ.get("ASR_CORPORA", "data/corpora"))
MAN = Path(__file__).resolve().parents[1] / "manifests"


def _to_wav(mp3_bytes: bytes, dst: Path) -> bool:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", "pipe:0", "-ac", "1",
                        "-ar", "16000", "-sample_fmt", "s16", str(dst)], input=mp3_bytes, capture_output=True)
    return r.returncode == 0 and dst.exists()


def commonvoice():
    cv = ROOT / "commonvoice17_zhcn"
    integrity = {}
    for split in ("dev", "test"):
        wavdir = cv / "wav" / split
        wavdir.mkdir(parents=True, exist_ok=True)
        rows = list(csv.DictReader(open(cv / f"{split}.tsv", encoding="utf-8"), delimiter="\t",
                                   quoting=csv.QUOTE_NONE))
        want = {Path(r["path"]).name: r for r in rows}
        jobs = []
        with tarfile.open(cv / f"zh-CN_{split}_0.tar", "r") as tf:
            for m in tf:
                name = Path(m.name).name
                if m.isfile() and name.endswith(".mp3") and name in want:
                    dst = wavdir / (name[:-4] + ".wav")
                    if not dst.exists():
                        jobs.append((tf.extractfile(m).read(), dst))
        with ThreadPoolExecutor(16) as ex:
            ok = list(ex.map(lambda j: _to_wav(*j), jobs))
        n = 0
        with open(MAN / f"commonvoice_{split}.jsonl", "w") as fo:
            for name, r in want.items():
                wav = wavdir / (name[:-4] + ".wav")
                if not wav.exists():
                    continue
                info = sf.info(str(wav))
                fo.write(json.dumps({"utt_id": "CV_" + name[:-4], "speaker_id": "CV_" + r["client_id"],
                                     "duration_s": round(info.frames / info.samplerate, 4),
                                     "ref_text": r["sentence"].strip(), "wav": str(wav),
                                     "corpus": "commonvoice", "split": split, "condition": "clean"},
                                    ensure_ascii=False) + "\n")
                n += 1
        integrity[split] = {"tsv_rows": len(rows), "converted_now": int(sum(ok)), "failed_now": len(ok) - int(sum(ok)),
                            "manifest_rows": n, "speakers": len({r["client_id"] for r in rows})}
        print(split, integrity[split], flush=True)
    json.dump(integrity, open(MAN / "commonvoice_integrity.json", "w"), indent=1)


def stcmds_full():
    arc = ROOT / "downloads" / "ST-CMDS-20170001_1-OS.tar.gz"
    wavroot = ROOT / "stcmds"
    wavroot.mkdir(parents=True, exist_ok=True)
    texts, wavs = {}, {}
    with tarfile.open(arc, "r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            name = Path(m.name).name
            stem, ext = name.rsplit(".", 1) if "." in name else (name, "")
            if ext == "txt":
                texts[stem] = tf.extractfile(m).read().decode("utf-8").strip()
            elif ext == "wav":
                dst = wavroot / f"{stem}.wav"
                if not dst.exists():
                    dst.write_bytes(tf.extractfile(m).read())
                wavs[stem] = dst
    n = 0
    with open(MAN / "stcmds_full.jsonl", "w") as fo:
        for stem in sorted(set(texts) & set(wavs)):
            info = sf.info(str(wavs[stem]))
            fo.write(json.dumps({"utt_id": "STCMDS_" + stem, "speaker_id": stem[8:15],   # number + platform letter (Amendment 13)
                                 "duration_s": round(info.frames / info.samplerate, 4),
                                 "ref_text": texts[stem].replace(" ", ""), "wav": str(wavs[stem]),
                                 "corpus": "stcmds", "split": "all", "condition": "clean"}, ensure_ascii=False) + "\n")
            n += 1
    out = {"audio": len(wavs), "text": len(texts), "both": n, "speakers": len({s[8:15] for s in set(texts) & set(wavs)})}
    json.dump(out, open(MAN / "stcmds_full_integrity.json", "w"), indent=1)
    print("stcmds_full", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=["commonvoice", "stcmds_full"])
    a = ap.parse_args()
    MAN.mkdir(exist_ok=True)
    {"commonvoice": commonvoice, "stcmds_full": stcmds_full}[a.which]()
