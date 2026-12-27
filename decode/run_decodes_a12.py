"""GPU job runner for the Amendment 12 decodes (protocol/PROTOCOL.md): Common Voice 17.0 zh-CN dev/test and the
full ST-CMDS archive, all four recognizers, the decoders and settings of decode/run_decodes.py.

A manifest is built once its download is verified (Common Voice: PROVENANCE.txt written after the sha256
check; ST-CMDS: the gzip integrity line in the download log). The full ST-CMDS output of each recognizer is
seeded with its existing prefix decodes, which the decoders skip by utterance id. Jobs run one at a time.
"""
from __future__ import annotations

import os
import sys

import shutil
import subprocess
import time
from pathlib import Path

W = Path(__file__).resolve().parents[1]
MAN, DEC = W / "manifests", W / "decoded"
MOD = Path(os.environ.get("ASR_MODELS", "data/models"))
CORP = Path(os.environ.get("ASR_CORPORA", "data/corpora"))
PY = sys.executable
LOG = DEC / "run_decodes_a12.log"
MODELS = {"paraformer": (MOD / "paraformer-zh", "funasr"), "sensevoice": (MOD / "SenseVoiceSmall", "funasr"),
          "belle": (MOD / "Belle-whisper-large-v3-zh", "whisper"), "whisper": (MOD / "whisper-large-v3", "whisper")}
CORPORA = ["commonvoice_dev", "commonvoice_test", "noisedev2_snr+5", "noisedev2_snr+0", "stcmds_full"]
NOISE2 = CORP / "aishell1_dev_esc50fold2"   # A3: development speech mixed with ESC-50 fold 2


def log(m):
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def nlines(p):
    return sum(1 for _ in open(p)) if Path(p).exists() else 0


def ensure_manifests():
    if not (MAN / "commonvoice.ready").exists() and (CORP / "commonvoice17_zhcn" / "PROVENANCE.txt").exists():
        log("build commonvoice manifests")
        r = subprocess.run([PY, str(W / "decode/build_manifests_a12.py"), "commonvoice"], capture_output=True, text=True)
        log(f"  rc={r.returncode} {r.stdout.strip()[-400:]} {r.stderr.strip()[-300:]}")
        if r.returncode == 0:
            (MAN / "commonvoice.ready").write_text("ok\n")
    if not (MAN / "noisedev2.ready").exists() and (CORP / "esc50_fold2" / "READY").exists():
        log("mix development split with ESC-50 fold 2 at 5 and 0 dB")
        r = subprocess.run([PY, str(W / "decode/mix_noise_r1.py"), "--manifest", str(MAN / "aishell_dev.jsonl"),
                            "--esc50-audio", str(CORP / "esc50_fold2"), "--snrs", "5,0", "--out-dir", str(NOISE2),
                            "--seed", "20261106"], capture_output=True, text=True)
        log(f"  rc={r.returncode} {r.stdout.strip()[-300:]} {r.stderr.strip()[-300:]}")
        if r.returncode == 0:
            (MAN / "noisedev2.ready").write_text("ok\n")
    dl_log = CORP / "downloads" / "dl_a12.log"
    if not (MAN / "stcmds_full.ready").exists() and dl_log.exists() and "ST-CMDS gzip integrity OK" in dl_log.read_text():
        log("build stcmds_full manifest")
        r = subprocess.run([PY, str(W / "decode/build_manifests_a12.py"), "stcmds_full"], capture_output=True, text=True)
        log(f"  rc={r.returncode} {r.stdout.strip()[-400:]} {r.stderr.strip()[-300:]}")
        if r.returncode == 0:
            (MAN / "stcmds_full.ready").write_text("ok\n")


def ready(c):
    if c.startswith("noisedev2"):
        return (MAN / "noisedev2.ready").exists()
    return (MAN / ("commonvoice.ready" if c.startswith("commonvoice") else "stcmds_full.ready")).exists()


def manifest(c):
    if c.startswith("noisedev2_snr"):
        return NOISE2 / f"manifest_snr{c[len('noisedev2_snr'):]}.jsonl"
    return MAN / f"{c}.jsonl"


def main():
    done, fails = set(), {}
    jobs = [(bb, c) for c in CORPORA for bb in MODELS]
    while len(done) < len(jobs):
        ensure_manifests()
        ran = False
        for bb, c in jobs:
            if (bb, c) in done or fails.get((bb, c), 0) >= 2 or not ready(c):
                continue
            man, out = manifest(c), DEC / f"{bb}_{c}.jsonl"
            if c == "stcmds_full" and not out.exists() and (DEC / f"{bb}_stcmds.jsonl").exists():
                shutil.copy(DEC / f"{bb}_stcmds.jsonl", out)   # prefix decodes, skipped by utterance id
            if out.exists() and nlines(out) >= nlines(man):
                done.add((bb, c))
                continue
            mdir, kind = MODELS[bb]
            if kind == "funasr":
                cmd = [PY, str(W / "decode/decode_funasr_r1.py"), "--backbone", bb, "--model", str(mdir),
                       "--manifest", str(man), "--out", str(out), "--batch", "32"]
            else:
                cmd = [PY, str(W / "decode/decode_whisper_r1.py"), "--model", str(mdir),
                       "--manifest", str(man), "--out", str(out), "--batch", "24"]
            log(f"decode {bb} {c} ({nlines(man) - nlines(out)} new of {nlines(man)} utts)")
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True)
            log(f"  rc={r.returncode} {time.time() - t0:.0f}s {r.stderr.strip()[-300:]}")
            if r.returncode == 0 and nlines(out) >= nlines(man):
                done.add((bb, c))
            else:
                fails[(bb, c)] = fails.get((bb, c), 0) + 1
            ran = True
            break
        if not ran:
            if all(j in done or fails.get(j, 0) >= 2 for j in jobs):
                break
            time.sleep(60)
    log(f"A12 DECODES DONE ({len(done)} of {len(jobs)} jobs; failed: {sorted(k for k, v in fails.items() if v >= 2)})")


if __name__ == "__main__":
    main()
