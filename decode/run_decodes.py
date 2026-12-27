"""Sequential GPU job runner for the decodes.

Jobs run one at a time in priority order. A job waits until its model and
manifest exist, then decodes (the decoders resume from partial outputs). A job
is complete when its output has one record per manifest line. Manifest-
building steps (AISHELL splits, ST-CMDS, noise mixtures) are jobs too.
"""
from __future__ import annotations

import os

import json
import subprocess
import sys
import time
from pathlib import Path

W = Path(__file__).resolve().parents[1]
MAN = W / "manifests"
DEC = W / "decoded"
MOD = Path(os.environ.get("ASR_MODELS", "data/models"))
DL = Path(os.environ.get("ASR_CORPORA", "data/corpora")) / "downloads"
PY = sys.executable
LOG = W / "decoded" / "run_decodes.log"

MODELS = {
    "paraformer": (MOD / "paraformer-zh", MOD / "paraformer-zh" / "model.pt", "funasr"),
    "sensevoice": (MOD / "SenseVoiceSmall", MOD / "SenseVoiceSmall" / "model.pt", "funasr"),
    "belle": (MOD / "Belle-whisper-large-v3-zh", MOD / "Belle-whisper-large-v3-zh" / "model.safetensors", "whisper"),
    "whisper": (MOD / "whisper-large-v3", MOD / "whisper-large-v3" / "model.safetensors", "whisper"),
}
SNRS = [25, 15, 5, 0, -5]


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def nlines(p: Path) -> int:
    return sum(1 for _ in open(p)) if p.exists() else 0


def ready_manifest(name):
    p = MAN / f"{name}.jsonl"
    flag = MAN / f"{name}.ready"
    return p if flag.exists() else None


def build_steps():
    steps = []
    # manifest builders: (name, prerequisite path, command)
    steps.append(("man:thchs30_test", None, [PY, str(W / "decode/build_manifests.py"), "thchs30"]))
    steps.append(("man:aishell_test", DL / "yuekai/aishell_cuts_test.00000000.tar.gz",
                  [PY, str(W / "decode/build_manifests.py"), "aishell", "--split", "test"]))
    steps.append(("man:noise", "MAN:aishell_test",
                  [PY, str(W / "decode/mix_noise_r1.py"), "--manifest", str(MAN / "aishell_test.jsonl"),
                   "--esc50-audio", os.environ.get("ASR_CORPORA", "data/corpora") + "/esc50_fold1",
                   "--out-dir", os.environ.get("ASR_CORPORA", "data/corpora") + "/aishell1_test_esc50"]))
    steps.append(("man:stcmds", DL / "stcmds_prefix.done",
                  [PY, str(W / "decode/build_manifests.py"), "stcmds"]))
    steps.append(("man:aishell_dev", DL / "yuekai/aishell_cuts_dev.00000000.tar.gz",
                  [PY, str(W / "decode/build_manifests.py"), "aishell", "--split", "dev"]))
    return steps


def decode_jobs():
    corpora = ["thchs30_test", "aishell_test"] + [f"noise_snr{s:+d}" for s in SNRS] + ["stcmds", "aishell_dev",
               "noisedev_snr+5", "noisedev_snr+0"]  # noisy dev: Amendment 8
    jobs = []
    for bb in ["paraformer", "sensevoice", "belle", "whisper"]:
        for c in corpora:
            jobs.append((bb, c))
    return jobs


def manifest_path(c):
    if c.startswith("noisedev_snr"):
        snr = c[len("noisedev_snr"):]
        return Path(os.environ.get("ASR_CORPORA", "data/corpora") + "/aishell1_dev_esc50") / f"manifest_snr{snr}.jsonl"
    if c.startswith("noise_snr"):
        snr = c[len("noise_snr"):]
        return Path(os.environ.get("ASR_CORPORA", "data/corpora") + "/aishell1_test_esc50") / f"manifest_snr{snr}.jsonl"
    return MAN / f"{c}.jsonl"


def manifest_ready(c):
    if c.startswith("noisedev_snr"):
        return (MAN / "noisedev.ready").exists()
    if c.startswith("noise_snr"):
        return (MAN / "noise.ready").exists()
    return (MAN / f"{c}.ready").exists()


def main():
    MAN.mkdir(exist_ok=True)
    DEC.mkdir(exist_ok=True)
    steps = build_steps()
    jobs = decode_jobs()
    done_steps, done_jobs = set(), set()
    fails = {}
    while len(done_jobs) < len(jobs):
        progressed = False
        # 1) manifest steps whose prerequisites are present
        for name, pre, cmd in steps:
            if name in done_steps:
                continue
            tag = name.split(":", 1)[1]
            flag = MAN / f"{tag}.ready"
            if flag.exists():
                done_steps.add(name)
                continue
            if isinstance(pre, str) and pre.startswith("MAN:"):
                ok = (MAN / f"{pre[4:]}.ready").exists()
            else:
                ok = pre is None or Path(pre).exists()
            if not ok or fails.get(name, 0) >= 2:
                continue
            log(f"build {name}")
            r = subprocess.run(cmd, capture_output=True, text=True)
            log(f"  rc={r.returncode} {r.stdout.strip()[-300:]} {r.stderr.strip()[-300:]}")
            if r.returncode == 0:
                flag.write_text("ok\n")
                done_steps.add(name)
                progressed = True
            else:
                fails[name] = fails.get(name, 0) + 1
        # 2) first runnable decode job
        for bb, c in jobs:
            if (bb, c) in done_jobs:
                continue
            mdir, mfile, kind = MODELS[bb]
            out = DEC / f"{bb}_{c}.jsonl"
            if manifest_ready(c) and out.exists() and nlines(out) >= nlines(manifest_path(c)):
                done_jobs.add((bb, c))
                continue
            if not (mfile.exists() and manifest_ready(c)) or fails.get((bb, c), 0) >= 2:
                continue
            man = manifest_path(c)
            if kind == "funasr":
                cmd = [PY, str(W / "decode/decode_funasr_r1.py"), "--backbone", bb, "--model", str(mdir),
                       "--manifest", str(man), "--out", str(out), "--batch", "32"]
            else:
                cmd = [PY, str(W / "decode/decode_whisper_r1.py"), "--model", str(mdir),
                       "--manifest", str(man), "--out", str(out), "--batch", "24"]
            log(f"decode {bb} {c} ({nlines(man)} utts)")
            t0 = time.time()
            r = subprocess.run(cmd, capture_output=True, text=True)
            log(f"  rc={r.returncode} {time.time()-t0:.0f}s {r.stderr.strip()[-400:]}")
            if r.returncode == 0 and nlines(out) >= nlines(man):
                done_jobs.add((bb, c))
            else:
                fails[(bb, c)] = fails.get((bb, c), 0) + 1
                log(f"  FAILED attempt {fails[(bb, c)]} for {bb} {c}")
            progressed = True
            break
        if not progressed:
            if all((j in done_jobs) or fails.get(j, 0) >= 2 for j in jobs):
                break
            time.sleep(30)
    log("ALL DECODES DONE")


if __name__ == "__main__":
    main()
