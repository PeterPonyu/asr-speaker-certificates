"""Experiment runner: starts each analysis as soon as its decodes are complete,
then regenerates macros, tables and figures. Idempotent; safe to restart.

Per recognizer:
  indomain     needs aishell_dev, aishell_test, the five noise conditions,
               thchs30_test and stcmds decodes (transfer sets as extra evaluations)
  repartition  needs aishell_dev, aishell_test
  budget       needs stcmds
"""
from __future__ import annotations

import os
import sys
import subprocess
import time
from pathlib import Path

W = Path(__file__).resolve().parents[1]
DEC = W / "decoded"
RES = W / "results"
MAN = W / "manifests"
PY = sys.executable
LOG = RES / "run_experiments.log"
BBS = ["paraformer", "sensevoice", "whisper", "belle"]
SNRS = [25, 15, 5, 0, -5]
NOISE_MAN = MAN / "noise" / "test_fold1"   # kept manifests of the regenerable noise mixtures (DATA-PROVENANCE.md)


def log(m):
    line = f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def nlines(p):
    return sum(1 for _ in open(p)) if Path(p).exists() else -1


_IN_TABLE = None


def in_table(bb, corpus):
    """True when the released per-utterance table holds this decode (the loader then reads it from the table)."""
    global _IN_TABLE
    if _IN_TABLE is None:
        import csv
        import gzip
        table = Path(os.environ.get("ASR_TABLE", W / "data" / "per_utterance_scores.csv.gz"))
        _IN_TABLE = set()
        if table.exists():
            with gzip.open(table, "rt", newline="") as f:
                for row in csv.DictReader(f):
                    _IN_TABLE.add(f"{row['recognizer']}_{row['set']}")
    return f"{bb}_{corpus}" in _IN_TABLE


def complete(bb, corpus):
    out = DEC / f"{bb}_{corpus}.jsonl"
    if not out.exists():
        return in_table(bb, corpus)
    if corpus.startswith("noisedev_snr"):
        man = MAN / "noise" / "dev_fold1" / f"manifest_snr{corpus[len('noisedev_snr'):]}.jsonl"
        ready = (MAN / "noisedev.ready").exists()
    elif corpus.startswith("noise_snr"):
        man = NOISE_MAN / f"manifest_snr{corpus[len('noise_snr'):]}.jsonl"
        ready = (MAN / "noise.ready").exists()
    else:
        man = MAN / f"{corpus}.jsonl"
        ready = (MAN / f"{corpus}.ready").exists()
    return ready and nlines(out) >= nlines(man) > 0


def run(cmd, tag):
    log(f"start {tag}")
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    log(f"  {tag} rc={r.returncode} {time.time()-t0:.0f}s {r.stdout.strip()[-200:]} {r.stderr.strip()[-300:]}")
    return r.returncode == 0


def out_of(tag):
    kind, bb = tag.split(":")
    if kind == "indomain":
        return RES / f"aishell_indomain_{bb}.json"
    if kind == "repartition":
        return RES / f"aishell_repartition_{bb}.json"
    if kind == "uttsplit":
        return RES / f"aishell_uttsplit_{bb}.json"
    if kind.startswith("noisecal"):
        return RES / f"aishell_indomain_{bb}_{kind}.json"
    if kind == "budget":
        return RES / f"stcmds_budget_{bb}_s1.json"
    return RES / f"stcmds_budget_{bb}_s1_{kind[len('budget_'):]}.json"


def build_jobs():
    jobs = []
    for bb in BBS:
        d = lambda c: str(DEC / f"{bb}_{c}.jsonl")  # noqa: E731
        core = complete(bb, "aishell_dev") and complete(bb, "aishell_test")
        extra_ok = all(complete(bb, f"noise_snr{s:+d}") for s in SNRS) and complete(bb, "thchs30_test") \
            and complete(bb, "stcmds")
        if core and extra_ok:
            extras = [f"esc50_snr{s:+d}={d(f'noise_snr{s:+d}')}" for s in SNRS] + \
                     [f"thchs30={d('thchs30_test')}", f"stcmds={d('stcmds')}"]
            jobs.append((f"indomain:{bb}", [PY, str(W / "experiments/exp_aishell.py"), "--backbone", bb,
                                            "--dev", d("aishell_dev"), "--test", d("aishell_test"),
                                            "--design", "indomain", "--extra-eval", *extras]))
        if core:
            jobs.append((f"repartition:{bb}", [PY, str(W / "experiments/exp_aishell.py"), "--backbone", bb,
                                               "--dev", d("aishell_dev"), "--test", d("aishell_test"),
                                               "--design", "repartition", "--scores", "s1",
                                               "--procs", "union,hb,eb,wsr,wsr_fst,union_tfst,hb_tfst,wsr_tfst"]))
        if core:  # Amendment 10: utterance-exchangeable control
            jobs.append((f"uttsplit:{bb}", [PY, str(W / "experiments/exp_aishell.py"), "--backbone", bb,
                                            "--dev", d("aishell_dev"), "--test", d("aishell_test"),
                                            "--design", "uttsplit", "--scores", "s1",
                                            "--procs", "union,hb,eb,wsr,wsr_fst,union_tfst,hb_tfst,wsr_tfst"]))
        for snr in ("+5", "+0"):  # Amendment 8: tuned and calibrated on noisy dev, evaluated at the same SNR
            if complete(bb, f"noisedev_snr{snr}") and complete(bb, f"noise_snr{snr}"):
                jobs.append((f"noisecal{snr}:{bb}", [PY, str(W / "experiments/exp_aishell.py"), "--backbone", bb,
                                                     "--dev", d(f"noisedev_snr{snr}"), "--test", d(f"noise_snr{snr}"),
                                                     "--design", "indomain", "--scores", "s1", "--tag", f"_noisecal{snr}"]))
        if complete(bb, "stcmds"):
            jobs.append((f"budget:{bb}", [PY, str(W / "experiments/exp_speaker_budget.py"), "--backbone", bb,
                                          "--decoded", d("stcmds")]))
            for m in (5, 20):  # Amendment 9
                jobs.append((f"budget_m{m}:{bb}", [PY, str(W / "experiments/exp_speaker_budget.py"), "--backbone", bb,
                                                   "--decoded", d("stcmds"), "--m", str(m), "--n-eval", "180",
                                                   "--tag", f"_m{m}"]))
    return jobs


def main():
    """Parallel scheduler. RUN_SINCE: outputs newer than this epoch count as done; RUN_PAR: concurrent
    jobs; RUN_WAIT: comma-separated tags another process is already running (wait for their output)."""
    RES.mkdir(exist_ok=True)
    since = float(os.environ.get("RUN_SINCE", "0"))
    npar = int(os.environ.get("RUN_PAR", "1"))
    wait = set(t for t in os.environ.get("RUN_WAIT", "").split(",") if t)
    (RES / "logs").mkdir(exist_ok=True)
    done, fails, running = set(), {}, {}
    while True:
        did = False
        jobs = build_jobs()
        for tag, _ in jobs:
            o = out_of(tag)
            if tag not in running and o.exists() and o.stat().st_mtime >= since:
                done.add(tag)
        for tag, (proc, t0, fo) in list(running.items()):
            if proc.poll() is None:
                continue
            fo.close()
            tail = (RES / "logs" / f"{tag.replace(':', '_')}.log").read_text()[-300:].replace("\n", " | ")
            log(f"  {tag} rc={proc.returncode} {time.time()-t0:.0f}s {tail}")
            if proc.returncode == 0:
                done.add(tag)
            else:
                fails[tag] = fails.get(tag, 0) + 1
            del running[tag]
            did = True
        for tag, cmd in jobs:
            if len(running) >= npar:
                break
            if tag in done or tag in running or tag in wait or fails.get(tag, 0) >= 2:
                continue
            log(f"start {tag}")
            fo = open(RES / "logs" / f"{tag.replace(':', '_')}.log", "w")
            running[tag] = (subprocess.Popen(cmd, stdout=fo, stderr=subprocess.STDOUT), time.time(), fo)
        if did and not running:
            run([PY, str(W / "analysis/aggregate.py")], "aggregate")
            run([PY, str(W / "analysis/fig_results.py"), "all"], "fig_results_all")
        all_tags = {f"{k}:{bb}" for bb in BBS for k in ("indomain", "repartition", "uttsplit", "budget", "budget_m5",
                                                         "budget_m20", "noisecal+5", "noisecal+0")}
        if not running and all(t in done or fails.get(t, 0) >= 2 for t in all_tags):
            run([PY, str(W / "analysis/aggregate.py")], "aggregate")
            log("ALL EXPERIMENTS DONE")
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
