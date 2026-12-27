"""Runner for the Amendment 12 analyses on existing decodes (protocol/PROTOCOL.md).

Writes new result files with an `_a12` (or `_agree`, `_nn`) suffix; the result files of the earlier analyses are
never touched. Skips a job whose output exists. usage: run_a12.py [group ...] with groups among
procs, agree, nn (default: procs agree). RUN_PAR sets the number of concurrent jobs (default 6).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

W = Path(__file__).resolve().parents[1]
DEC, RES = W / "decoded", W / "results"
PY = sys.executable
BBS = ["paraformer", "sensevoice", "whisper", "belle"]
SNRS = [25, 15, 5, 0, -5]
A12 = "union_peak,hb_peak,eb_peak,wsr_peak,union_fb,hb_fb,eb_fb,wsr_fb,sgr"
REF = "union,union_tfst,wsr_tfst"   # references inside the same file
ALL = "union,hb,eb,wsr,hb_fst,eb_fst,wsr_fst,union_tfst,hb_tfst,eb_tfst,wsr_tfst"   # every earlier procedure
ALPHAS6 = "0.01,0.015,0.02,0.03,0.05,0.10"


def d(bb, c):
    return str(DEC / f"{bb}_{c}.jsonl")


def jobs(groups):
    out = []
    for bb in BBS:
        exp = [PY, str(W / "experiments/exp_aishell.py"), "--backbone", bb]
        if "procs" in groups:
            extras = [f"esc50_snr{s:+d}={d(bb, f'noise_snr{s:+d}')}" for s in SNRS] + \
                     [f"thchs30={d(bb, 'thchs30_test')}", f"stcmds={d(bb, 'stcmds')}"]
            core = ["--dev", d(bb, "aishell_dev"), "--test", d(bb, "aishell_test")]
            out.append((RES / f"aishell_indomain_{bb}_a12.json",
                        exp + core + ["--design", "indomain", "--scores", "s1", "--procs", f"{REF},{A12}", "--a12",
                                      "--tag", "_a12", "--extra-eval", *extras]))
            for design in ("repartition", "uttsplit"):
                out.append((RES / f"aishell_{design}_{bb}_a12.json",
                            exp + core + ["--design", design, "--scores", "s1", "--procs", f"{REF},{A12}", "--a12",
                                          "--tag", "_a12"]))
            for snr in ("+5", "+0"):
                out.append((RES / f"aishell_indomain_{bb}_noisecal{snr}_a12.json",
                            exp + ["--dev", d(bb, f"noisedev_snr{snr}"), "--test", d(bb, f"noise_snr{snr}"),
                                   "--design", "indomain", "--scores", "s1", "--procs", f"{REF},{A12}", "--a12",
                                   "--tag", f"_noisecal{snr}_a12"]))
            bud = [PY, str(W / "experiments/exp_speaker_budget.py"), "--backbone", bb, "--decoded", d(bb, "stcmds"),
                   "--procs", A12]
            out.append((RES / f"stcmds_budget_{bb}_s1_a12.json", bud + ["--tag", "_a12"]))
            for m in (5, 20):
                out.append((RES / f"stcmds_budget_{bb}_s1_m{m}_a12.json",
                            bud + ["--m", str(m), "--n-eval", "180", "--tag", f"_m{m}_a12"]))
        if "agree" in groups and bb in ("paraformer", "sensevoice"):
            other = "sensevoice" if bb == "paraformer" else "paraformer"
            out.append((RES / f"aishell_indomain_{bb}_agree.json",
                        exp + ["--dev", d(bb, "aishell_dev"), "--test", d(bb, "aishell_test"), "--design", "indomain",
                               "--scores", "agree", "--agree-dev", d(other, "aishell_dev"),
                               "--agree-test", d(other, "aishell_test"), "--a12", "--tag", "_agree"]))
        if "newdata" in groups:   # Amendment 12, A1 and A2: pre-specified on data that did not exist
            cvd, cvt = d(bb, "commonvoice_dev"), d(bb, "commonvoice_test")
            cv = ["--dev", cvd, "--test", cvt, "--out-prefix", "commonvoice", "--reseeds", "50", "--a12"]
            out.append((RES / f"commonvoice_indomain_{bb}.json",
                        exp + cv + ["--design", "indomain", "--tune-cal", "half", "--scores", "s1",
                                    "--procs", f"{ALL},{A12}"]))
            out.append((RES / f"commonvoice_indomain_{bb}_nn.json",
                        exp + cv + ["--design", "indomain", "--tune-cal", "half", "--scores", "nn",
                                    "--tag", "_nn"]))
            out.append((RES / f"commonvoice_uttsplit_{bb}.json",
                        exp + cv + ["--design", "uttsplit", "--scores", "s1", "--procs", f"{ALL},{A12}"]))
            pooled = DEC / f"{bb}_commonvoice_all.jsonl"
            bud = [PY, str(W / "experiments/exp_speaker_budget.py"), "--backbone", bb, "--procs", f"{ALL},{A12}"]
            out.append((RES / f"commonvoice_budget_{bb}_s1.json",
                        bud + ["--decoded", str(pooled), "--m", "0", "--tune-frac", "0.2", "--n-eval", "1000",
                               "--n-pool", "100000", "--J", "20,50,100,200,400,800,0", "--alphas", ALPHAS6,
                               "--out-prefix", "commonvoice_budget"]))
            for snr in ("+5", "+0"):   # A3: calibration noise from ESC-50 fold 2, evaluation noise from fold 1
                out.append((RES / f"aishell_indomain_{bb}_noisecal2{snr}.json",
                            exp + ["--dev", d(bb, f"noisedev2_snr{snr}"), "--test", d(bb, f"noise_snr{snr}"),
                                   "--design", "indomain", "--scores", "s1", "--procs", f"{ALL},{A12}", "--a12",
                                   "--tag", f"_noisecal2{snr}"]))
            for m in (5, 10, 20, 50):
                out.append((RES / f"stcmds_full_budget_{bb}_s1_m{m}.json",
                            bud + ["--decoded", d(bb, "stcmds_full"), "--m", str(m), "--n-tune", "100",
                                   "--n-eval", "200", "--n-pool", "400", "--J", "10,20,50,100,200,400",
                                   "--out-prefix", "stcmds_full_budget", "--tag", f"_m{m}"]))
        if "cvagree" in groups and bb in ("paraformer", "sensevoice"):   # A12: agreement score on A2 (i) as well
            other = "sensevoice" if bb == "paraformer" else "paraformer"
            out.append((RES / f"commonvoice_indomain_{bb}_agree.json",
                        exp + ["--dev", d(bb, "commonvoice_dev"), "--test", d(bb, "commonvoice_test"),
                               "--out-prefix", "commonvoice", "--reseeds", "50", "--design", "indomain",
                               "--tune-cal", "half", "--scores", "agree",
                               "--agree-dev", d(other, "commonvoice_dev"), "--agree-test", d(other, "commonvoice_test"),
                               "--a12", "--tag", "_agree"]))
        if "nn" in groups:
            out.append((RES / f"aishell_indomain_{bb}_nn.json",
                        exp + ["--dev", d(bb, "aishell_dev"), "--test", d(bb, "aishell_test"), "--design", "indomain",
                               "--scores", "nn", "--a12", "--tag", "_nn"]))
    return out


def pool_commonvoice():
    """Common Voice dev and test decodes in one file per recognizer, for the pooled speaker budget."""
    for bb in BBS:
        out = DEC / f"{bb}_commonvoice_all.jsonl"
        parts = [DEC / f"{bb}_commonvoice_{s}.jsonl" for s in ("dev", "test")]
        if not out.exists() and all(p.exists() for p in parts):
            with open(out, "w") as fo:
                for p in parts:
                    fo.write(p.read_text())


def main():
    groups = sys.argv[1:] or ["procs", "agree"]
    if "newdata" in groups:
        pool_commonvoice()
    npar = int(os.environ.get("RUN_PAR", "6"))
    todo = [(o, c) for o, c in jobs(groups) if not o.exists()]
    (RES / "logs").mkdir(parents=True, exist_ok=True)
    running = []
    t0 = time.time()
    while todo or running:
        while todo and len(running) < npar:
            o, c = todo.pop(0)
            log = open(RES / "logs" / f"a12_{o.stem}.log", "w")
            running.append((o, subprocess.Popen(c, stdout=log, stderr=subprocess.STDOUT), log))
            print(f"[{time.time() - t0:6.0f}s] start {o.name}", flush=True)
        for item in list(running):
            o, p, log = item
            if p.poll() is not None:
                log.close()
                running.remove(item)
                print(f"[{time.time() - t0:6.0f}s] {'done' if p.returncode == 0 else 'FAILED'} {o.name}", flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main()
