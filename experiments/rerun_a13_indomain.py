"""Amendment 13: the four in-domain result files (all scores, with ST-CMDS among the extra evaluations), rerun one
at a time with the commands of run_experiments.build_jobs, as they were first produced (concurrent runs of these
multithreaded jobs oversubscribed the CPU)."""
import subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_experiments as rx

for t, c in rx.build_jobs():
    if t.split(":")[0] != "indomain" or rx.out_of(t).exists():
        continue
    t0 = time.time()
    with open(rx.RES / "logs" / f"a13_{rx.out_of(t).stem}.log", "w") as log:
        rc = subprocess.run(c, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"{t} rc={rc} {time.time() - t0:.0f}s", flush=True)
