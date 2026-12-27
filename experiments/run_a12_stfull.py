import os
"""Run only the Amendment 12 A1 jobs of run_a12.py: speaker budgets on the full ST-CMDS archive (speaker key of
Amendment 13). Each job gets OMP_NUM_THREADS=4 so that concurrent jobs do not oversubscribe the CPU."""
import os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_a12
todo = [(o, c) for o, c in run_a12.jobs(["newdata"]) if o.name.startswith("stcmds_full_budget") and not o.exists()]
npar = int(os.environ.get("RUN_PAR", "5"))
running, t0 = [], time.time()
(run_a12.RES / "logs").mkdir(parents=True, exist_ok=True)
while todo or running:
    while todo and len(running) < npar:
        o, c = todo.pop(0)
        log = open(run_a12.RES / "logs" / f"a12_{o.stem}.log", "w")
        running.append((o, subprocess.Popen(c, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4")), log))
        print(f"[{time.time() - t0:6.0f}s] start {o.name}", flush=True)
    for item in list(running):
        o, p, log = item
        if p.poll() is not None:
            log.close(); running.remove(item)
            print(f"[{time.time() - t0:6.0f}s] {'done' if p.returncode == 0 else 'FAILED'} {o.name}", flush=True)
    time.sleep(5)
