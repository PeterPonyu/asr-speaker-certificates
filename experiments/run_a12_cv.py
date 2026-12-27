import os
"""Run only the Amendment 12 Common Voice jobs of run_a12.py (their decodes are complete)."""
import os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_a12
run_a12.pool_commonvoice()
todo = [(o, c) for o, c in run_a12.jobs(["newdata"]) if o.name.startswith("commonvoice") and not o.exists()]
npar = int(os.environ.get("RUN_PAR", "5"))
running, t0 = [], time.time()
(run_a12.RES / "logs").mkdir(parents=True, exist_ok=True)
while todo or running:
    while todo and len(running) < npar:
        o, c = todo.pop(0)
        log = open(run_a12.RES / "logs" / f"a12_{o.stem}.log", "w")
        running.append((o, subprocess.Popen(c, stdout=log, stderr=subprocess.STDOUT), log))
        print(f"[{time.time() - t0:6.0f}s] start {o.name}", flush=True)
    for item in list(running):
        o, p, log = item
        if p.poll() is not None:
            log.close(); running.remove(item)
            print(f"[{time.time() - t0:6.0f}s] {'done' if p.returncode == 0 else 'FAILED'} {o.name}", flush=True)
    time.sleep(5)
