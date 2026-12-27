import os
"""Run only the Amendment 12 A3 jobs of run_a12.py (noise from ESC-50 fold 2 for calibration; decodes complete)."""
import os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_a12
todo = [(o, c) for o, c in run_a12.jobs(["newdata"]) if "noisecal2" in o.name and not o.exists()]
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
