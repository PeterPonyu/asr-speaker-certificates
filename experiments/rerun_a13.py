import os
"""Amendment 13: rerun every result that groups ST-CMDS utterances by speaker, with the corrected speaker key, using
exactly the commands that produced them (run_experiments.build_jobs and run_a12.jobs). The earlier outputs were
copied to results/superseded_speaker_key/ and are moved there before the rerun. m = 20 on the prefix is expected to
stop at the speaker-count check (159 speakers with at least 20 utterances). RUN_PAR sets the concurrency."""
import os, shutil, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_a12, run_experiments as rx

RES = run_a12.RES
SUP = RES / "superseded_speaker_key"
base = [(rx.out_of(t), c) for t, c in rx.build_jobs() if t.split(":")[0] in ("indomain", "budget", "budget_m5", "budget_m20")]
a12 = [(o, c) for o, c in run_a12.jobs(["procs"]) if o.name.startswith("stcmds_budget") or
       (o.name.startswith("aishell_indomain") and o.name.endswith("_a12.json") and "noisecal" not in o.name)]
todo = base + a12
assert len(todo) == 8 + 24, len(todo)
for o, _ in todo:
    if o.exists():
        assert (SUP / o.name).exists(), f"no superseded copy of {o.name}"
        shutil.move(str(o), str(SUP / o.name))
npar = int(os.environ.get("RUN_PAR", "6"))
running, t0 = [], time.time()
while todo or running:
    while todo and len(running) < npar:
        o, c = todo.pop(0)
        log = open(RES / "logs" / f"a13_{o.stem}.log", "w")
        running.append((o, subprocess.Popen(c, stdout=log, stderr=subprocess.STDOUT), log))
        print(f"[{time.time() - t0:6.0f}s] start {o.name}", flush=True)
    for item in list(running):
        o, p, log = item
        if p.poll() is not None:
            log.close(); running.remove(item)
            print(f"[{time.time() - t0:6.0f}s] {'done' if p.returncode == 0 else f'STOPPED rc={p.returncode}'} {o.name}",
                  flush=True)
    time.sleep(5)
