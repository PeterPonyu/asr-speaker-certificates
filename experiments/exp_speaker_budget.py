"""ST-CMDS speaker-budget experiment (protocol/PROTOCOL.md, 'ST-CMDS speaker budget').

Speakers with >= M utterances are each reduced to exactly M random utterances, so
the speaker-weighted and the utterance-pooled selective risks coincide and the two
certificates target the same quantity; they differ only in the exchangeable unit
they assume. Per reseed (protocol/PROTOCOL.md, Amendment 6): 200 evaluation speakers,
a calibration pool of 200 speakers with nested calibration sets of J speakers, and
the remaining speakers (at least 30) as the tune set that fixes the grid.

Outputs per (reseed, J, alpha, level, procedure): certified?, evaluation
acceptance, evaluation accepted macro-CER, violation, plus the population
(pi, R) path on the evaluation speakers for the unit-budget bound.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asrr1.budget import n_min_curve  # noqa: E402
from asrr1.data import load_decoded, macro_cer, subset  # noqa: E402
from asrr1.ltt import build_grid, evaluate, unit_matrix  # noqa: E402
from asrr1.protocol import DELTA, K_GRID, TFST, run_procedure, tune_start  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--decoded", required=True)
    ap.add_argument("--m", type=int, default=10)
    ap.add_argument("--reseeds", type=int, default=50)
    ap.add_argument("--alphas", default="0.03,0.05,0.10")
    ap.add_argument("--J", default="10,20,50,100,200")
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--n-pool", type=int, default=200)
    ap.add_argument("--procs", default="union,wsr,hb,eb,wsr_fst,hb_fst,union_tfst,hb_tfst,wsr_tfst")
    ap.add_argument("--tag", default="", help="suffix of the result file name")
    ap.add_argument("--score", default="s1")
    ap.add_argument("--n-tune", type=int, default=0, help="Amendment 12: fixed number of tune speakers")
    ap.add_argument("--tune-frac", type=float, default=0.0, help="Amendment 12: tune share of the speakers")
    ap.add_argument("--out-prefix", default="stcmds_budget", help="result file prefix")
    a = ap.parse_args(argv)
    d = load_decoded(a.decoded)
    n_refused = int(d["refuse"].sum())
    d = subset(d, ~d["refuse"])  # pre-filter
    rng0 = np.random.default_rng(7)
    # exactly M utterances per eligible speaker (fixed across reseeds)
    keep = np.zeros(d["cer"].size, bool)
    spk_all = d["speaker"]
    for s in sorted(set(spk_all.tolist())):
        idx = np.where((spk_all == s) & np.isfinite(d[a.score]))[0]
        if a.m == 0:          # Amendment 12 (Common Voice): every utterance of a speaker is kept
            keep[idx] = True
        elif idx.size >= a.m:
            keep[rng0.choice(idx, a.m, replace=False)] = True
    d = subset(d, keep)
    spks = np.array(sorted(set(d["speaker"].tolist())))
    if a.tune_frac > 0:       # Amendment 12: tune share, evaluation set, pool = the rest
        a.n_tune = int(round(a.tune_frac * spks.size))
        if spks.size - a.n_tune - a.n_eval < a.n_eval:
            a.n_eval = (spks.size - a.n_tune) // 2
    if a.n_tune > 0:          # Amendment 12: fixed tune set; the pool is capped at n_pool
        n_tune = a.n_tune
        a.n_pool = min(a.n_pool, spks.size - n_tune - a.n_eval)
    else:
        n_tune = spks.size - a.n_eval - a.n_pool
    if n_tune < 30:
        raise SystemExit(f"only {spks.size} speakers with >= {a.m} utterances; need >= "
                         f"{a.n_eval + a.n_pool + 30} ({a.n_eval} evaluation + {a.n_pool} pool + 30 tune)")
    alphas = [float(x) for x in a.alphas.split(",")]
    Js = [int(x) for x in a.J.split(",")]
    procs = a.procs.split(",")
    rows, paths = [], []
    for r in range(a.reseeds):
        perm = np.random.default_rng(5000 + r).permutation(spks.size)
        tune_s = set(spks[perm[:n_tune]].tolist())
        ev_s = set(spks[perm[n_tune:n_tune + a.n_eval]].tolist())
        pool = spks[perm[n_tune + a.n_eval:n_tune + a.n_eval + a.n_pool]]
        tune = subset(d, np.isin(d["speaker"], list(tune_s)))
        ev = subset(d, np.isin(d["speaker"], list(ev_s)))
        grid = build_grid(tune[a.score], K=K_GRID)
        # population path on evaluation speakers (for the bound)
        acc_path = (ev[a.score][None, :] >= grid[:, None])
        pi_path = acc_path.mean(axis=1)
        R_path = np.array([ev["cer"][m].mean() if m.any() else np.nan for m in acc_path])
        if a.m == 0:   # Amendment 12: unequal utterances per speaker, so use the speaker-level path of eq. (8)
            _, inv, cnt = np.unique(ev["speaker"], return_inverse=True, return_counts=True)
            As = np.zeros((grid.size, cnt.size)); Ls = np.zeros((grid.size, cnt.size))
            np.add.at(As.T, inv, acc_path.T.astype(float))
            np.add.at(Ls.T, inv, (acc_path * ev["cer"][None, :]).T)
            As /= cnt; Ls /= cnt
            pi_path = As.mean(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                R_path = np.where(pi_path > 0, Ls.mean(axis=1) / pi_path, np.nan)
        paths.append({"reseed": r, "pi": pi_path.tolist(), "R": R_path.tolist()})
        starts = {(al, lv): tune_start(tune["cer"], tune[a.score], grid, al,
                                       groups=tune["speaker"] if lv == "spk" else None)
                  for al in alphas for lv in ("utt", "spk")}
        for J in Js:
            JJ = pool.size if J == 0 else J
            if JJ > pool.size:
                continue
            cal_s = set(pool[:JJ].tolist())
            cal = subset(d, np.isin(d["speaker"], list(cal_s)))
            for alpha in alphas:
                for level in ("utt", "spk"):
                    Y, af = unit_matrix(cal["cer"], cal[a.score], grid, alpha,
                                        groups=cal["speaker"] if level == "spk" else None)
                    k0 = starts[(alpha, level)]
                    for pname in procs:
                        c = run_procedure(Y, af, grid, alpha, pname, start=k0 if pname in TFST else None)
                        if c.certified:
                            e = evaluate(ev["cer"], ev[a.score], c.lam_star, groups=ev["speaker"])
                        else:
                            e = {"accept_frac": 0.0, "acc_macro_cer": float("nan"), "acc_spk_cer": float("nan")}
                        rows.append({"reseed": r, "J": JJ, "n_utt": int(cal["cer"].size), "alpha": alpha,
                                     "level": level, "proc": pname, "certified": c.certified,
                                     **e, "violation": bool(c.certified and (
                                         e["acc_spk_cer"] if (level == "spk" and a.m == 0) else e["acc_macro_cer"])
                                         > alpha)})
        print(f"reseed {r} done", file=sys.stderr, flush=True)
    # unit-budget lower bound from the pooled evaluation path (median over reseeds)
    bound = {}
    for alpha in alphas:
        vals_f, vals_b = [], []
        for p in paths:
            pi, R = np.array(p["pi"]), np.array(p["R"])
            vals_f.append(n_min_curve(alpha, pi, R, DELTA))           # fixed-sequence level
            vals_b.append(n_min_curve(alpha, pi, R, DELTA / K_GRID))  # Bonferroni level
        bound[str(alpha)] = {"fst_median": float(np.median(vals_f)), "bonf_median": float(np.median(vals_b))}
    summary = {"backbone": a.backbone, "m": a.m, "n_speakers": int(spks.size), "n_refused": n_refused,
               "n_tune": int(n_tune), "n_eval": a.n_eval, "n_pool": a.n_pool,
               "n_utts": int(d["cer"].size), "full_macro_cer": macro_cer(d), "bound": bound}
    out = RES / f"{a.out_prefix}_{a.backbone}_{a.score}{a.tag}.json"
    json.dump({"summary": summary, "rows": rows, "paths": paths[:5]}, open(out, "w"), default=float)
    print("wrote", out, json.dumps(summary))


if __name__ == "__main__":
    main()
