"""Validity check of the Amendment 12 procedures on simulated data with a known population (protocol/PROTOCOL.md).

For every procedure and target, 2,000 calibration samples are drawn from a population whose accepted-set risk
R(lambda) is known (computed on a reference sample of 2,000,000 utterances). The family-wise error is the
fraction of samples in which the procedure returns a threshold with R(lambda*) > alpha; it must not exceed
delta plus three Monte Carlo standard errors. Two populations: independent utterances (utterance-level
certificate) and speakers with a random effect, ten utterances each (speaker-level certificate). The procedures
are run through the production code (asrr1.protocol.run_procedure). Writes results/sim_validity.json.
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asrr1.ltt import build_grid, unit_matrix  # noqa: E402
from asrr1.protocol import A12_PROCS, ALPHAS, DELTA, K_GRID, run_procedure, tune_start  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"
PROCS = ["union", "union_tfst", "wsr_tfst"] + A12_PROCS
REPS = 2000


def population(rng, n_spk, m, spk_sd):
    """Scores and clipped losses; errors are likelier at low scores and for 'hard' speakers."""
    b = rng.normal(0.0, spk_sd, n_spk).repeat(m)
    s = rng.normal(0.0, 1.0, n_spk * m) - 0.6 * b
    p_err = 1.0 / (1.0 + np.exp(1.4 * s + 1.5 - b))
    err = rng.random(s.size) < p_err
    loss = np.where(err, np.minimum(1.0, rng.beta(1.2, 6.0, s.size)), 0.0)
    groups = np.arange(n_spk).repeat(m)
    return s, loss, groups


class TrueRisk:
    """Population accepted-set risk R(lambda) from the reference sample, by binary search."""

    def __init__(self, ref_s, ref_l):
        o = np.argsort(ref_s)
        self.s = ref_s[o]
        self.tail = np.concatenate([np.cumsum(ref_l[o][::-1])[::-1], [0.0]])   # sum of losses with s >= s_i

    def __call__(self, lam):
        i = int(np.searchsorted(self.s, lam, side="left"))
        n = self.s.size - i
        return float(self.tail[i] / n) if n > 0 else 0.0


CONFIGS = {
    # name: (calibration units, tune units, utterances per unit, speaker sd, level)
    "utt": (300, 300, 1, 0.0, "utt"),
    "spk": (60, 30, 10, 0.7, "spk"),
    # powered configurations: large enough that the procedures certify binding targets often
    "utt_large": (3000, 1000, 1, 0.0, "utt"),
    "spk_large": (300, 100, 10, 0.7, "spk"),
    # Amendment 14: enough speakers that binding speaker-level targets are certified, so the check can fail there
    "spk_xl": (2000, 300, 10, 0.7, "spk"),
}


def one_rep(args):
    cfg, rep = args
    n_cal, n_tune, m, sd, level = CONFIGS[cfg]
    rng = np.random.default_rng(10_000 * list(CONFIGS).index(cfg) + rep)
    ts, tl, tg = population(rng, n_tune, m, sd)
    cs, cl, cg = population(rng, n_cal, m, sd)
    grid = build_grid(ts, K=K_GRID)
    out = []
    for alpha in ALPHAS:
        groups = cg if level == "spk" else None
        Y, af = unit_matrix(cl, cs, grid, alpha, groups=groups)
        k0 = tune_start(tl, ts, grid, alpha, groups=tg if level == "spk" else None)
        for p in PROCS:
            c = run_procedure(Y, af, grid, alpha, p, start=k0)
            out.append((alpha, p, bool(c.certified), float(c.lam_star) if c.certified else float("nan")))
    return out


def main():
    summary = {}
    for cfg in CONFIGS:
        n_cal, n_tune, m, sd, level = CONFIGS[cfg]
        ref_s, ref_l, _ = population(np.random.default_rng(99 + list(CONFIGS).index(cfg)), 2_000_000 // m, m, sd)
        true_risk = TrueRisk(ref_s, ref_l)
        with Pool(20) as pool:
            reps = pool.map(one_rep, [(cfg, r) for r in range(REPS)], chunksize=20)
        stats = {}
        for rep in reps:
            for alpha, p, cert, lam in rep:
                st = stats.setdefault(f"{p}|{alpha}", [0, 0])
                st[0] += cert
                st[1] += bool(cert and true_risk(lam) > alpha)
        se = np.sqrt(DELTA * (1 - DELTA) / REPS)
        res = {k: {"cert_rate": v[0] / REPS, "fwer": v[1] / REPS, "pass": bool(v[1] / REPS <= DELTA + 3 * se)}
               for k, v in stats.items()}
        full = float(ref_l.mean())
        summary[cfg] = {"full_risk": full, "reps": REPS, "limit": float(DELTA + 3 * se), "results": res,
                        "all_pass": bool(all(r["pass"] for r in res.values()))}
        worst = max(res.items(), key=lambda kv: kv[1]["fwer"])
        print(f"{cfg}: full-set risk {full:.4f}; worst FWER {worst[1]['fwer']:.4f} ({worst[0]}); "
              f"limit {DELTA + 3 * se:.4f}; all pass: {summary[cfg]['all_pass']}", flush=True)
    RES.mkdir(exist_ok=True)
    json.dump(summary, open(RES / "sim_validity.json", "w"), indent=1)


if __name__ == "__main__":
    main()
