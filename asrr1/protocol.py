"""Shared protocol pieces (protocol/PROTOCOL.md): procedures, learned scores,
one calibrate-and-evaluate step, and KS shift distance."""
from __future__ import annotations

import os

from typing import Dict, List, Optional

import numpy as np

from .ltt import build_grid, certify, certify_union, evaluate, unit_matrix

import os as _os

DELTA = float(_os.environ.get("ASRR1_DELTA", "0.1"))  # Amendment 11 reruns override it
ALPHAS = [0.01, 0.015, 0.02, 0.03, 0.05, 0.10]
K_GRID = 200
KS_WARN = 0.15

PROCEDURES = {
    # name: list of (pvalue, procedure, delta share); a single entry = plain procedure
    "union": [("hb", "bonferroni", DELTA / 2), ("eb", "bonferroni", DELTA / 2)],
    "hb": [("hb", "bonferroni", DELTA)],
    "eb": [("eb", "bonferroni", DELTA)],
    "wsr": [("wsr", "bonferroni", DELTA)],
    "hb_fst": [("hb", "fst", DELTA)],
    "eb_fst": [("eb", "fst", DELTA)],
    "wsr_fst": [("wsr", "fst", DELTA)],
    # Amendment 7: fixed sequence with the order set on the tune split
    "union_tfst": [("hb", "tfst", DELTA / 2), ("eb", "tfst", DELTA / 2)],
    "hb_tfst": [("hb", "tfst", DELTA)],
    "eb_tfst": [("eb", "tfst", DELTA)],
    "wsr_tfst": [("wsr", "tfst", DELTA)],
    # Amendment 12: peak test, fallback test (Wiens 2003) and SGR (Geifman and El-Yaniv 2017)
    "union_peak": [("hb", "peak", DELTA / 2), ("eb", "peak", DELTA / 2)],
    "hb_peak": [("hb", "peak", DELTA)],
    "eb_peak": [("eb", "peak", DELTA)],
    "wsr_peak": [("wsr", "peak", DELTA)],
    "union_fb": [("hb", "fallback", DELTA / 2), ("eb", "fallback", DELTA / 2)],
    "hb_fb": [("hb", "fallback", DELTA)],
    "eb_fb": [("eb", "fallback", DELTA)],
    "wsr_fb": [("wsr", "fallback", DELTA)],
    "sgr": [("hb", "sgr", DELTA)],
}
TFST = ("union_tfst", "hb_tfst", "eb_tfst", "wsr_tfst",
        "union_peak", "hb_peak", "eb_peak", "wsr_peak", "union_fb", "hb_fb", "eb_fb", "wsr_fb")
A12_PROCS = ["union_peak", "hb_peak", "eb_peak", "wsr_peak", "union_fb", "hb_fb", "eb_fb", "wsr_fb", "sgr"]


def tune_start(tune_cer, tune_scores, grid, alpha, groups=None) -> int:
    """Grid index with the largest tune-split margin alpha - mean(Y) (Amendment 7)."""
    Yt, _ = unit_matrix(tune_cer, tune_scores, grid, alpha, groups=groups)
    return int(np.argmax(alpha - Yt.mean(axis=1)))


def run_procedure(Y, af, grid, alpha, name, start=None):
    parts = PROCEDURES[name]
    if any(p in ("tfst", "peak", "fallback") for _, p, _ in parts) and start is None:
        raise ValueError(f"{name} needs a tune-split start index")
    if len(parts) == 1:
        pv, proc, d = parts[0]
        return certify(Y, af, grid, alpha, d, pv, proc, start=start)
    return certify_union(Y, af, grid, alpha, parts, start=start)


def ks_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.sort(a[np.isfinite(a)])
    b = np.sort(b[np.isfinite(b)])
    if a.size == 0 or b.size == 0:
        return float("nan")
    allv = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, allv, side="right") / a.size
    cdf_b = np.searchsorted(b, allv, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


def fit_learned_scores(tune: Dict[str, np.ndarray]):
    """Fit the two learned confidence estimators on the tune split only."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = tune["feats"]
    ok = np.all(np.isfinite(X), axis=1) & (tune["n_tok"] > 0)
    X, c = X[ok], tune["cer"][ok]
    cem = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    cem.fit(X, (c == 0).astype(int))
    reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
    reg.fit(X, c)
    return cem, reg


def learned_scores(models, d: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    cem, reg = models
    X = d["feats"]
    ok = np.all(np.isfinite(X), axis=1) & (d["n_tok"] > 0)
    s_cem = np.full(X.shape[0], np.nan)
    s_reg = np.full(X.shape[0], np.nan)
    if ok.any():
        s_cem[ok] = cem.predict_proba(X[ok])[:, 1]
        s_reg[ok] = -reg.predict(X[ok])
    return {"cem": s_cem, "reg": s_reg}


def plugin_threshold(losses, scores, grid, alpha):
    """Uncertified baseline: most permissive grid point with calibration
    accepted macro-CER <= alpha."""
    best = None
    best_af = -1.0
    for lam in grid:
        a = scores >= lam
        if not a.any():
            continue
        af = a.mean()
        if losses[a].mean() <= alpha and af > best_af:
            best, best_af = lam, af
    return best


def clt_threshold(losses, scores, grid, alpha, z=1.2816):
    """Uncertified baseline (Amendment 12): most permissive grid point whose calibration accepted macro-CER
    plus z standard errors (normal approximation, utterances independent) is at most alpha."""
    best, best_af = None, -1.0
    for lam in grid:
        a = scores >= lam
        n = int(a.sum())
        if n < 2:
            continue
        la = losses[a]
        ucb = la.mean() + z * la.std(ddof=1) / np.sqrt(n)
        if ucb <= alpha and a.mean() > best_af:
            best, best_af = lam, a.mean()
    return best


def oracle_accept(losses, scores, grid, alpha):
    """Descriptive (Amendment 12): largest acceptance on an evaluation set whose accepted-set macro-CER is at
    most alpha, over the same grid; the price of certification is the gap to it."""
    best = 0.0
    for lam in grid:
        a = scores >= lam
        if a.any() and losses[a].mean() <= alpha:
            best = max(best, float(a.mean()))
    return best


def bootstrap_threshold(losses, scores, groups, grid, alpha, B=500, q=0.9, seed=0):
    """Uncertified cluster-aware baseline (Amendment 10): most permissive grid point whose speaker-bootstrap
    q-quantile of the calibration accepted-set macro-CER is at most alpha."""
    l = np.asarray(losses, float)
    s = np.asarray(scores, float)
    _, inv, _ = np.unique(np.asarray(groups), return_inverse=True, return_counts=True)
    J = inv.max() + 1
    acc = (s[None, :] >= grid[:, None]).astype(float)          # (K, n)
    Ls = np.zeros((grid.size, J)); As = np.zeros((grid.size, J))
    np.add.at(Ls.T, inv, (acc * l[None, :]).T)
    np.add.at(As.T, inv, acc.T)
    rng = np.random.default_rng(seed)
    W = rng.multinomial(J, np.full(J, 1.0 / J), size=B).astype(float)  # (B, J) speaker resampling weights
    num, den = W @ Ls.T, W @ As.T                              # (B, K)
    with np.errstate(invalid="ignore", divide="ignore"):
        ucb = np.nanquantile(np.where(den > 0, num / den, np.nan), q, axis=0)
    ok = np.where(np.isfinite(ucb) & (ucb <= alpha))[0]
    if ok.size == 0:
        return None
    af = acc.mean(axis=1)
    return float(grid[ok[np.argmax(af[ok])]])


def calibrate_and_evaluate(cal: Dict, tune_scores: np.ndarray, score_key_cal: np.ndarray,
                           evals: Dict[str, Dict], eval_scores: Dict[str, np.ndarray],
                           alphas: List[float], procs: List[str], levels=("utt",),
                           with_plugin: bool = True, tune: Optional[Dict] = None,
                           with_a12: bool = False) -> List[Dict]:
    """One reseed, one score. Returns a flat list of result rows."""
    grid = build_grid(tune_scores, K=K_GRID)
    rows = []
    for alpha in alphas:
        mats = {}
        if "utt" in levels:
            mats["utt"] = unit_matrix(cal["cer"], score_key_cal, grid, alpha)
        if "spk" in levels:
            mats["spk"] = unit_matrix(cal["cer"], score_key_cal, grid, alpha, groups=cal["speaker"])
        for level, (Y, af) in mats.items():
            k0 = None
            if tune is not None and any(p in TFST for p in procs):
                k0 = tune_start(tune["cer"], tune_scores, grid, alpha,
                                groups=tune["speaker"] if level == "spk" else None)
            for pname in procs:
                if pname in TFST and k0 is None:
                    continue
                c = run_procedure(Y, af, grid, alpha, pname, start=k0 if pname in TFST else None)
                for ename, ed in evals.items():
                    es = eval_scores[ename]
                    if c.certified:
                        ev = evaluate(ed["cer"], es, c.lam_star, groups=ed["speaker"])
                    else:
                        ev = {"accept_frac": 0.0, "acc_macro_cer": float("nan"), "acc_spk_cer": float("nan")}
                    risk = ev["acc_spk_cer"] if level == "spk" else ev["acc_macro_cer"]
                    rows.append({"alpha": alpha, "level": level, "proc": pname, "eval": ename,
                                 "certified": c.certified, "lam": c.lam_star,
                                 "cal_accept": c.cal_accept_frac, "n_units": c.n_units,
                                 **ev, "violation": bool(c.certified and risk > alpha)})
        if with_plugin:
            lam_boot = bootstrap_threshold(cal["cer"], score_key_cal, cal["speaker"], grid, alpha)
            for ename, ed in evals.items():
                es = eval_scores[ename]
                ev = (evaluate(ed["cer"], es, lam_boot, groups=ed["speaker"]) if lam_boot is not None else
                      {"accept_frac": 0.0, "acc_macro_cer": float("nan"), "acc_spk_cer": float("nan")})
                rows.append({"alpha": alpha, "level": "utt", "proc": "boot", "eval": ename,
                             "certified": lam_boot is not None,
                             "lam": float("nan") if lam_boot is None else lam_boot,
                             **ev, "violation": bool(lam_boot is not None and ev["acc_macro_cer"] > alpha)})
            if with_a12:
                lam_clt = clt_threshold(cal["cer"], score_key_cal, grid, alpha)
                for ename, ed in evals.items():
                    es = eval_scores[ename]
                    ev = (evaluate(ed["cer"], es, lam_clt, groups=ed["speaker"]) if lam_clt is not None else
                          {"accept_frac": 0.0, "acc_macro_cer": float("nan"), "acc_spk_cer": float("nan")})
                    rows.append({"alpha": alpha, "level": "utt", "proc": "clt", "eval": ename,
                                 "certified": lam_clt is not None,
                                 "lam": float("nan") if lam_clt is None else float(lam_clt),
                                 **ev, "violation": bool(lam_clt is not None and ev["acc_macro_cer"] > alpha)})
                    rows.append({"alpha": alpha, "level": "utt", "proc": "oracle", "eval": ename,
                                 "certified": True, "lam": float("nan"),
                                 "accept_frac": oracle_accept(ed["cer"], es, grid, alpha),
                                 "acc_macro_cer": float("nan"), "acc_spk_cer": float("nan"),
                                 "violation": False})
            lam = plugin_threshold(cal["cer"], score_key_cal, grid, alpha)
            for ename, ed in evals.items():
                es = eval_scores[ename]
                if lam is None:
                    ev = {"accept_frac": 0.0, "acc_macro_cer": float("nan"), "acc_spk_cer": float("nan")}
                else:
                    ev = evaluate(ed["cer"], es, lam, groups=ed["speaker"])
                rows.append({"alpha": alpha, "level": "utt", "proc": "plugin", "eval": ename,
                             "certified": lam is not None, "lam": float("nan") if lam is None else float(lam),
                             **ev, "violation": bool(lam is not None and ev["acc_macro_cer"] > alpha)})
    return rows
