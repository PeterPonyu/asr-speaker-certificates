"""Learn-then-Test selective-risk certificates over a PRE-SPECIFIED grid.

Notation. Utterance u has loss l_u in [0, 1] (clipped CER), confidence s_u,
and speaker g(u). A threshold lam accepts u iff s_u >= lam.

Utterance level (units are utterances, assumed exchangeable):
    Y_u(lam) = alpha + (l_u - alpha) 1{s_u >= lam}.
    E[Y] <= alpha  <=>  R_utt(lam) = E[l 1{s>=lam}] / E[1{s>=lam}] <= alpha.

Speaker level (units are speakers, assumed exchangeable; arbitrary
dependence among a speaker's utterances):
    Y_j(lam) = alpha + (1/m_j) sum_{u in j} (l_u - alpha) 1{s_u >= lam},
    E[Y] <= alpha  <=>  R_spk(lam) = E_j[L_j(lam)] / E_j[A_j(lam)] <= alpha,
    the speaker-weighted selective risk (each speaker carries equal weight).

The grid must not depend on the calibration data: it is built from the
scores of a disjoint tune split (build_grid) and passed in.

Procedures
    bonferroni : test every grid point at level delta/K and keep the most
                 permissive rejected point.
    fst        : fixed-sequence testing from the most conservative grid point
                 downward at level delta, stopping at the first non-rejection.
Both control the family-wise error at delta (Angelopoulos et al., LTT),
which yields Pr(R(lam*) <= alpha) >= 1 - delta.

A union of several procedures with deltas summing to delta (e.g. HB at
delta/2 and EB at delta/2) is also valid by the union bound, whatever
procedure an analyst would have preferred after seeing pilot data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .pvalues import PVALUES

__all__ = ["build_grid", "unit_matrix", "certify", "certify_union", "Cert"]


def build_grid(tune_scores: np.ndarray, K: int = 200,
               min_accept_frac: float = 0.1) -> np.ndarray:
    """Ascending grid of K thresholds = quantiles of the TUNE scores whose
    tune acceptance ranges from 100% down to min_accept_frac."""
    s = np.asarray(tune_scores, dtype=float)
    s = s[np.isfinite(s)]
    qs = np.linspace(0.0, 1.0 - min_accept_frac, K)
    grid = np.quantile(s, qs)
    grid[0] = -np.inf  # most permissive point accepts everything
    return np.unique(grid)


def unit_matrix(losses: np.ndarray, scores: np.ndarray, grid: np.ndarray,
                alpha: float, groups: Optional[np.ndarray] = None
                ) -> Tuple[np.ndarray, np.ndarray]:
    """Return (Y, accept_frac) with Y of shape (K, n_units).

    groups=None -> utterance units; otherwise speaker units (equal weight)."""
    l = np.asarray(losses, dtype=float)
    s = np.asarray(scores, dtype=float)
    acc = s[None, :] >= grid[:, None]                     # (K, n_utt)
    z = (l[None, :] - alpha) * acc                         # (K, n_utt)
    if groups is None:
        return alpha + z, acc.mean(axis=1)
    g = np.asarray(groups)
    _, inv, counts = np.unique(g, return_inverse=True, return_counts=True)
    J = counts.size
    zs = np.zeros((grid.size, J))
    As = np.zeros((grid.size, J))
    np.add.at(zs.T, inv, z.T)
    np.add.at(As.T, inv, acc.T.astype(float))
    zs /= counts[None, :]
    As /= counts[None, :]
    return alpha + zs, As.mean(axis=1)


@dataclass
class Cert:
    certified: bool
    lam_star: float
    k_star: Optional[int]
    cal_accept_frac: float
    pvalues: np.ndarray = field(repr=False)
    procedure: str = ""
    pvalue: str = ""
    delta: float = 0.0
    n_units: int = 0


def certify(Y: np.ndarray, accept_frac: np.ndarray, grid: np.ndarray,
            alpha: float, delta: float, pvalue: str = "eb",
            procedure: str = "bonferroni", wsr_seed: int = 0,
            start: Optional[int] = None) -> Cert:
    K, n = Y.shape
    if procedure in ("tfst", "peak", "fallback") and start is None:
        raise ValueError(f"{procedure} needs a start index set on the tune split")
    pf = PVALUES[pvalue]
    if pvalue == "wsr":
        p = np.array([pf(Y[k], alpha, order_seed=wsr_seed) for k in range(K)])
    else:
        p = np.array([pf(Y[k], alpha) for k in range(K)])
    k_star = None
    if procedure == "bonferroni":
        rej = np.where(p <= delta / K)[0]
        if rej.size:
            k_star = int(rej[np.argmax(accept_frac[rej])])
    elif procedure in ("fst", "tfst"):
        # fst: most conservative grid point first; tfst: start at `start`, an index chosen
        # on the tune split (never on calibration data), then toward larger acceptance
        first = K - 1 if procedure == "fst" else int(start)
        for k in range(first, -1, -1):
            if p[k] <= delta:
                k_star = k
            else:
                break
    elif procedure == "peak":
        # Amendment 12: a single test at the tune-split margin peak
        if p[int(start)] <= delta:
            k_star = int(start)
    elif procedure == "fallback":
        # Amendment 12, Wiens (2003) fallback: weight 1/2 on the peak, 1/2 spread over the eight
        # nearest stricter grid points (peak outward), then weight-zero steps toward larger
        # acceptance that inherit the level of a rejected predecessor
        k_star = _fallback(p, accept_frac, int(start), delta)
    elif procedure == "sgr":
        # Amendment 12, Geifman and El-Yaniv (2017): binary search, ceil(log2 K) tests at
        # delta / ceil(log2 K); index 0 is the most permissive grid point
        k_star = _sgr(p, accept_frac, delta)
    else:
        raise ValueError(procedure)
    if k_star is None:
        return Cert(False, float("nan"), None, 0.0, p, procedure, pvalue, delta, n)
    return Cert(True, float(grid[k_star]), k_star, float(accept_frac[k_star]),
                p, procedure, pvalue, delta, n)


def fallback_order(K: int, start: int, n_side: int = 8):
    """Hypothesis order and weights of the fallback test (Amendment 12)."""
    order, w = [start], [0.5]
    side = [k for k in range(start + 1, min(K, start + 1 + n_side))]
    order += side
    w += [0.5 / n_side] * len(side)          # missing points at the grid edge keep their weight unused
    order += list(range(start - 1, -1, -1))  # toward larger acceptance, weight zero
    w += [0.0] * start
    return order, np.array(w)


def _fallback(p: np.ndarray, accept_frac: np.ndarray, start: int, delta: float):
    order, w = fallback_order(p.size, start)
    level_prev, rejected_prev, rej = 0.0, False, []
    for k, wi in zip(order, w):
        level = delta * wi + (level_prev if rejected_prev else 0.0)
        rejected_prev = bool(level > 0 and p[k] <= level)
        level_prev = level
        if rejected_prev:
            rej.append(k)
    if not rej:
        return None
    return int(max(rej, key=lambda k: accept_frac[k]))


def _sgr(p: np.ndarray, accept_frac: np.ndarray, delta: float):
    K = p.size
    steps = int(np.ceil(np.log2(K)))
    lo, hi, best = 0, K - 1, None
    for _ in range(steps):
        if lo > hi:
            break
        mid = (lo + hi) // 2
        if p[mid] <= delta / steps:
            if best is None or accept_frac[mid] > accept_frac[best]:
                best = mid
            hi = mid - 1      # try more permissive thresholds
        else:
            lo = mid + 1      # move to stricter thresholds
    return None if best is None else int(best)


def certify_union(Y, accept_frac, grid, alpha,
                  parts: Sequence[Tuple[str, str, float]], start: Optional[int] = None) -> Cert:
    """Union of procedures: parts = [(pvalue, procedure, delta_i), ...] with
    sum(delta_i) = delta. Returns the most permissive certified point."""
    best = None
    for pv, proc, d in parts:
        c = certify(Y, accept_frac, grid, alpha, d, pv, proc, start=start)
        if c.certified and (best is None or c.cal_accept_frac > best.cal_accept_frac):
            best = c
    tot = float(sum(d for _, _, d in parts))
    if best is None:
        return Cert(False, float("nan"), None, 0.0, np.array([]), "union",
                    "+".join(p for p, _, _ in parts), tot, Y.shape[1])
    best.procedure, best.delta = "union:" + "+".join(f"{p}/{q}" for p, q, _ in parts), tot
    return best


def evaluate(losses: np.ndarray, scores: np.ndarray, lam: float,
             groups: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Accepted-set statistics of threshold lam on an evaluation set."""
    l = np.asarray(losses, float)
    s = np.asarray(scores, float)
    if not np.isfinite(lam) and np.isnan(lam):
        return {"accept_frac": 0.0, "acc_macro_cer": float("nan"),
                "acc_spk_cer": float("nan")}
    a = s >= lam
    out = {"accept_frac": float(a.mean()),
           "acc_macro_cer": float(l[a].mean()) if a.any() else float("nan")}
    if groups is not None:
        g = np.asarray(groups)
        _, inv, cnt = np.unique(g, return_inverse=True, return_counts=True)
        Ls = np.bincount(inv, weights=l * a) / cnt
        As = np.bincount(inv, weights=a.astype(float)) / cnt
        out["acc_spk_cer"] = float(Ls.mean() / As.mean()) if As.mean() > 0 else float("nan")
    return out
