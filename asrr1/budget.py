"""Unit budget of distribution-free selective-risk certificates.

Proposition (unit budget). Let Y_1..Y_n be i.i.d. on [0, 1] with law P and
mean mu < alpha, and let phi be any test of H0: E[Y] >= alpha that is valid
at level d for EVERY law on [0, 1]. Then
        P_P(phi rejects) <= d * (1 - p*)^(-n),   p* = (alpha - mu)/(1 - mu).
Proof. For p > p*, Q = (1 - p) P + p * Dirac(1) has mean > alpha, so
P_Q(reject) <= d. With probability (1 - p)^n all n draws under Q come from
the P component, and on that event the sample has law P^n; hence
P_Q(reject) >= (1 - p)^n P_P(reject). Let p decrease to p*.

Consequence. Power gamma at a threshold with acceptance pi and selective risk
R (so mu = alpha - pi (alpha - R)) needs at least
        n_min = ln(gamma / d) / (-ln(1 - p*))  units,
with d = delta for fixed-sequence testing or delta/K under Bonferroni. Under
speaker clustering the exchangeable unit is the speaker, so n counts
calibration SPEAKERS, not utterances, and pi, R are speaker-weighted.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["p_star", "n_min", "n_min_curve", "n_min_bonferroni"]


def p_star(alpha: float, pi: float, R: float) -> float:
    mu = alpha - pi * (alpha - R)
    if mu >= alpha:
        return 0.0
    return (alpha - mu) / (1.0 - mu)


def n_min(alpha: float, pi: float, R: float, d: float, gamma: float = 0.5) -> float:
    ps = p_star(alpha, pi, R)
    if ps <= 0.0:
        return float("inf")
    if gamma <= d:
        return 0.0
    return math.log(gamma / d) / (-math.log1p(-ps))


def n_min_curve(alpha: float, accept_frac: np.ndarray, risk: np.ndarray,
                d: float, gamma: float = 0.5) -> float:
    """Smallest n_min over a threshold path (pi(lam), R(lam)) estimated on a
    large reference sample: the budget below which NO distribution-free
    certificate at level d has power gamma at any threshold."""
    best = float("inf")
    for pi, R in zip(accept_frac, risk):
        if pi > 0 and np.isfinite(R) and R < alpha:
            best = min(best, n_min(alpha, float(pi), float(R), d, gamma))
    return best


def n_min_bonferroni(alpha: float, accept_frac: np.ndarray, risk: np.ndarray, delta: float,
                     gamma: float = 0.5) -> float:
    """Exact Bonferroni budget (Amendment 12): applying the proposition to every grid point k at level delta/K,
    a Bonferroni procedure is non-vacuous with probability at most (delta/K) sum_k (1 - p*_k)^(-n). Returns the
    smallest n at which that bound reaches gamma (bisection on a continuous n)."""
    K = len(accept_frac)
    ps = np.array([p_star(alpha, float(pi), float(R)) for pi, R in zip(accept_frac, risk)
                   if pi > 0 and np.isfinite(R) and R < alpha])
    ps = ps[ps > 0]
    if ps.size == 0:
        return float("inf")
    logc = -np.log1p(-ps)

    def bound(n):
        return float(delta / K * np.exp(np.clip(n * logc, None, 700)).sum())

    if bound(0.0) >= gamma:
        return 0.0
    lo, hi = 0.0, 1.0
    while bound(hi) < gamma:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if bound(mid) < gamma else (lo, mid)
    return hi

