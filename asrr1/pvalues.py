"""Valid p-values for H0: E[Y] >= alpha, from n i.i.d. draws of Y in [0, 1].

hb   Hoeffding-Bentkus (Bates et al., 2021): uses only the [0, 1] range.
eb   Empirical-Bernstein (Maurer & Pontil, 2009, Thm 4), inverted in closed
     form; identical to asr_gate.ltt.eb_pvalue (re-implemented here so the
     library has no import-time dependency on the old package).
wsr  Betting test (Waudby-Smith & Ramdas, 2024): the capital process
     K_t = prod_{i<=t} (1 + lam_i (alpha - Y_i)) is a nonnegative
     supermartingale under H0 for any predictable lam_i in [0, 1/(1-alpha)];
     by Ville's inequality p = min(1, 1 / max_t K_t) is a valid p-value.
     Bets follow the approximate GRAPA rule, truncated at c/(1-alpha).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import binom

__all__ = ["hb_pvalue", "eb_pvalue", "wsr_pvalue", "PVALUES"]


def _kl_bernoulli(a: float, b: float) -> float:
    """Binary KL h1(a, b) with 0 log 0 = 0."""
    a = min(max(a, 0.0), 1.0)
    b = min(max(b, 1e-12), 1 - 1e-12)
    t1 = 0.0 if a <= 0.0 else a * math.log(a / b)
    t2 = 0.0 if a >= 1.0 else (1 - a) * math.log((1 - a) / (1 - b))
    return t1 + t2


def hb_pvalue(y: np.ndarray, alpha: float) -> float:
    y = np.asarray(y, dtype=float)
    n = y.size
    if n == 0:
        return 1.0
    ybar = float(y.mean())
    if ybar >= alpha:
        return 1.0
    p_hoeff = math.exp(-n * _kl_bernoulli(ybar, alpha))
    p_bent = math.e * float(binom.cdf(math.ceil(n * ybar), n, alpha))
    return float(min(1.0, p_hoeff, p_bent))


def eb_pvalue(y: np.ndarray, alpha: float) -> float:
    y = np.asarray(y, dtype=float)
    n = y.size
    if n == 0:
        return 1.0
    ybar = float(y.mean())
    target = alpha - ybar
    if target <= 0.0 or n < 2:
        return 1.0
    v_hat = float(np.var(y, ddof=1))
    a = 7.0 / (3.0 * (n - 1))
    b = math.sqrt(2.0 * v_hat / n)
    t = (-b + math.sqrt(b * b + 4.0 * a * target)) / (2.0 * a)
    return float(min(1.0, 2.0 * math.exp(-t * t)))


def wsr_pvalue(y: np.ndarray, alpha: float, c: float = 0.75,
               order_seed: int = 0) -> float:
    """Betting p-value; the observation order is a fixed seeded permutation
    (data-independent), which preserves validity for i.i.d. draws."""
    y = np.asarray(y, dtype=float)
    n = y.size
    if n == 0:
        return 1.0
    if order_seed is not None:
        y = y[np.random.default_rng(order_seed).permutation(n)]
    lam_max = c / (1.0 - alpha)
    # predictable running moments (prior counts keep early bets small)
    csum = np.concatenate([[0.0], np.cumsum(y)[:-1]])
    csq = np.concatenate([[0.0], np.cumsum(y * y)[:-1]])
    t = np.arange(n, dtype=float)
    mu = (alpha + csum) / (t + 1.0)          # shrunk toward alpha
    var = (0.25 + csq - 2 * mu * csum + t * mu * mu) / (t + 1.0)
    var = np.maximum(var, 1e-8)
    gap = alpha - mu
    lam = np.clip(gap / (var + gap * gap), 0.0, lam_max)
    log_k = np.cumsum(np.log1p(lam * (alpha - y)))
    max_log_k = float(np.max(log_k))
    return float(min(1.0, math.exp(-max_log_k))) if max_log_k > 0 else 1.0


PVALUES = {"hb": hb_pvalue, "eb": eb_pvalue, "wsr": wsr_pvalue}
