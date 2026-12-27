"""Utterance-level confidence scores from per-token posterior statistics.

Every decoder in decode/ writes, for the 1-best hypothesis with tokens
t = 1..T, the arrays
    logp[t]  log-probability of the emitted token,
    ent[t]   Shannon entropy H_t = -sum_v p_tv log p_tv of the token posterior,
    ts[t]    sum_v p_tv^(1/3)  (Tsallis sum, index q = 1/3),
    p2[t]    second-largest posterior probability,
and the vocabulary size V. Training-free scores (higher = more confident):

  s1      mean_t logp[t]                      length-normalized log-posterior
  s2      exp(min_t logp[t])                  weakest-token probability
  mp      mean_t exp(logp[t])                 mean token probability
  ent_lin mean_t (1 - H_t / ln V)             Gibbs entropy, linear normalization
  ent_exp mean_t (V e^{-H_t} - 1) / (V - 1)   Gibbs entropy, exponential normalization
  ts_lin  mean_t (1 - S_t / S_max)            Tsallis entropy q = 1/3, linear normalization,
          S_t = (1 - ts[t]) / (q - 1),  S_max = (V^{1-q} - 1) / (1 - q)
  ts_min  min_t (1 - S_t / S_max)             same, minimum aggregation
  margin  mean_t (exp(logp[t]) - p2[t])       top-1 minus top-2 probability

The entropy family follows the training-free word-confidence measures of
Laptev and Ginsburg, aggregated over tokens by the arithmetic mean.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np

Q_TSALLIS = 1.0 / 3.0
TRAINING_FREE = ("s1", "s2", "mp", "ent_lin", "ent_exp", "ts_lin", "ts_min", "margin")
SCORES_VERSION = "scores-v2"


def utterance_scores(logp: Sequence[float], ent: Optional[Sequence[float]] = None,
                     ts: Optional[Sequence[float]] = None,
                     p2: Optional[Sequence[float]] = None,
                     V: Optional[int] = None) -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {k: None for k in TRAINING_FREE}
    if logp is None or len(logp) == 0:
        return out
    lp = np.asarray(logp, dtype=float)
    out["s1"] = float(lp.mean())
    out["s2"] = float(math.exp(lp.min()))
    out["mp"] = float(np.exp(lp).mean())
    if ent is not None and V:
        H = np.asarray(ent, dtype=float)
        out["ent_lin"] = float((1.0 - H / math.log(V)).mean())
        out["ent_exp"] = float(((V * np.exp(-H) - 1.0) / (V - 1.0)).mean())
    if ts is not None and V:
        q = Q_TSALLIS
        S = (1.0 - np.asarray(ts, dtype=float)) / (q - 1.0)
        S_max = (V ** (1.0 - q) - 1.0) / (1.0 - q)
        c_ts = 1.0 - S / S_max
        out["ts_lin"] = float(c_ts.mean())
        # minimum aggregation: the configuration recommended by Laptev and Ginsburg
        # (Tsallis, q = 1/3, exponential normalization, min over tokens); under min
        # aggregation exponential and linear normalization rank identically.
        out["ts_min"] = float(c_ts.min())
    if p2 is not None:
        out["margin"] = float((np.exp(lp) - np.asarray(p2, dtype=float)).mean())
    return out


def feature_vector(rec: Dict) -> np.ndarray:
    """Features for the learned confidence estimators (CEM, CER regressor)."""
    lp = np.asarray(rec.get("logp") or [0.0], dtype=float)
    ent = np.asarray(rec.get("ent") or [0.0], dtype=float)
    T = len(rec.get("logp") or [])
    dur = float(rec.get("duration_s") or 0.0)
    p = np.exp(lp)
    return np.array([
        lp.mean(), lp.min(), lp.std(), np.median(lp),
        p.mean(), (p < 0.5).mean(), (p < 0.9).mean(),
        ent.mean(), ent.max(), ent.std(),
        T, dur, T / max(dur, 1e-3),
    ], dtype=float)
