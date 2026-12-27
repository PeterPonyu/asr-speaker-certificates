"""Neural utterance-level confidence estimator (protocol/PROTOCOL.md, Amendment 12, "Neural estimator").

Per token t = 1..T of the 1-best hypothesis, six inputs:
  0  logp_t                    log-probability of the emitted token, clipped at LOGP_FLOOR
  1  H_t                       Shannon entropy of the token posterior (nats), as decoded
  2  c_t = 1 - S_t / S_max     Tsallis confidence, q = 1/3, linear normalization; the definition of
                               scores.utterance_scores (ts_lin / ts_min), replicated per token
  3  p2_t                      second-largest posterior, as decoded
  4  logp_t - log p2_t         with logp_t clipped as in 0 and p2_t floored at P2_FLOOR
  5  t / T                     relative position
A two-layer bidirectional GRU (hidden size 32) reads the standardized inputs; its outputs are mean- and
min-pooled over the tokens and a linear layer with a sigmoid predicts the clipped utterance CER. Training
minimizes binary cross-entropy on the fractional target with Adam (lr 1e-3, batch 64, at most 30 epochs),
early stopping with patience 3 on a random 20% of the tune speakers, best epoch restored. The score is minus
the predicted CER (higher = more confident); utterances without tokens get NaN.
"""
from __future__ import annotations

import copy
import json
import os
import random
import time
from contextlib import contextmanager
from typing import Dict, List, Optional

# Deterministic cuBLAS (used by the GRU on CUDA) needs this before its first handle is created; it has no
# effect if other code already ran cuBLAS in this process.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence  # noqa: E402

from .scores import Q_TSALLIS  # noqa: E402

# Clipping, applied identically to every split. logp is clipped at -30 (p ~ 1e-13), which bounds inputs 0
# and 4 if a decoder ever emits a near-impossible token. The decoders store p2 rounded to 5 decimals, so a
# stored 0 means p2 < 5e-6; p2 is floored at that half-step before its logarithm (input 4 only), so the
# rounding does not create an unbounded log-ratio.
LOGP_FLOOR = -30.0
P2_FLOOR = 5e-6
N_FEAT = 6
HIDDEN, LAYERS = 32, 2
LR, BATCH, MAX_EPOCHS, PATIENCE, VAL_FRAC = 1e-3, 64, 30, 3, 0.2
_EVAL_CHUNK = 1024


def _record_features(r: Dict) -> np.ndarray:
    T = len(r.get("logp") or [])
    if T == 0:
        return np.zeros((0, N_FEAT), dtype=np.float32)
    V = r.get("V")
    ent, ts, p2 = r.get("ent"), r.get("ts"), r.get("p2")
    if not V or any(a is None or len(a) != T for a in (ent, ts, p2)):
        raise ValueError(f"{r.get('utt_id')}: ent/ts/p2 or V missing, or not of the length of logp")
    lp = np.maximum(np.asarray(r["logp"], dtype=float), LOGP_FLOOR)
    # Tsallis confidence exactly as in scores.utterance_scores (no clipping there, none here)
    q = Q_TSALLIS
    S = (1.0 - np.asarray(ts, dtype=float)) / (q - 1.0)
    S_max = (V ** (1.0 - q) - 1.0) / (1.0 - q)
    c_ts = 1.0 - S / S_max
    p2 = np.asarray(p2, dtype=float)
    gap = lp - np.log(np.maximum(p2, P2_FLOOR))
    pos = np.arange(1, T + 1, dtype=float) / T
    return np.column_stack([lp, np.asarray(ent, dtype=float), c_ts, p2, gap, pos]).astype(np.float32)


def token_features(path: str) -> Dict[str, np.ndarray]:
    """utt_id -> float32 array (T, 6), in file order (the order of load_decoded)."""
    out: Dict[str, np.ndarray] = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            u = r["utt_id"]
            if u in out:
                raise ValueError(f"{path}: duplicate utt_id {u}")
            out[u] = _record_features(r)
    return out


def aligned_features(path: str, d: Dict[str, np.ndarray]) -> List[np.ndarray]:
    """Token features in the order of d["utt_id"] (a load_decoded dict, possibly subset)."""
    tf = token_features(path)
    ids = d["utt_id"].tolist()
    missing = [u for u in ids if u not in tf]
    if missing:
        raise KeyError(f"{len(missing)} utt_ids not in {path}, e.g. {missing[:3]}")
    out = [tf[u] for u in ids]
    if "n_tok" in d and [a.shape[0] for a in out] != np.asarray(d["n_tok"]).tolist():
        raise ValueError(f"{path}: token counts differ from d['n_tok']")
    return out


class NeuralCER(nn.Module):
    """BiGRU over standardized token inputs -> mean+min pooling -> linear logit of the clipped CER."""

    def __init__(self, mu: np.ndarray, sd: np.ndarray):
        super().__init__()
        self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32))
        self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32))
        self.gru = nn.GRU(N_FEAT, HIDDEN, num_layers=LAYERS, bidirectional=True, batch_first=True)
        self.out = nn.Linear(4 * HIDDEN, 1)
        self.info: Dict = {}

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """x (B, L, 6) raw features, zero-padded; lengths (B,) int64 on CPU, all >= 1. Returns logits (B,)."""
        x = (x - self.mu) / self.sd
        h, _ = self.gru(pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False))
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=x.shape[1])
        n = lengths.to(x.device)
        mask = (torch.arange(x.shape[1], device=x.device)[None, :] < n[:, None]).unsqueeze(-1)
        mean = (h * mask).sum(1) / n[:, None]
        mn = h.masked_fill(~mask, float("inf")).amin(1)
        return self.out(torch.cat([mean, mn], dim=1)).squeeze(1)


@contextmanager
def _deterministic(dev: torch.device):
    """Deterministic cuDNN / algorithms for the duration of a fit or scoring call, and a single intra-op thread
    on the CPU (the model is too small to gain from threads, which on a loaded machine slow a step by orders of
    magnitude, and a fixed thread count keeps CPU reductions reproducible). Previous settings are restored."""
    old = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
           torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
           torch.get_num_threads())
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.use_deterministic_algorithms(True, warn_only=True)
    if dev.type == "cpu":
        torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = old[0], old[1]
        torch.use_deterministic_algorithms(old[2], warn_only=old[3])
        if torch.get_num_threads() != old[4]:
            torch.set_num_threads(old[4])


def _pad(fs: List[np.ndarray], device: torch.device):
    lengths = torch.tensor([f.shape[0] for f in fs], dtype=torch.int64)
    X = np.zeros((len(fs), int(lengths.max()), N_FEAT), dtype=np.float32)
    for i, f in enumerate(fs):
        X[i, :f.shape[0]] = f
    return torch.from_numpy(X).to(device), lengths


def _mean_bce(model: NeuralCER, X: torch.Tensor, lengths: torch.Tensor, y: torch.Tensor) -> float:
    model.eval()
    tot = 0.0
    with torch.no_grad():
        for b in range(0, X.shape[0], _EVAL_CHUNK):
            L = lengths[b:b + _EVAL_CHUNK]
            z = model(X[b:b + _EVAL_CHUNK, :int(L.max())], L)
            tot += float(nn.functional.binary_cross_entropy_with_logits(z, y[b:b + _EVAL_CHUNK], reduction="sum"))
    return tot / X.shape[0]


def fit_neural(feats: List[np.ndarray], cer: np.ndarray, speakers: np.ndarray, seed: int,
               device: Optional[str] = None) -> NeuralCER:
    """Fit on the passed (tune-split) utterances only. A random 20% of their speakers (at least one) is held
    out for early stopping; standardization statistics are the per-input token mean and standard deviation
    over the remaining (fitting) utterances. Utterances without tokens are not trained on."""
    t0 = time.perf_counter()
    cer, speakers = np.asarray(cer, dtype=float), np.asarray(speakers)
    if not len(feats) == cer.size == speakers.size:
        raise ValueError("feats, cer and speakers differ in length")
    lens = np.array([f.shape[0] for f in feats])
    ok = lens > 0
    if not np.all(np.isfinite(cer[ok])):
        raise ValueError("non-finite CER")
    y_all = np.clip(cer, 0.0, 1.0)  # textnorm.cer is already clipped; kept as a guard
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)  # every split and shuffle below draws from this local generator

    spk = np.array(sorted(set(speakers[ok].tolist())))
    if spk.size < 2:
        raise ValueError("need at least two speakers with tokens")
    n_val = max(1, int(round(VAL_FRAC * spk.size)))
    val_spk = spk[rng.permutation(spk.size)[:n_val]]
    is_val = np.isin(speakers, val_spk)
    tr, va = np.flatnonzero(ok & ~is_val), np.flatnonzero(ok & is_val)

    tok = np.concatenate([feats[i] for i in tr]).astype(float)
    mu, sd = tok.mean(0), tok.std(0)
    sd[sd < 1e-8] = 1.0

    with _deterministic(dev):
        model = NeuralCER(mu, sd).to(dev)
        Xtr, Ltr = _pad([feats[i] for i in tr], dev)
        Xva, Lva = _pad([feats[i] for i in va], dev)
        ytr = torch.tensor(y_all[tr], dtype=torch.float32, device=dev)
        yva = torch.tensor(y_all[va], dtype=torch.float32, device=dev)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        best, best_state, best_epoch, bad, epoch = float("inf"), None, 0, 0, 0
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train()
            order = rng.permutation(tr.size)
            for b in range(0, tr.size, BATCH):
                idx = torch.from_numpy(order[b:b + BATCH])
                L = Ltr[idx]
                z = model(Xtr[idx.to(dev), :int(L.max())], L)
                loss = nn.functional.binary_cross_entropy_with_logits(z, ytr[idx.to(dev)])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            v = _mean_bce(model, Xva, Lva, yva)
            if v < best:
                best, best_state, best_epoch, bad = v, copy.deepcopy(model.state_dict()), epoch, 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        model.load_state_dict(best_state)
    model.eval()
    model.info = {"device": str(dev), "seed": int(seed), "n_train": int(tr.size), "n_val": int(va.size),
                  "train_speakers": sorted(set(speakers[tr].tolist())), "val_speakers": sorted(val_spk.tolist()),
                  "best_epoch": best_epoch, "epochs_run": epoch, "best_val_bce": best,
                  "fit_seconds": time.perf_counter() - t0}
    return model


def neural_scores(model: NeuralCER, feats: List[np.ndarray]) -> np.ndarray:
    """Minus the predicted clipped CER (higher = more confident); NaN for utterances without tokens."""
    out = np.full(len(feats), np.nan)
    ok = np.flatnonzero(np.array([f.shape[0] for f in feats], dtype=int) > 0)
    dev = model.mu.device
    model.eval()
    with torch.no_grad(), _deterministic(dev):
        for b in range(0, ok.size, _EVAL_CHUNK):
            idx = ok[b:b + _EVAL_CHUNK]
            X, L = _pad([feats[i] for i in idx], dev)
            out[idx] = -torch.sigmoid(model(X, L)).double().cpu().numpy()
    return out
