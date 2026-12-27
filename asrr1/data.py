"""Load decoded JSONL into arrays: CER (normalizer v2), scores, speakers.

A decoded record (decode/*_r1.py) carries hyp_text, ref_text, speaker_id,
duration_s and per-token arrays logp/ent/ts/p2 plus V. load_decoded()
returns a dict of numpy arrays, cached next to the results as .npz keyed by
the source file's size and mtime.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict

import numpy as np

from .scores import SCORES_VERSION, TRAINING_FREE, feature_vector, utterance_scores
from .textnorm import NORMALIZER_VERSION, _is_cjk, cer, normalize

REFUSE_NON_CJK_FRAC = 0.2  # pre-filter of the Methods section


def refuse_flag(hyp: str) -> bool:
    """Pre-filter: refuse a hypothesis whose normalized text is more than 20%
    non-CJK characters (Latin letters or digits). Empty hypotheses are not refused;
    they carry no score and are deferred."""
    h = normalize(hyp or "")
    if not h:
        return False
    return sum(not _is_cjk(c) for c in h) / len(h) > REFUSE_NON_CJK_FRAC

CACHE = Path(__file__).resolve().parents[1] / "results" / "cache"


TABLE = Path(os.environ.get("ASR_TABLE", Path(__file__).resolve().parents[1] / "data" / "per_utterance_scores.csv.gz"))
_TABLE_CACHE: Dict[str, Dict[str, np.ndarray]] = {}


def _tables():
    """The released per-utterance table, split into data/per_utterance_scores*.csv.gz so that every file stays
    below the hosting limit (ASR_TABLE may name a single file instead)."""
    if "ASR_TABLE" in os.environ:
        return [TABLE] if TABLE.exists() else []
    return sorted(TABLE.parent.glob("per_utterance_scores*.csv.gz"))


def _read_table():
    import csv
    import gzip
    if _TABLE_CACHE:
        return
    for t in _tables():
        with gzip.open(t, "rt", newline="") as f:
            for row in csv.DictReader(f):
                _TABLE_CACHE.setdefault(f"{row['recognizer']}_{row['set']}", []).append(row)
    for key in [k for k in _TABLE_CACHE if k.endswith("_commonvoice_dev")]:   # the pooled Common Voice speakers
        bb = key[: -len("_commonvoice_dev")]
        if f"{bb}_commonvoice_test" in _TABLE_CACHE and f"{bb}_commonvoice_all" not in _TABLE_CACHE:
            _TABLE_CACHE[f"{bb}_commonvoice_all"] = _TABLE_CACHE[key] + _TABLE_CACHE[f"{bb}_commonvoice_test"]


def available(path) -> bool:
    """The decode file exists, or the released per-utterance table holds the same decode."""
    p = Path(path)
    if p.exists():
        return True
    _read_table()
    return p.stem in _TABLE_CACHE


def load_from_table(path: str) -> Dict[str, np.ndarray]:
    """Same arrays as load_decoded, read from the released per-utterance table (no transcripts) for a decode file
    named <recognizer>_<set>.jsonl; lets every experiment run without the corpora or the recognizers."""
    _read_table()
    rows = _TABLE_CACHE[Path(path).stem]
    num = lambda k: np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])  # noqa: E731
    out = {"utt_id": np.array([r["utt_id"] for r in rows]), "speaker": np.array([r["speaker"] for r in rows]),
           "duration": num("duration_s"), "cer": num("cer"), "edits": num("edits"), "ref_len": num("ref_len"),
           "n_tok": num("n_tokens").astype(int), "fffd": num("fffd").astype(bool),
           "hit_max": num("hit_max").astype(bool), "refuse": num("refused").astype(bool)}
    for k in TRAINING_FREE:
        out[k] = num(k)
    out["feats"] = np.column_stack([num(f"f{j}") for j in range(13)])
    return out


def load_decoded(path: str, use_cache: bool = True) -> Dict[str, np.ndarray]:
    p = Path(path)
    if not p.exists() and _tables():
        return load_from_table(path)
    st = p.stat()
    tag = f"{p.stem}_{st.st_size}_{int(st.st_mtime)}_{NORMALIZER_VERSION}_{SCORES_VERSION}_prefilter1"
    cp = CACHE / f"{tag}.npz"
    if use_cache and cp.exists():
        z = np.load(cp, allow_pickle=True)
        return {k: z[k] for k in z.files}
    rows = [json.loads(l) for l in open(p)]
    n = len(rows)
    out = {
        "utt_id": np.array([r["utt_id"] for r in rows]),
        "speaker": np.array([r["speaker_id"] for r in rows]),
        "duration": np.array([float(r.get("duration_s") or 0.0) for r in rows]),
        "cer": np.zeros(n), "edits": np.zeros(n), "ref_len": np.zeros(n),
        "n_tok": np.array([len(r.get("logp") or []) for r in rows]),
        "fffd": np.array([("�" in (r.get("hyp_text") or "")) for r in rows]),
        "hit_max": np.array([bool(r.get("hit_max_tokens", False)) for r in rows]),
        "refuse": np.array([refuse_flag(r.get("hyp_text") or "") for r in rows]),
    }
    for k in TRAINING_FREE:
        out[k] = np.full(n, np.nan)
    feats = []
    for i, r in enumerate(rows):
        c, e, L, _, _ = cer(r.get("hyp_text") or "", r.get("ref_text") or "")
        out["cer"][i], out["edits"][i], out["ref_len"][i] = c, e, L
        sc = utterance_scores(r.get("logp"), r.get("ent"), r.get("ts"), r.get("p2"), r.get("V"))
        for k, v in sc.items():
            if v is not None:
                out[k][i] = v
        feats.append(feature_vector(r))
    out["feats"] = np.vstack(feats) if feats else np.zeros((0, 13))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cp, **out)
    return out


def subset(d: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, np.ndarray]:
    return {k: v[mask] for k, v in d.items()}


def macro_cer(d) -> float:
    return float(np.mean(d["cer"]))


def micro_cer(d) -> float:
    return float(np.sum(d["edits"]) / max(np.sum(d["ref_len"]), 1))
