"""Descriptive ranking quality of every confidence measure (protocol/PROTOCOL.md, Amendment 9).

For each recognizer, on the AISHELL-1 test split after the pre-filter:
  AUROC   error detection, positive class CER > 0, ranked by -score
  AURC    area under the risk-coverage curve (accepted-set macro-CER averaged
          over coverages 1/n .. 1), in CER percent; lower is better
  E-AURC  AURC minus the AURC of the oracle ranking (sorted by CER)
Learned estimators are fitted on the full development split, the clean
development and test splits never share speakers. Not part of any certificate.
Writes results/selective_metrics.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W))
from asrr1.data import available, load_decoded, subset  # noqa: E402
from asrr1.protocol import fit_learned_scores, learned_scores  # noqa: E402
from asrr1.scores import TRAINING_FREE  # noqa: E402

BBS = ["paraformer", "sensevoice", "whisper", "belle"]


def auroc(err: np.ndarray, s: np.ndarray) -> float:
    """P(score of a correct utterance > score of an erroneous one), ties count 1/2."""
    from scipy.stats import rankdata
    r = rankdata(s)
    n1, n0 = int((~err).sum()), int(err.sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[~err].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def aurc(loss: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(-s, kind="stable")
    cum = np.cumsum(loss[order]) / np.arange(1, loss.size + 1)
    return float(cum.mean())


def main():
    out = {}
    for bb in BBS:
        dev_p, test_p = W / f"decoded/{bb}_aishell_dev.jsonl", W / f"decoded/{bb}_aishell_test.jsonl"
        if not (available(dev_p) and available(test_p)):
            continue
        dev = load_decoded(str(dev_p))
        test = load_decoded(str(test_p))
        dev, test = subset(dev, ~dev["refuse"]), subset(test, ~test["refuse"])
        scores = {k: test[k] for k in TRAINING_FREE}
        scores.update(learned_scores(fit_learned_scores(dev), test))
        # Amendment 12: neural estimator (fitted on the full development split, seed 0) and agreement score
        from asrr1.neural import aligned_features, fit_neural, neural_scores
        net = fit_neural(aligned_features(str(dev_p), dev), dev["cer"], dev["speaker"], seed=0)
        scores["nn"] = neural_scores(net, aligned_features(str(test_p), test))
        other = {"paraformer": "sensevoice", "sensevoice": "paraformer"}.get(bb)
        if other:
            sys.path.insert(0, str(W / "experiments"))
            from exp_aishell import agreement_scores
            scores["agree"] = agreement_scores(str(test_p), str(W / f"decoded/{other}_aishell_test.jsonl"),
                                               test["utt_id"])
        loss = test["cer"]
        oracle = aurc(loss, -loss)
        res = {}
        for name, s in scores.items():
            s = np.where(np.isfinite(s), s, -np.inf)  # utterances without a score are deferred first
            a = aurc(loss, s)
            res[name] = {"auroc": auroc(loss > 0, s), "aurc": 100 * a, "eaurc": 100 * (a - oracle)}
        out[bb] = {"n": int(loss.size), "oracle_aurc": 100 * oracle, "scores": res}
        print(bb, {k: round(v["auroc"], 3) for k, v in res.items()})
    json.dump(out, open(W / "results/selective_metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
