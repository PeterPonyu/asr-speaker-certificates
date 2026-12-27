"""Descriptive speaker structure (protocol/PROTOCOL.md, Amendment 10).

ICC     one-way ANOVA intraclass correlation of utterance CER by speaker (unbalanced form)
deff    design effect 1 + (m_bar - 1) ICC of an utterance mean with m_bar utterances per speaker
n_eff   number of utterances divided by the design effect
gap     official split: test full-set macro-CER minus development full-set macro-CER, and its rank among
        the 50 random held-out partitions (evaluation minus calibration full-set macro-CER)
Writes results/speaker_icc.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W))
from asrr1.data import available, load_decoded, subset  # noqa: E402

BBS = ["paraformer", "sensevoice", "whisper", "belle"]


def icc(loss, groups):
    _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    k, N = cnt.size, loss.size
    means = np.bincount(inv, weights=loss) / cnt
    grand = loss.mean()
    ssb = float(np.sum(cnt * (means - grand) ** 2))
    ssw = float(np.sum((loss - means[inv]) ** 2))
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - np.sum(cnt ** 2) / N) / (k - 1)
    r = (msb - msw) / (msb + (n0 - 1) * msw)
    mbar = N / k
    deff = 1 + (mbar - 1) * r
    return {"icc": float(r), "n_spk": int(k), "n_utt": int(N), "m_bar": float(mbar), "deff": float(deff),
            "n_eff": float(N / deff)}


def main():
    out = {}
    for bb in BBS:
        res = {}
        for c in ("aishell_dev", "aishell_test", "stcmds", "stcmds_full", "commonvoice_all"):
            p = W / f"decoded/{bb}_{c}.jsonl"
            if not available(p):
                continue
            d = load_decoded(str(p))
            d = subset(d, ~d["refuse"])
            res[c] = icc(d["cer"], d["speaker"])
        rp = W / f"results/aishell_repartition_{bb}.json"
        ind = W / f"results/aishell_indomain_{bb}.json"
        if rp.exists() and ind.exists():
            rows = json.load(open(rp))["rows"]
            gaps = sorted({(r["reseed"], round(r["eval_full_macro"] - r["cal_full_macro"], 6)) for r in rows})
            g = np.array([x[1] for x in gaps])
            fs = json.load(open(ind))["summary"]["full_set"]
            official = fs["test"]["macro_cer"] - fs["dev"]["macro_cer"]
            res["gap"] = {"official": float(official), "random_median": float(np.median(g)),
                          "random_frac_above_official": float(np.mean(g >= official)), "n_random": int(g.size)}
        if res:
            out[bb] = res
            print(bb, {k: (round(v["icc"], 3) if "icc" in v else v) for k, v in res.items()})
    json.dump(out, open(W / "results/speaker_icc.json", "w"), indent=1)


if __name__ == "__main__":
    main()
