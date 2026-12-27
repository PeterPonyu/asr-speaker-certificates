"""Per-speaker spread under the primary certificate (protocol/PROTOCOL.md, Amendment 11; descriptive).

For each recognizer, at the lowest target that the clean primary certificate meets in every draw, apply each draw's
certified threshold to the AISHELL-1 test split and compute every test speaker's own accepted-set CER. Reports the
share of speakers above the target, the largest per-speaker accepted-set CER and the per-speaker acceptance range,
averaged over the draws. Writes results/per_speaker.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W))
from asrr1.data import load_decoded, subset  # noqa: E402

BBS = ["paraformer", "sensevoice", "whisper", "belle"]
ALPHAS = (0.01, 0.015, 0.02, 0.03, 0.05, 0.10)


def main():
    out = {}
    for bb in BBS:
        res = W / f"results/aishell_indomain_{bb}.json"
        if not res.exists():
            continue
        d = json.load(open(res))
        full = d["summary"]["full_set"]["test"]["macro_cer"]
        rows = lambda a: [r for r in d["rows"] if r["score"] == "s1" and r["level"] == "utt"  # noqa: E731
                          and r["proc"] == "union" and r["eval"] == "test" and r["alpha"] == a]
        alpha = next((a for a in ALPHAS if a < full and rows(a) and all(r["certified"] for r in rows(a))), None)
        if alpha is None:
            continue
        t = load_decoded(str(W / f"decoded/{bb}_aishell_test.jsonl"))
        t = subset(t, ~t["refuse"])
        spk = np.unique(t["speaker"])
        above, worst, acc_lo, acc_hi = [], [], [], []
        per_acc = {sp: [] for sp in spk}
        per_cer = {sp: [] for sp in spk}
        for r in rows(alpha):
            a = t["s1"] >= r["lam"]
            cer_s, acc_s = [], []
            for sp in spk:
                m = t["speaker"] == sp
                acc_s.append(a[m].mean())
                per_acc[sp].append(float(a[m].mean()))
                if a[m].any():
                    cer_s.append(t["cer"][m & a].mean())
                    per_cer[sp].append(float(t["cer"][m & a].mean()))
            cer_s = np.array(cer_s)
            above.append(float(np.mean(cer_s > alpha)))
            worst.append(float(cer_s.max()))
            acc_lo.append(float(min(acc_s)))
            acc_hi.append(float(max(acc_s)))
        out[bb] = {"alpha": alpha, "n_speakers": int(spk.size), "frac_above": float(np.mean(above)),
                   "worst_cer": float(np.mean(worst)), "acc_min": float(np.mean(acc_lo)),
                   "acc_max": float(np.mean(acc_hi)),
                   "speakers": {str(sp): {"acc": float(np.mean(per_acc[sp])),
                                          "cer": float(np.mean(per_cer[sp])) if per_cer[sp] else None,
                                          "full_cer": float(t["cer"][t["speaker"] == sp].mean())} for sp in spk}}
        print(bb, {k: round(v, 4) if isinstance(v, float) else v for k, v in out[bb].items()})
    json.dump(out, open(W / "results/per_speaker.json", "w"), indent=1)


if __name__ == "__main__":
    main()
