"""Descriptive reporting of Amendment 12 (protocol/PROTOCOL.md), from existing results and decodes.

- traffic: accepted share of utterances, reference characters and audio minutes on the AISHELL-1 test speakers,
  pooled over binding cells as in Table V (a draw without a certificate counts as zero);
- clipped: mean number of accepted test utterances whose loss is clipped at 1, per certified draw;
- monitor: shift-monitor decisions per (recognizer, condition) and per (recognizer, condition, target), KS to three
  decimals;
- speaker level on AISHELL-1: certified draws of every procedure at every target.
Writes results/reporting_a12.json.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from asrr1.data import load_decoded, subset  # noqa: E402

RES, DEC = ROOT / "results", ROOT / "decoded"
BBS = ["paraformer", "sensevoice", "whisper", "belle"]
EVS = [f"esc50_snr{s:+d}" for s in (25, 15, 5, 0, -5)] + ["thchs30", "stcmds"]


def main():
    out = {"traffic": {}, "clipped": {}, "monitor": {}, "spk_aishell": {}}
    traffic = defaultdict(lambda: defaultdict(list))
    clipped = defaultdict(list)
    for bb in BBS:
        t = load_decoded(str(DEC / f"{bb}_aishell_test.jsonl"))
        t = subset(t, ~t["refuse"])
        s, L, dur, cer = t["s1"], t["ref_len"], t["duration"], t["cer"]
        for f in (f"aishell_indomain_{bb}.json", f"aishell_indomain_{bb}_a12.json"):
            d = json.load(open(RES / f))
            cells = defaultdict(list)
            for r in d["rows"]:
                if r["score"] == "s1" and r["level"] == "utt" and r["eval"] == "test" and \
                        r["proc"] in ("union", "union_tfst", "wsr_tfst", "union_peak", "wsr_peak", "sgr") and \
                        r["eval_full_macro"] > r["alpha"]:
                    cells[(r["proc"], r["alpha"])].append(r)
            for (proc, alpha), rows in cells.items():
                if f.endswith("_a12.json") and proc in ("union", "union_tfst", "wsr_tfst"):
                    continue   # identical to the original file (checked); counted once
                u, c, m = [], [], []
                for r in rows:
                    if not r["certified"]:
                        u.append(0.0); c.append(0.0); m.append(0.0)
                        continue
                    a = s >= r["lam"]
                    u.append(float(a.mean())); c.append(float(L[a].sum() / L.sum())); m.append(float(dur[a].sum() / dur.sum()))
                    if proc == "union":
                        clipped[bb].append(int((cer[a] >= 1.0).sum()))
                traffic[proc]["utt"].append(np.mean(u)); traffic[proc]["chars"].append(np.mean(c))
                traffic[proc]["minutes"].append(np.mean(m))
    out["traffic"] = {p: {k: 100 * float(np.mean(v)) for k, v in dd.items()} for p, dd in traffic.items()}
    out["clipped"] = {bb: {"mean_per_certified_draw": float(np.mean(v)) if v else 0.0, "draws": len(v)}
                      for bb, v in clipped.items()}
    # shift monitor
    per_cond, per_cell = [], []
    for bb in BBS:
        d = json.load(open(RES / f"aishell_indomain_{bb}.json"))
        g = defaultdict(list)
        for r in d["rows"]:
            if r["score"] == "s1" and r["level"] == "utt" and r["proc"] == "union" and r["eval"] in EVS:
                g[(r["eval"], r["alpha"])].append(r)
        for ev in EVS:
            ks = float(np.mean([r["ks"] for r in g[(ev, 0.02)]]))
            bad_any = False
            for a in (0.02, 0.03, 0.05):
                rr = g[(ev, a)]
                ncert = sum(r["certified"] for r in rr)
                if ncert == 0:
                    continue
                bad = sum(r["violation"] for r in rr) >= 2
                bad_any |= bad
                per_cell.append({"bb": bb, "ev": ev, "alpha": a, "ks": round(ks, 3), "bad": bad, "warn": ks > 0.15})
            per_cond.append({"bb": bb, "ev": ev, "ks": round(ks, 3), "bad": bad_any, "warn": ks > 0.15})
    def tally(xs):
        return {"bad": sum(x["bad"] for x in xs), "bad_warned": sum(x["bad"] and x["warn"] for x in xs),
                "ok": sum(not x["bad"] for x in xs), "ok_warned": sum((not x["bad"]) and x["warn"] for x in xs)}
    out["monitor"] = {"per_condition": tally(per_cond), "per_cell": tally(per_cell), "conditions": per_cond}
    # AISHELL-1 speaker level
    for bb in BBS:
        d = json.load(open(RES / f"aishell_indomain_{bb}.json"))
        g = defaultdict(list)
        for r in d["rows"]:
            if r["score"] == "s1" and r["level"] == "spk" and r["eval"] == "test":
                g[(r["proc"], r["alpha"])].append(r)
        out["spk_aishell"][bb] = {f"{p}|{a}": sum(r["certified"] for r in rr) for (p, a), rr in g.items()}
    json.dump(out, open(RES / "reporting_a12.json", "w"), indent=1)
    print("traffic (%):", json.dumps(out["traffic"], indent=0))
    print("clipped:", out["clipped"])
    print("monitor per condition:", out["monitor"]["per_condition"], " per cell:", out["monitor"]["per_cell"])
    for c in per_cond:
        if c["bad"] != c["warn"]:
            print("  monitor disagreement:", c)
    print("speaker-level certificates on AISHELL-1 (any procedure, any target):",
          {bb: sum(v.values()) for bb, v in out["spk_aishell"].items()})


if __name__ == "__main__":
    main()
