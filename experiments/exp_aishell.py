"""AISHELL-1 experiments (protocol/PROTOCOL.md).

design 'indomain'   : 20 reseeds; dev speakers split 20/20 (tune/cal); eval on
                      the official test split.
design 'repartition': 50 reseeds; the 60 dev+test speakers split 20/20/20 into
                      tune/cal/eval (speaker-exchangeability probe).

usage: exp_aishell.py --backbone NAME --dev DEV.jsonl --test TEST.jsonl
       [--design indomain|repartition] [--extra-eval name=PATH ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asrr1.data import load_decoded, macro_cer, micro_cer, subset  # noqa: E402
from asrr1.protocol import (ALPHAS, calibrate_and_evaluate, fit_learned_scores,  # noqa: E402
                            ks_distance, learned_scores)
from asrr1.scores import TRAINING_FREE  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"


def agreement_scores(own_path, other_path, utt_ids):
    """One minus the CER of this recognizer's hypothesis against the other recognizer's (Amendment 12)."""
    from asrr1.textnorm import cer as _cer
    other = {}
    for line in open(other_path):
        r = json.loads(line)
        other[r["utt_id"]] = r.get("hyp_text") or ""
    own = {}
    for line in open(own_path):
        r = json.loads(line)
        own[r["utt_id"]] = r.get("hyp_text") or ""
    out = np.full(len(utt_ids), np.nan)
    for i, u in enumerate(utt_ids):
        if u in own and u in other and other[u]:
            out[i] = 1.0 - min(1.0, _cer(own[u], other[u])[0])
    return out


def split_speakers(spks, sizes, seed):
    u = np.array(sorted(set(spks.tolist())))
    perm = np.random.default_rng(seed).permutation(u.size)
    out, i = [], 0
    for s in sizes:
        out.append(set(u[perm[i:i + s]].tolist()))
        i += s
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--design", default="indomain", choices=["indomain", "repartition", "uttsplit"])
    ap.add_argument("--extra-eval", nargs="*", default=[])
    ap.add_argument("--scores", default="all")
    ap.add_argument("--procs", default="union,hb,eb,wsr,hb_fst,eb_fst,wsr_fst,union_tfst,hb_tfst,eb_tfst,wsr_tfst")
    ap.add_argument("--tag", default="", help="suffix of the result file name")
    ap.add_argument("--reseeds", type=int, default=0)
    ap.add_argument("--tune-cal", default="20,20", help="tune and calibration speakers drawn from dev; "
                    "'half' splits all dev speakers 50/50 (Amendment 12, Common Voice)")
    ap.add_argument("--out-prefix", default="aishell", help="result file prefix")
    ap.add_argument("--a12", action="store_true", help="Amendment 12: add the CLT threshold and oracle rows")
    ap.add_argument("--agree-dev", default="", help="Amendment 12: other recognizer's dev decodes (score agree)")
    ap.add_argument("--agree-test", default="", help="Amendment 12: other recognizer's test decodes")
    a = ap.parse_args(argv)

    raw = {"dev": load_decoded(a.dev), "test": load_decoded(a.test)}
    raw.update({kv.split("=", 1)[0]: load_decoded(kv.split("=", 1)[1]) for kv in a.extra_eval})
    if a.agree_dev and a.agree_test:  # Amendment 12: agreement of two recognizers as a score
        for split, own, other in (("dev", a.dev, a.agree_dev), ("test", a.test, a.agree_test)):
            raw[split]["agree"] = agreement_scores(own, other, raw[split]["utt_id"])
    if "nn" in a.scores.split(","):  # Amendment 12: per-token features for the neural estimator
        from asrr1.neural import aligned_features
        paths = {"dev": a.dev, "test": a.test, **{kv.split("=", 1)[0]: kv.split("=", 1)[1] for kv in a.extra_eval}}
        for k, v in raw.items():
            f = aligned_features(paths[k], v)
            arr = np.empty(len(f), dtype=object)
            arr[:] = f
            v["tokfeat"] = arr
    refused = {k: int(v["refuse"].sum()) for k, v in raw.items()}
    # pre-filter applied identically to every split (refused utterances never enter the gate)
    kept = {k: subset(v, ~v["refuse"]) for k, v in raw.items()}
    dev, test = kept.pop("dev"), kept.pop("test")
    extra = kept
    procs = a.procs.split(",")
    score_names = list(TRAINING_FREE) + ["cem", "reg"] if a.scores == "all" else a.scores.split(",")
    summary = {"backbone": a.backbone, "design": a.design, "refused": refused,
               "full_set": {name: {"macro_cer": macro_cer(d), "micro_cer": micro_cer(d),
                                   "n": int(d["cer"].size), "n_speakers": int(len(set(d["speaker"].tolist()))),
                                   "fffd": int(d["fffd"].sum()), "no_tokens": int((d["n_tok"] == 0).sum()),
                                   "hit_max_tokens": int(d["hit_max"].sum())}
                            for name, d in [("dev", dev), ("test", test), *extra.items()]}}
    rows = []
    R = a.reseeds or (20 if a.design == "indomain" else 50)  # repartition and uttsplit: 50
    for r in range(R):
        if a.design == "indomain":
            nspk = len(set(dev["speaker"].tolist()))
            sizes = [nspk // 2, nspk - nspk // 2] if a.tune_cal == "half" else [int(x) for x in a.tune_cal.split(",")]
            tune_s, cal_s = split_speakers(dev["speaker"], sizes, seed=r)
            tune = subset(dev, np.isin(dev["speaker"], list(tune_s)))
            cal = subset(dev, np.isin(dev["speaker"], list(cal_s)))
            evals = {"test": test, **extra}
        elif a.design == "uttsplit":  # Amendment 10: utterances of all 60 speakers split at random by utterance
            pool = {k: np.concatenate([dev[k], test[k]]) for k in dev}
            part = np.random.default_rng(3000 + r).permutation(pool["cer"].size) % 3
            tune, cal = subset(pool, part == 0), subset(pool, part == 1)
            evals = {"heldout_utt": subset(pool, part == 2)}
        else:
            pool = {k: np.concatenate([dev[k], test[k]]) for k in dev}
            tune_s, cal_s, ev_s = split_speakers(pool["speaker"], [20, 20, 20], seed=1000 + r)
            tune = subset(pool, np.isin(pool["speaker"], list(tune_s)))
            cal = subset(pool, np.isin(pool["speaker"], list(cal_s)))
            evals = {"heldout_spk": subset(pool, np.isin(pool["speaker"], list(ev_s)))}
        models = fit_learned_scores(tune) if any(s in ("cem", "reg") for s in score_names) else None
        for sname in score_names:
            if sname == "nn":  # Amendment 12: trained on this reseed's tune speakers only
                from asrr1.neural import fit_neural, neural_scores
                net = fit_neural(list(tune["tokfeat"]), tune["cer"], tune["speaker"], seed=r)
                tsc = neural_scores(net, list(tune["tokfeat"]))
                csc = neural_scores(net, list(cal["tokfeat"]))
                esc = {k: neural_scores(net, list(v["tokfeat"])) for k, v in evals.items()}
            elif sname in ("cem", "reg"):
                tsc = learned_scores(models, tune)[sname]
                csc = learned_scores(models, cal)[sname]
                esc = {k: learned_scores(models, v)[sname] for k, v in evals.items()}
            else:
                tsc, csc = tune[sname], cal[sname]
                esc = {k: v[sname] for k, v in evals.items()}
            if not np.isfinite(csc).any():
                continue
            use_procs = procs if sname == "s1" else (["union", "union_tfst", "wsr_tfst"] if a.a12
                                                      else ["union", "wsr", "wsr_tfst"])
            levels = ("utt", "spk") if sname == "s1" else ("utt",)
            out = calibrate_and_evaluate(cal, tsc, csc, evals, esc, ALPHAS, use_procs,
                                         levels=levels, with_plugin=True, with_a12=a.a12,
                                         tune={"cer": tune["cer"], "speaker": tune["speaker"]})
            ks = {k: ks_distance(csc, esc[k]) for k in evals}
            for row in out:
                row.update({"reseed": r, "score": sname, "ks": ks[row["eval"]],
                            "eval_full_macro": macro_cer(evals[row["eval"]]),
                            "cal_full_macro": macro_cer(cal)})
            rows.extend(out)
        print(f"reseed {r} done", file=sys.stderr, flush=True)
    out = RES / f"{a.out_prefix}_{a.design}_{a.backbone}{a.tag}.json"
    RES.mkdir(exist_ok=True)
    json.dump({"summary": summary, "rows": rows}, open(out, "w"), default=float)
    print("wrote", out, "rows", len(rows))


if __name__ == "__main__":
    main()
