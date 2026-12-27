"""Supplementary tables, generated from results/*.json (nothing typed by hand).

The supplement is set in the journal's double-column format and kept within the six pages the journal
accepts without the Editor-in-Chief's approval, so each table holds the cells a specialist needs and the
archived per-draw results hold the rest. Writes article/generated/supp_*.tex (tabular bodies only; captions
and notes are in supplement/supp.tex):

  supp_scores.tex     AISHELL-1 test, every confidence measure, primary certificate, binding targets
  supp_heldout.tex    held-out speakers and random held-out utterances, every procedure, binding targets
  supp_budget.tex     ST-CMDS speaker budget (full archive), m = 5, 10, 20, 50, both tune-ordered tests,
                      J = 10 ... 400
  supp_cv.tex         Common Voice zh-CN, every procedure, three designs, pooled over recognizers
  supp_noise.tex      clean-calibrated transfer to noise and to other corpora, with the KS distance
  supp_recal.tex      certificates calibrated inside the noisy condition
  supp_selective.tex  AUROC / AURC of every confidence measure
  supp_defect.tex     the decoding defect of the previous version (rows of article/generated/tab_defect.tex)

Cells "a/v": traffic accepted (%, rounded, a draw without a certificate counting as zero) and the number of
draws whose accepted-set macro-CER exceeds the target. Budget cells "c/v": draws with a certificate and draws
that violate, out of 50.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES, GEN = ROOT / "results", ROOT / "article" / "generated"
BB = [("paraformer", "Paraformer"), ("sensevoice", "SenseVoice"), ("whisper", "Whisper"),
      ("belle", "Belle-whisper")]
ALPHAS = (0.01, 0.015, 0.02, 0.03, 0.05)
SCORE = {"s1": "log-post.", "s2": "min prob.", "mp": "mean prob.", "ent_lin": "Gibbs", "ent_exp": "Gibbs exp.",
         "ts_lin": "Tsallis", "ts_min": "Tsallis min", "margin": "margin", "cem": "LR", "reg": "GBM",
         "nn": "NN"}
PROCS = [("union", "Bonf.\\ HB$\\cup$EB"), ("hb", "Bonf.\\ HB"), ("eb", "Bonf.\\ EB"), ("wsr", "Bonf.\\ Bet."),
         ("wsr_fst", "strict Bet."), ("union_tfst", "tune HB$\\cup$EB"), ("hb_tfst", "tune HB"),
         ("wsr_tfst", "tune Bet."), ("plugin", "tuned"), ("boot", "boot.")]


def load(n):
    p = RES / n
    return json.load(open(p)) if p.exists() else None


def av(rows):
    """'a/v': traffic accepted (%, uncertified draws count as zero) and violating draws."""
    if not rows:
        return "--"
    a = np.mean([r["accept_frac"] if r["certified"] else 0.0 for r in rows])
    return f"{100 * a:.0f}/{sum(bool(r['violation']) for r in rows)}"


def cv(rows):
    """'c/v': certified draws and violating draws."""
    if not rows:
        return "--"
    return f"{sum(bool(r['certified']) for r in rows)}/{sum(bool(r['violation']) for r in rows)}"


def binding():
    """Recognizer -> (full-set macro-CER on the AISHELL-1 test split, binding targets)."""
    out = {}
    for bb, _ in BB:
        d = load(f"aishell_indomain_{bb}.json")
        if d:
            full = d["summary"]["full_set"]["test"]["macro_cer"]
            out[bb] = (full, [a for a in ALPHAS if a < full])
    return out


def pa(a):
    return f"{100 * a:g}\\%"


def header(bind, label):
    """Two header rows: recognizer (full-set macro-CER) over its binding targets."""
    top, rules, sub, c = [], [], [], 2
    for bb, lab in BB:
        if bb not in bind:
            continue
        full, al = bind[bb]
        top.append(f"\\multicolumn{{{len(al)}}}{{c}}{{{lab} ({100 * full:.2f})}}")
        rules.append(f"\\cmidrule(lr){{{c}-{c + len(al) - 1}}}")
        sub += [pa(a) for a in al]
        c += len(al)
    return [" & " + " & ".join(top) + " \\\\", "".join(rules), f"{label} & " + " & ".join(sub) + " \\\\",
            "\\midrule"], c - 2


def write(name, lines):
    (GEN / name).write_text("\n".join(lines) + "\n")


def scores(bind):
    head, ncol = header(bind, "Score")
    g = defaultdict(list)
    for bb in bind:
        extra = []
        for twin in ("_nn", "_agree"):   # Amendment 12: neural estimator and agreement score, own result files
            t = load(f"aishell_indomain_{bb}{twin}.json")
            extra += t["rows"] if t else []
        for r in load(f"aishell_indomain_{bb}.json")["rows"] + extra:
            if r["eval"] == "test" and r["level"] == "utt" and r["proc"] == "union":
                g[(bb, r["score"], r["alpha"])].append(r)
    lines = ["\\begin{tabular}{@{}l" + "r" * ncol + "@{}}", "\\toprule"] + head
    for sc, lab in list(SCORE.items()) + [("agree", "agreement")]:
        lines.append(f"{lab} & " + " & ".join(av(g.get((bb, sc, a), [])) for bb in bind for a in bind[bb][1]) +
                     " \\\\")
    write("supp_scores.tex", lines + ["\\bottomrule", "\\end{tabular}"])


def heldout(bind):
    head, ncol = header(bind, "Procedure")
    lines = ["\\begin{tabular}{@{}l" + "r" * ncol + "@{}}", "\\toprule"] + head
    for k, (design, title) in enumerate((("repartition", "held-out speakers"),
                                         ("uttsplit", "random held-out utterances"))):
        g = defaultdict(list)
        for bb in bind:
            d = load(f"aishell_{design}_{bb}.json")
            for r in (d["rows"] if d else []):
                if r["score"] == "s1" and r["level"] == "utt":
                    g[(bb, r["proc"], r["alpha"])].append(r)
        if k:
            lines.append("\\addlinespace[3pt]")
        lines.append(f"\\multicolumn{{{ncol + 1}}}{{@{{}}l}}{{\\emph{{{title}}}}} \\\\")
        for pr, lab in PROCS:
            lines.append(f"\\quad {lab} & " + " & ".join(av(g.get((bb, pr, a), [])) for bb in bind
                                                          for a in bind[bb][1]) + " \\\\")
    write("supp_heldout.tex", lines + ["\\bottomrule", "\\end{tabular}"])


def budget():
    """Speaker budget on ST-CMDS: the full archive (Amendment 12 A1, speaker key of Amendment 13) with m = 5, 10,
    20 and 50 utterances per speaker when its results exist, else the prefix."""
    full = any(load(f"stcmds_full_budget_{bb}_s1_m10.json") for bb, _ in BB)
    cols = [("spk", 0.05), ("spk", 0.1), ("utt", 0.05)]
    Js = (10, 20, 50, 100, 200, 400) if full else (10, 20, 50, 100, 200)
    blocks = [(f"stcmds_full_budget_{{bb}}_s1_m{m}.json", m) for m in (5, 10, 20, 50)] if full else \
        [("stcmds_budget_{bb}_s1_m5.json", 5), ("stcmds_budget_{bb}_s1.json", 10)]
    lines = ["\\begin{tabular}{@{}ll" + "r" * (len(cols) * len(Js)) + "@{}}", "\\toprule",
             " & & " + " & ".join(f"\\multicolumn{{{len(Js)}}}{{c}}{{{'speaker' if lv == 'spk' else 'utterance'}"
                                  f" level, {pa(a)}}}" for lv, a in cols) + " \\\\",
             "".join(f"\\cmidrule(lr){{{3 + i * len(Js)}-{2 + (i + 1) * len(Js)}}}" for i in range(len(cols))),
             "Recognizer & test & " + " & ".join(str(J) for _ in cols for J in Js) + " \\\\", "\\midrule"]
    for k, (pattern, m) in enumerate(blocks):
        if k:
            lines.append("\\addlinespace[3pt]")
        lines.append(f"\\multicolumn{{{2 + len(cols) * len(Js)}}}{{@{{}}l}}{{\\emph{{{m} utterances per speaker}}}} \\\\")
        for bb, lab in BB:
            d = load(pattern.format(bb=bb))
            if not d:
                continue
            g = defaultdict(list)
            for r in d["rows"]:
                g[(r["level"], r["alpha"], r["proc"], r["J"])].append(r)
            for i, (pr, plab) in enumerate((("union_tfst", "HB$\\cup$EB"), ("wsr_tfst", "Bet."))):
                lines.append(f"\\quad {lab if i == 0 else ''} & {plab} & " +
                             " & ".join(cv(g.get((lv, a, pr, J), [])) for lv, a in cols for J in Js) + " \\\\")
    write("supp_budget.tex", lines + ["\\bottomrule", "\\end{tabular}"])


CV_PROCS = [("union", "Bonf.\\ HB$\\cup$EB"), ("hb", "Bonf.\\ HB"), ("eb", "Bonf.\\ EB"), ("wsr", "Bonf.\\ Bet."),
            ("sgr", "SGR, HB"), ("hb_fst", "strict HB"), ("wsr_fst", "strict Bet."),
            ("union_tfst", "tune HB$\\cup$EB"), ("hb_tfst", "tune HB"), ("wsr_tfst", "tune Bet."),
            ("union_fb", "fallback HB$\\cup$EB"), ("wsr_fb", "fallback Bet."), ("union_peak", "peak HB$\\cup$EB"),
            ("wsr_peak", "peak Bet."), ("plugin", "tuned"), ("boot", "boot."), ("clt", "CLT"), ("oracle", "oracle")]


def commonvoice():
    """Amendment 12 A2: every procedure on Common Voice 17.0 zh-CN, pooled over the four recognizers at binding
    targets (1 to 10%; every target binds), in % of draws: (i) official split, tune and calibration speakers
    from dev, evaluation on the test speakers; (ii) speaker budget, every remaining speaker calibrating, 1,000
    random evaluation speakers; (iii) random thirds of all utterances."""
    cells = defaultdict(lambda: [0, 0, 0, []])   # (design, level, proc) -> certified, violating, draws, traffic

    def add(key, rows):
        c = cells[key]
        c[0] += sum(bool(r["certified"]) for r in rows); c[1] += sum(bool(r["violation"]) for r in rows)
        c[2] += len(rows); c[3].append(np.mean([r["accept_frac"] if r["certified"] else 0.0 for r in rows]))
    for bb, _ in BB:
        for design, f in (("test", f"commonvoice_indomain_{bb}.json"), ("utt", f"commonvoice_uttsplit_{bb}.json")):
            d = load(f)
            if not d:
                continue
            g = defaultdict(list)
            for r in d["rows"]:
                if r["score"] == "s1":
                    g[(r["level"], r["proc"], r["alpha"])].append(r)
            for (lv, pr, a), rows in g.items():
                if np.mean([r["eval_full_macro"] > a for r in rows]) > 0.5:
                    add((design, lv, pr), rows)
        d = load(f"commonvoice_budget_{bb}_s1.json")
        if d:
            jmax = max(r["J"] for r in d["rows"])
            for design, J in (("r400", 400), ("rall", jmax)):
                g = defaultdict(list)
                for r in d["rows"]:
                    if r["J"] == J:
                        g[(r["level"], r["proc"], r["alpha"])].append(r)
                for (lv, pr, a), rows in g.items():
                    if d["summary"]["full_macro_cer"] > a:
                        add((design, lv, pr), rows)
    if not cells:
        return

    def f(key, what):
        c = cells.get(key)
        if not c or not c[2]:
            return "--"
        return {"cert": f"{100 * c[0] / c[2]:.0f}", "viol": f"{100 * c[1] / c[2]:.1f}",
                "acc": f"{100 * np.mean(c[3]):.1f}"}[what]
    cols = [(("test", "utt"), "cert"), (("test", "utt"), "viol"), (("test", "utt"), "acc"), (("test", "spk"), "cert"),
            (("r400", "utt"), "cert"), (("r400", "utt"), "viol"), (("r400", "utt"), "acc"), (("r400", "spk"), "cert"),
            (("r400", "spk"), "viol"), (("rall", "utt"), "viol"), (("rall", "spk"), "viol"), (("utt", "utt"), "viol")]
    lines = ["\\begin{tabular}{@{}l" + "r" * len(cols) + "@{}}", "\\toprule",
             " & \\multicolumn{4}{c}{official split} & \\multicolumn{5}{c}{random speakers, 400 calibrating} & "
             "\\multicolumn{2}{c}{all calibrating} & \\multicolumn{1}{c}{utt.} \\\\",
             "\\cmidrule(lr){2-5}\\cmidrule(lr){6-10}\\cmidrule(lr){11-12}\\cmidrule(lr){13-13}",
             " & \\multicolumn{3}{c}{utterance} & spk. & \\multicolumn{3}{c}{utterance} & \\multicolumn{2}{c}{speaker} & utt. & "
             "spk. & \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}",
             "Procedure & cert. & viol. & traffic & cert. & cert. & viol. & traffic & cert. & viol. & viol. & viol. & viol. \\\\",
             "\\midrule"]
    for pr, lab in CV_PROCS:
        vals = [f((d_, lv, pr), w) for (d_, lv), w in cols]
        if pr == "oracle":
            vals = ["--", "--", vals[2]] + ["--"] * (len(vals) - 3)
        lines.append(f"{lab} & " + " & ".join(vals) + " \\\\")
    write("supp_cv.tex", lines + ["\\bottomrule", "\\end{tabular}"])


def noise():
    evs = ["test"] + [f"esc50_snr{s:+d}" for s in (25, 15, 5, 0, -5)] + ["thchs30", "stcmds"]
    evlab = ["clean", "25 dB", "15 dB", "5 dB", "0 dB", "$-5$ dB", "THCHS-30", "ST-CMDS"]
    lines = ["\\begin{tabular}{@{}ll" + "r" * len(evs) + "@{}}", "\\toprule",
             "Recognizer & $\\alpha$ & " + " & ".join(evlab) + " \\\\", "\\midrule"]
    for k, (bb, lab) in enumerate(BB):
        d = load(f"aishell_indomain_{bb}.json")
        if not d:
            continue
        if k:
            lines.append("\\addlinespace[2pt]")
        ks = defaultdict(list)
        for i, a in enumerate((0.015, 0.02, 0.03, 0.05)):
            rows = defaultdict(list)
            for r in d["rows"]:
                if r["score"] == "s1" and r["level"] == "utt" and r["proc"] == "union" and r["alpha"] == a:
                    rows[r["eval"]].append(r)
                    if i == 0:
                        ks[r["eval"]].append(r["ks"])
            lines.append(f"{lab if i == 0 else ''} & {pa(a)} & " + " & ".join(av(rows[e]) for e in evs) + " \\\\")
        lines.append(" & KS & " + " & ".join(f"{np.mean(ks[e]):.3f}" if ks[e] else "--" for e in evs) + " \\\\")
    write("supp_noise.tex", lines + ["\\bottomrule", "\\end{tabular}"])


def recal():
    """Certificates tuned and calibrated on noisy development speech (Amendment 8: ESC-50 fold 1, the clip pool of
    the evaluation noise; Amendment 12 A3: fold 2, disjoint from the evaluation clips), evaluated on the noisy test
    speakers at the same SNR."""
    al = (0.02, 0.03, 0.05)
    procs = (("union", "Bonf.\\ HB$\\cup$EB"), ("wsr_tfst", "tune Bet."), ("wsr_peak", "peak Bet."))
    lines = ["\\begin{tabular}{@{}lll" + "r" * (len(procs) * len(al)) + "@{}}", "\\toprule",
             " & & & " + " & ".join(f"\\multicolumn{{{len(al)}}}{{c}}{{{lab}}}" for _, lab in procs) + " \\\\",
             "".join(f"\\cmidrule(lr){{{4 + i * len(al)}-{3 + (i + 1) * len(al)}}}" for i in range(len(procs))),
             "Recognizer & SNR & clips & " + " & ".join(pa(a) for _ in procs for a in al) + " \\\\", "\\midrule"]
    for k, (bb, lab) in enumerate(BB):
        if k:
            lines.append("\\addlinespace[2pt]")
        first = True
        for snr in ("+5", "+0"):
            for tag, clips in (("noisecal", "shared"), ("noisecal2", "disjoint")):
                rows = []
                for f in (f"aishell_indomain_{bb}_{tag}{snr}.json", f"aishell_indomain_{bb}_{tag}{snr}_a12.json"):
                    d = load(f)
                    have = {r["proc"] for r in rows}
                    rows += [r for r in (d["rows"] if d else []) if r["proc"] not in have]
                if not rows:
                    continue
                g = defaultdict(list)
                for r in rows:
                    if r["score"] == "s1" and r["level"] == "utt" and r["eval"] == "test":
                        g[(r["proc"], r["alpha"])].append(r)
                lines.append(f"{lab if first else ''} & {snr.replace('+', '') + ' dB' if clips == 'shared' else ''} & "
                             f"{clips} & " + " & ".join(av(g.get((pr, a), [])) for pr, _ in procs for a in al) + " \\\\")
                first = False
    write("supp_recal.tex", lines + ["\\bottomrule", "\\end{tabular}"])


def selective():
    d = load("selective_metrics.json")
    if not d:
        return
    bbs = [(b, l) for b, l in BB if b in d]
    lines = ["\\begin{tabular}{@{}l" + "rr" * len(bbs) + "@{}}", "\\toprule",
             "Score & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{l}}}" for _, l in bbs) + " \\\\",
             "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(bbs))),
             " & " + " & ".join("AUROC & AURC" for _ in bbs) + " \\\\", "\\midrule"]
    for sc, lab in list(SCORE.items()) + [("agree", "agreement")]:
        vals = []
        for b, _ in bbs:
            m = d[b]["scores"].get(sc)
            vals += [f"{m['auroc']:.3f}", f"{m['aurc']:.2f}"] if m else ["--", "--"]
        lines.append(f"{lab} & " + " & ".join(vals) + " \\\\")
    lines.append("oracle & " + " & ".join(f"-- & {d[b]['oracle_aurc']:.2f}" for b, _ in bbs) + " \\\\")
    write("supp_selective.tex", lines + ["\\bottomrule", "\\end{tabular}"])


def defect():
    """Column-width copy of the defect table (same rows, shorter header)."""
    src = GEN / "tab_defect.tex"
    if not src.exists():
        return
    rows = [l for l in src.read_text().splitlines() if l.endswith("\\\\") and "Frozen decode" not in l]
    write("supp_defect.tex", ["\\begin{tabular}{@{}lrrrr@{}}", "\\toprule",
                              " & & & \\multicolumn{2}{c}{macro-CER (\\%)} \\\\", "\\cmidrule(l){4-5}",
                              "Previous decode & $n$ & U+FFFD (\\%) & all & without \\\\", "\\midrule"] + rows +
          ["\\bottomrule", "\\end{tabular}"])


def simulation():
    """Amendment 12 validity check: worst family-wise error over targets and certification rates (2,000 draws)."""
    d = load("sim_validity.json")
    if not d:
        return
    procs = [("union", "Bonf.\\ HB$\\cup$EB"), ("sgr", "SGR, HB"), ("union_tfst", "tune HB$\\cup$EB"),
             ("wsr_tfst", "tune Bet."), ("union_fb", "fallback HB$\\cup$EB"), ("wsr_fb", "fallback Bet."),
             ("union_peak", "peak HB$\\cup$EB"), ("wsr_peak", "peak Bet.")]
    # Amendment 14 adds 2,000 simulated speakers, enough to certify binding speaker-level targets
    cfgs = [("utt_large", "3,000 utt."), ("spk_large", "300 spk."), ("spk_xl", "2,000 spk.")]
    cfgs = [(c, lab) for c, lab in cfgs if c in d]
    lines = ["\\begin{tabular}{@{}l" + "rr" * len(cfgs) + "@{}}", "\\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{lab}}}" for _, lab in cfgs) + " \\\\",
             "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(cfgs))),
             "Procedure & " + " & ".join("FWER & cert." for _ in cfgs) + " \\\\", "\\midrule"]
    for p, lab in procs:
        vals = []
        for c, _ in cfgs:
            res = d[c]["results"]
            fw = max(v["fwer"] for k, v in res.items() if k.split("|")[0] == p)
            vals += [f"{fw:.3f}", f"{100 * res[f'{p}|0.02']['cert_rate']:.0f}/{100 * res[f'{p}|0.03']['cert_rate']:.0f}"]
        lines.append(f"{lab} & " + " & ".join(vals) + " \\\\")
    write("supp_sim.tex", lines + ["\\bottomrule", "\\end{tabular}"])


if __name__ == "__main__":
    bind = binding()
    scores(bind)
    heldout(bind)
    budget()
    commonvoice()
    noise()
    recal()
    selective()
    defect()
    simulation()
    for old in ("supp_indomain.tex", "supp_uttsplit.tex"):   # long tables of the earlier single-column version
        (GEN / old).unlink(missing_ok=True)
    print("supplementary tables written")
