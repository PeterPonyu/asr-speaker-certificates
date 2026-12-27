"""Result figures (all values read from results/*.json; nothing recomputed by hand).

fig2_budget    speaker budget on ST-CMDS: bound, certification vs number of speakers
fig3_indomain  AISHELL-1 in-domain operating points of the primary certificate, per recognizer
fig4_scores    confidence measures: certified acceptance, ranking quality, tuned-threshold violations
fig5_noise     ESC-50 noise: clean-calibrated transfer, shift monitor, in-condition recalibration

Layout rules: panels are placed with explicit margins and gaps (no automatic layout); legends sit in a
strip above the panels, never inside a plotting area; every figure passes figcheck.audit (no annotation
on data, nothing crossing into another panel, no wide gaps) before it is saved.
usage: fig_results.py [all]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import C, DCOL, LABEL, MARK, plt  # noqa: E402
from figcheck import audit  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asrr1.budget import n_min_bonferroni  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "article" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
BBS = ["paraformer", "sensevoice", "whisper", "belle"]
DELTA = 0.1
K_GRID = 200
MINUS = "−"


def load(name):
    p = RES / name
    return json.load(open(p)) if p.exists() else None


def n_min_perfect(alpha, level, gamma=0.5):
    return math.log(gamma / level) / (-math.log1p(-alpha))


def panels(widths, height, left=0.44, right=0.06, bottom=0.42, top=0.30, gaps=None):
    """Figure of DCOL width with panels of relative widths; margins and gaps in inches."""
    n = len(widths)
    gaps = gaps if gaps is not None else [0.42] * (n - 1)
    fig = plt.figure(figsize=(DCOL, height))
    avail = DCOL - left - right - sum(gaps)
    unit = avail / sum(widths)
    axes, x = [], left
    for i, w in enumerate(widths):
        ax = fig.add_axes([x / DCOL, bottom / height, w * unit / DCOL, (height - bottom - top) / height])
        axes.append(ax)
        x += w * unit + (gaps[i] if i < n - 1 else 0)
    return fig, axes


def letter(ax, s, fig, dx=0.38):
    """Panel letter in the margin above the top-left corner of the axes, dx inches to its left."""
    pos = ax.get_position()
    fig.text(pos.x0 - dx / fig.get_figwidth(), pos.y1 + 0.04 / fig.get_figheight(), s, fontsize=10,
             fontweight="bold", ha="left", va="bottom")


def tidy(ax):
    ax.tick_params(length=2.5, pad=1.5)
    ax.grid(axis="y", color="#E6E6E6", lw=0.5, zorder=0)
    ax.set_axisbelow(True)


def strip_legend(fig, handles, labels, ncol, y=1.0, x=0.5, fontsize=7.5):
    return fig.legend(handles, labels, frameon=False, fontsize=fontsize, loc="upper center", ncol=ncol,
                      bbox_to_anchor=(x, y), handlelength=1.8, columnspacing=1.2, handletextpad=0.4,
                      borderaxespad=0.15)


def rec_handle(bb, line=True):
    return Line2D([], [], color=C[bb], marker=MARK[bb], ms=4, lw=1.0 if line else 0)


def save(fig, name):
    probs = audit(fig, name)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"wrote {name}.pdf ({len(probs)} layout problems)")


# ---------------------------------------------------------------- speaker budget
def _budget_sources():
    """ST-CMDS: the full archive with ten utterances per speaker (Amendment 12 A1, speaker key of Amendment 13)
    when its results exist, else the prefix; Common Voice: the pooled speaker budget (A2 ii)."""
    full = {bb: load(f"stcmds_full_budget_{bb}_s1_m10.json") for bb in BBS}
    st = {bb: d for bb, d in full.items() if d} or \
        {bb: d for bb in BBS if (d := load(f"stcmds_budget_{bb}_s1.json"))}
    cv = {bb: d for bb in BBS if (d := load(f"commonvoice_budget_{bb}_s1.json"))}
    return st, cv


def fig_budget():
    D, CV = _budget_sources()
    if not D:
        print("fig_budget: no budget results yet")
        return
    avail = list(D)
    widths = [1.05, 1, 1] + ([1, 1] if CV else [1])
    gaps = [0.46, 0.30] + ([0.36, 0.30] if CV else [0.30])
    fig, axes = panels(widths, 2.22, left=0.52, right=0.16, top=0.58, gaps=gaps)
    ax = axes[0]
    al = np.linspace(0.01, 0.12, 120)
    ax.plot(al * 100, [n_min_perfect(a, DELTA) for a in al], color="#000000", lw=1.1)
    # Amendment 12: exact Bonferroni budget of an error-free recognizer on a grid spread uniformly in acceptance
    pis = np.linspace(1.0, 0.1, K_GRID)
    ax.plot(al * 100, [n_min_bonferroni(a, pis, np.zeros_like(pis), DELTA) for a in al], color="#000000",
            lw=1.1, ls=(0, (3, 2)))
    for bb in avail:
        b = D[bb]["summary"]["bound"]
        xs = sorted(float(a) for a in b if math.isfinite(b[a]["fst_median"]))
        ax.plot([x * 100 for x in xs], [b[str(x)]["fst_median"] for x in xs], marker=MARK[bb], ms=3.5,
                color=C[bb], lw=0.9)
    for J in (20, 200):
        ax.axhline(J, color="#9A9A9A", lw=0.6, ls=(0, (1, 1.5)))
    ax.set_yscale("log")
    ax.set_ylim(9, 2500)
    ax.set_xlim(1, 12)
    ax.set_xticks([2, 5, 10])
    ax.set_yticks([10, 100, 1000])
    ax.set_yticklabels(["10", "100", "1000"])
    ax.minorticks_off()
    ax.set_xlabel("target $\\alpha$ (%)")
    ax.set_ylabel("units needed")
    tidy(ax)

    def curve(src, bb, level, proc, alpha):
        rows = [r for r in src[bb]["rows"] if r["level"] == level and r["proc"] == proc and r["alpha"] == alpha]
        Js = sorted({r["J"] for r in rows})
        return Js, [np.mean([r["certified"] for r in rows if r["J"] == J]) for J in Js]

    styles = [("wsr_tfst", "-"), ("union_tfst", (0, (2.5, 1.5)))]
    full = bool(load("stcmds_full_budget_paraformer_s1_m10.json"))
    st_alphas = (0.05, 0.03) if full else (0.10, 0.05)   # the full archive reaches binding targets of 5 and 3%
    spec = [(axes[1], D, st_alphas[0], f"ST-CMDS, {st_alphas[0] * 100:g}%"),
            (axes[2], D, st_alphas[1], f"ST-CMDS, {st_alphas[1] * 100:g}%")]
    if CV:
        spec += [(axes[3], CV, 0.10, "Common Voice, 10%"), (axes[4], CV, 0.05, "Common Voice, 5%")]
    for k, (ax, src, alpha, title) in enumerate(spec):
        bbs = [bb for bb in BBS if bb in src]
        jmax = max(r["J"] for bb in bbs for r in src[bb]["rows"])
        for bi, bb in enumerate(bbs):
            dodge = 1.0 + 0.035 * (bi - (len(bbs) - 1) / 2)  # small offset so identical curves stay visible
            for proc, ls in styles:
                Js, fr = curve(src, bb, "spk", proc, alpha)
                Js = [jmax if J == max(Js) and src is CV else J for J in Js]   # "all" at a common position
                ax.plot([J * dodge for J in Js], fr, color=C[bb], ls=ls, lw=1.0,
                        marker=MARK[bb] if ls == "-" else None, ms=3.0)
        bnd = [src[bb]["summary"]["bound"][str(alpha)]["fst_median"] for bb in bbs]
        bnd = [x for x in bnd if math.isfinite(x)]
        if bnd:
            ax.axvline(np.median(bnd), color="#6E6E6E", lw=0.7, ls=(0, (1, 1.5)))
        ticks = sorted({J for bb in bbs for J in curve(src, bb, "spk", "wsr_tfst", alpha)[0]})
        if src is CV:   # every remaining speaker ("all", about 1,940) at the right end
            ticks = [J for J in (20, 100, 400) if J in ticks] + [jmax]
            labs = [str(J) for J in ticks[:-1]] + ["all"]
        else:
            ticks = [J for J in ticks if J in ((10, 100, 400) if full else (10, 50, 200))]
            labs = [str(J) for J in ticks]
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels(labs)
        ax.minorticks_off()
        ax.set_ylim(-0.04, 1.04)
        ax.set_xlabel("calibration speakers $J$")
        ax.set_title(title, fontsize=7.5, pad=2.5)
        if k == 0:
            ax.set_ylabel("fraction certified")
        if k in (1, 3):
            ax.set_yticklabels([])
        tidy(ax)
    for ax, s_, dx in zip(axes, "abcde", (0.40, 0.40, 0.22, 0.30, 0.22)):
        letter(ax, s_, fig, dx)
    h = [Line2D([], [], color="#000000", lw=1.1), Line2D([], [], color="#000000", lw=1.1, ls=(0, (3, 2)))] + \
        [rec_handle(bb) for bb in avail] + \
        [Line2D([], [], color="#555555", lw=1.0), Line2D([], [], color="#555555", lw=1.0, ls=(0, (2.5, 1.5)))]
    labs = ["error-free, level $\\delta$", "error-free, Bonferroni, $K=200$"] + [LABEL[bb] for bb in avail] + \
        ["betting, tune order", "HB$\\cup$EB, tune order"]
    strip_legend(fig, h, labs, ncol=4)
    save(fig, "fig2_budget")


# ---------------------------------------------------------------- in-domain operating points
def fig_indomain(alphas=(0.015, 0.02, 0.03, 0.05)):
    avail = [bb for bb in BBS if load(f"aishell_indomain_{bb}.json")]
    if not avail:
        print("fig_indomain: no results yet")
        return
    fig, axes = panels([1] * len(avail), 2.02, left=0.44, top=0.44, gaps=[0.34] * (len(avail) - 1))
    marks = dict(zip(alphas, ["o", "s", "^", "D"]))
    for i, (ax, bb) in enumerate(zip(axes, avail)):
        d = load(f"aishell_indomain_{bb}.json")
        full = d["summary"]["full_set"]["test"]["macro_cer"] * 100
        shown = [a for a in alphas if a * 100 <= full * 1.7]
        xs_all = [100.0]
        for a in shown:
            rows = [r for r in d["rows"] if r["score"] == "s1" and r["level"] == "utt" and r["proc"] == "union"
                    and r["eval"] == "test" and r["alpha"] == a and r["certified"]]
            ax.axhline(a * 100, color="#9A9A9A", lw=0.6, ls=(0, (2, 2)), zorder=1)
            if rows:
                x = [r["accept_frac"] * 100 for r in rows]
                xs_all += x
                ax.scatter(x, [r["acc_macro_cer"] * 100 for r in rows], s=11, marker=marks[a], color=C[bb],
                           alpha=0.75, edgecolor="none", zorder=3)
            pl = [r for r in d["rows"] if r["score"] == "s1" and r["proc"] == "plugin" and r["eval"] == "test"
                  and r["alpha"] == a and r["certified"]]
            if pl and a * 100 < full:
                xm = np.mean([r["accept_frac"] * 100 for r in pl])
                xs_all.append(xm)
                ax.scatter([xm], [np.mean([r["acc_macro_cer"] * 100 for r in pl])], s=17, marker=marks[a],
                           facecolor="white", edgecolor="#555555", lw=0.7, zorder=4)
        ax.scatter([100], [full], s=38, marker="*", color="#000000", zorder=5)
        lo = max(0.0, min(xs_all) - 3)
        ax.set_xlim(lo, 101.5)
        ax.set_ylim(0, max(full, max(shown) * 100) * 1.12)
        ymax = max(full, max(shown) * 100) * 1.12
        ticks = []
        for v in sorted({a * 100 for a in shown} | ({round(full)} if full > 4 else set()), reverse=True):
            if all(abs(v - t) > 0.075 * ymax for t in ticks):
                ticks.append(v)
        ax.set_yticks(sorted(ticks + [0]))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(LABEL[bb], fontsize=8, pad=2.5)
        ax.set_xlabel("acceptance (%)")
        if i == 0:
            ax.set_ylabel("accepted CER (%)")
        tidy(ax)
        ax.grid(False)
    for i, (ax, s) in enumerate(zip(axes, "abcd")):
        letter(ax, s, fig, 0.40 if i == 0 else 0.28)
    h = [Line2D([], [], color="#333333", marker=marks[a], ls="", ms=4) for a in alphas] + \
        [Line2D([], [], color="#555555", marker="o", ls="", ms=4.2, markerfacecolor="white"),
         Line2D([], [], color="#000000", marker="*", ls="", ms=6.5)]
    labs = [f"certified, {a*100:g}%" for a in alphas] + ["tuned threshold (mean)", "accept all"]
    strip_legend(fig, h, labs, ncol=6)
    save(fig, "fig3_indomain")


# ---------------------------------------------------------------- confidence measures
SCORE_LABEL = {"s1": "log-\npost.", "s2": "min\nprob.", "mp": "mean\nprob.", "ent_lin": "Gibbs",
               "ent_exp": "Gibbs\nexp.", "ts_lin": "Tsallis", "ts_min": "Tsallis\nmin", "margin": "margin",
               "cem": "LR", "reg": "GBM", "nn": "NN"}


def load_ind(bb):
    """In-domain results with the neural estimator's rows (Amendment 12) from their own file."""
    d = load(f"aishell_indomain_{bb}.json")
    t = load(f"aishell_indomain_{bb}_nn.json")
    if d is not None and t is not None:
        d["rows"] = d["rows"] + [r for r in t["rows"] if r["score"] == "nn"]
    return d


def fig_scores(alpha=0.015, alpha_c=0.02):
    avail = [bb for bb in BBS if load(f"aishell_indomain_{bb}.json")]
    if not avail:
        return
    sel = load("selective_metrics.json") or {}
    scores = list(SCORE_LABEL)
    fig, axes = panels([3.1, 1, 1], 2.22, left=0.44, bottom=0.46, top=0.42, gaps=[0.40, 0.42])
    ax = axes[0]
    width = 0.84 / len(avail)
    rng = np.random.default_rng(0)
    for oi, bb in enumerate(avail):
        d = load_ind(bb)
        for si, sc in enumerate(scores):
            rows = [r for r in d["rows"] if r["score"] == sc and r["level"] == "utt" and r["proc"] == "union"
                    and r["eval"] == "test" and r["alpha"] == alpha]
            if not rows:
                continue
            acc = np.array([r["accept_frac"] * 100 for r in rows])
            x0 = si - 0.42 + width * (oi + 0.5)
            ax.scatter(x0 + rng.uniform(-0.3, 0.3, acc.size) * width, acc, s=4, color=C[bb], alpha=0.5,
                       edgecolor="none", zorder=3)
            ax.hlines(acc.mean(), x0 - 0.45 * width, x0 + 0.45 * width, color=C[bb], lw=1.5, zorder=4)
    for si in range(1, len(scores)):
        ax.axvline(si - 0.5, color="#EDEDED", lw=0.6, zorder=0)
    ax.set_xticks(range(len(scores)))
    ax.set_xticklabels([SCORE_LABEL[s] for s in scores], fontsize=6.9, linespacing=0.95)
    ax.set_xlim(-0.55, len(scores) - 0.45)
    ax.set_ylim(-3, 103)
    ax.set_ylabel("acceptance (%)")
    ax.set_title(f"certified acceptance, {alpha*100:g}%", fontsize=8, pad=2.5)
    ax.tick_params(length=2.5, pad=1.5)
    ax = axes[1]
    for bb in avail:
        if bb not in sel:
            continue
        d = load_ind(bb)
        xs, ys = [], []
        for sc in scores:
            rows = [r for r in d["rows"] if r["score"] == sc and r["level"] == "utt" and r["proc"] == "union"
                    and r["eval"] == "test" and r["alpha"] == alpha_c]
            if rows and sc in sel[bb]["scores"]:
                xs.append(sel[bb]["scores"][sc]["auroc"])
                ys.append(np.mean([r["accept_frac"] * 100 for r in rows]))
        ax.scatter(xs, ys, s=13, marker=MARK[bb], color=C[bb], alpha=0.85, edgecolor="none", zorder=3)
    ax.set_xlabel("error-detection AUROC")
    ax.set_ylabel("acceptance (%)")
    ax.set_title(f"ranking quality, {alpha_c*100:g}%", fontsize=8, pad=2.5)
    ax.set_ylim(-4, 100)
    tidy(ax)
    ax = axes[2]
    for bb in avail:
        d = load_ind(bb)
        full = d["summary"]["full_set"]["test"]["macro_cer"]
        rows = [r for r in d["rows"] if r["score"] == "s1" and r["proc"] == "plugin" and r["eval"] == "test"]
        al = sorted({r["alpha"] for r in rows if r["alpha"] < full})
        vr = [np.mean([r["violation"] for r in rows if r["alpha"] == a]) for a in al]
        ax.plot([a * 100 for a in al], vr, marker=MARK[bb], ms=3.2, color=C[bb], lw=1.0)
    ax.axhline(DELTA, color="#000000", lw=0.7, ls=(0, (3, 2)))
    ax.set_xscale("log")
    ax.set_xticks([1, 1.5, 2, 3, 5])
    ax.set_xticklabels(["1", "1.5", "2", "3", "5"])
    ax.minorticks_off()
    ax.set_xlabel("binding target $\\alpha$ (%)")
    ax.set_ylabel("violation rate")
    ax.set_title("tuned threshold", fontsize=8, pad=2.5)
    ax.set_ylim(-0.03, 1.03)
    tidy(ax)
    for ax, s in zip(axes, "abc"):
        letter(ax, s, fig)
    strip_legend(fig, [rec_handle(bb, line=False) for bb in avail], [LABEL[bb] for bb in avail],
                 ncol=len(avail), x=0.5)
    save(fig, "fig4_scores")


# ---------------------------------------------------------------- noise
def best_alpha(d, alphas=(0.01, 0.015, 0.02, 0.03, 0.05, 0.10)):
    """Lowest binding target that the clean primary certificate meets in every draw."""
    full = d["summary"]["full_set"]["test"]["macro_cer"]
    for a in alphas:
        rows = [r for r in d["rows"] if r["score"] == "s1" and r["level"] == "utt" and r["proc"] == "union"
                and r["eval"] == "test" and r["alpha"] == a]
        if rows and a < full and all(r["certified"] for r in rows):
            return a
    return None


def fig_noise(alpha_d=0.03):
    avail = [bb for bb in BBS if load(f"aishell_indomain_{bb}.json")]
    if not avail:
        return
    snrs = [25, 15, 5, 0, -5]
    fig, axes = panels([1, 1, 1, 1.05], 2.18, left=0.50, top=0.42, gaps=[0.40, 0.38, 0.44])
    labs, hands = [], []
    for bb in avail:
        d = load(f"aishell_indomain_{bb}.json")
        alpha = best_alpha(d)
        if alpha is None:
            continue
        conds = ["test"] + [f"esc50_snr{s:+d}" for s in snrs]
        bi = avail.index(bb)
        xs = [x + 0.09 * (bi - (len(avail) - 1) / 2) for x in range(len(snrs) + 1)]  # dodged per recognizer
        acc_m, cer_m, cer_lo, cer_hi, ks, ok_x, viol = [], [], [], [], [], [], []
        for x, ev in zip(xs, conds):
            rows = [r for r in d["rows"] if r["score"] == "s1" and r["level"] == "utt" and r["proc"] == "union"
                    and r["eval"] == ev and r["alpha"] == alpha]
            if not rows:
                continue
            ok_x.append(x)
            c = np.array([(r["acc_macro_cer"] - alpha) * 100 for r in rows if r["certified"]])
            acc_m.append(np.mean([r["accept_frac"] * 100 for r in rows]))
            cer_m.append(np.nanmean(c) if c.size else np.nan)
            cer_lo.append(np.nanmin(c) if c.size else np.nan)
            cer_hi.append(np.nanmax(c) if c.size else np.nan)
            ks.append(np.mean([r["ks"] for r in rows]))
            viol.append(sum(r["violation"] for r in rows))
        cm = np.array(cer_m)
        axes[0].errorbar(ok_x, cm, yerr=[cm - cer_lo, np.array(cer_hi) - cm], marker=MARK[bb], ms=3.2,
                         color=C[bb], capsize=1.5, lw=1.0, elinewidth=0.7)
        axes[1].plot(ok_x, acc_m, marker=MARK[bb], ms=3.2, color=C[bb], lw=1.0)
        axes[2].plot(ok_x, ks, color=C[bb], lw=1.0, zorder=2)
        for x, k, v in zip(ok_x, ks, viol):
            axes[2].scatter([x], [k], s=13, marker=MARK[bb], color=C[bb] if v >= 2 else "white",
                            edgecolor=C[bb], lw=0.8, zorder=3)
        hands.append(rec_handle(bb))
        labs.append(f"{LABEL[bb]}, {alpha*100:g}%")
        for snr in ("+5", "+0"):
            nc = load(f"aishell_indomain_{bb}_noisecal{snr}.json")
            if nc is None:
                continue
            clean = [r for r in d["rows"] if r["score"] == "s1" and r["level"] == "utt" and r["proc"] == "union"
                     and r["eval"] == f"esc50_snr{snr}" and r["alpha"] == alpha_d and r["certified"]]
            rec = [r for r in nc["rows"] if r["score"] == "s1" and r["level"] == "utt" and r["proc"] == "union"
                   and r["eval"] == "test" and r["alpha"] == alpha_d and r["certified"]]
            if not clean or not rec:
                continue
            pts = [(np.mean([r["accept_frac"] * 100 for r in rows]),
                    np.mean([r["acc_macro_cer"] * 100 for r in rows])) for rows in (clean, rec)]
            axes[3].annotate("", xy=pts[1], xytext=pts[0],
                             arrowprops=dict(arrowstyle="-|>", color=C[bb], lw=0.9, mutation_scale=6,
                                             linestyle="-" if snr == "+5" else (0, (2.5, 1.5)),
                                             shrinkA=2.5, shrinkB=2.5))
            mk = MARK[bb]
            axes[3].scatter(*pts[0], s=15, marker=mk, facecolor="white", edgecolor=C[bb], lw=0.8, zorder=4)
            axes[3].scatter(*pts[1], s=15, marker=mk, color=C[bb], zorder=4)
    axes[0].axhline(0, color="#000000", lw=0.7, ls=(0, (3, 2)))
    axes[0].set_ylabel("excess CER (points)")
    axes[1].set_ylabel("acceptance (%)")
    axes[2].axhline(0.15, color="#000000", lw=0.7, ls=(0, (3, 2)))
    axes[2].set_ylabel("KS distance")
    for ax in axes[:3]:
        ax.set_xticks(range(len(snrs) + 1))
        ax.set_xticklabels(["cl."] + [str(s).replace("-", MINUS) for s in snrs])
        ax.set_xlim(-0.4, len(snrs) + 0.4)
        ax.set_xlabel("SNR (dB)")
        tidy(ax)
    ax = axes[3]
    ax.axhline(alpha_d * 100, color="#000000", lw=0.7, ls=(0, (3, 2)))
    ax.set_xlabel("acceptance (%)")
    ax.set_ylabel("accepted-set CER (%)")
    tidy(ax)
    for ax, s, t in zip(axes, "abcd", ["excess over target", "acceptance", "shift monitor",
                                       f"recalibration, {alpha_d*100:g}%"]):
        ax.set_title(t, fontsize=8, pad=2.5)
        letter(ax, s, fig)
    hands += [Line2D([], [], color="#555555", lw=0.9), Line2D([], [], color="#555555", lw=0.9, ls=(0, (2.5, 1.5)))]
    labs += ["5 dB (d)", "0 dB (d)"]
    strip_legend(fig, hands, labs, ncol=len(hands), fontsize=7.2)
    save(fig, "fig5_noise")


# ---------------------------------------------------------------- speakers and confidence level
def fig_speakers():
    ps = load("per_speaker.json")
    if not ps:
        return
    from figstyle import COL
    W, H, TOP = COL, 2.2, 0.66
    fig = plt.figure(figsize=(W, H))
    ax1 = fig.add_axes([0.42 / W, 0.40 / H, 1.28 / W, (H - 0.40 - TOP) / H])
    ax2 = fig.add_axes([(0.42 + 1.28 + 0.46) / W, 0.40 / H, 1.28 / W, (H - 0.40 - TOP) / H])
    hands, labs = [], []
    for bb in BBS:
        if bb not in ps:
            continue
        sp = ps[bb]["speakers"].values()
        ax1.scatter([v["full_cer"] * 100 for v in sp], [v["acc"] * 100 for v in sp], s=9, marker=MARK[bb],
                    color=C[bb], alpha=0.8, edgecolor="none", zorder=3)
        hands.append(rec_handle(bb, line=False))
        labs.append(f"{LABEL[bb]}, {ps[bb]['alpha']*100:g}%")
    ax1.set_xscale("log")
    ax1.set_xticks([1, 2, 5, 10])
    ax1.set_xticklabels(["1", "2", "5", "10"])
    ax1.minorticks_off()
    ax1.set_xlabel("speaker full-set CER (%)")
    ax1.set_ylabel("acceptance (%)")
    ax1.set_title("per test speaker", fontsize=8, pad=2.5)
    tidy(ax1)
    deltas = [0.05, 0.1, 0.2]
    tags = {0.05: "_d0.05", 0.1: "", 0.2: "_d0.2"}
    sty = {"union": ("#000000", "-", "o"), "union_tfst": ("#E69F00", (0, (2.5, 1.5)), "D"),
           "wsr_tfst": ("#E69F00", "-", "^")}
    for proc, (col, ls, mk) in sty.items():
        ys = []
        for dl in deltas:
            acc = []
            for bb in BBS:
                d = load(f"aishell_indomain_{bb}{tags[dl]}.json")
                if d is None:
                    continue
                full = d["summary"]["full_set"]["test"]["macro_cer"]
                acc += [r["accept_frac"] * 100 if r["certified"] else 0.0 for r in d["rows"]
                        if r["score"] == "s1" and r["level"] == "utt" and r["proc"] == proc and r["eval"] == "test"
                        and r["alpha"] < full]
            ys.append(np.mean(acc) if acc else np.nan)
        ax2.plot(deltas, ys, color=col, ls=ls, marker=mk, ms=3.5, lw=1.0)
        hands.append(Line2D([], [], color=col, ls=ls, marker=mk, ms=3.5, lw=1.0))
        labs.append({"union": "HB$\\cup$EB, Bonf.", "union_tfst": "HB$\\cup$EB, tune",
                     "wsr_tfst": "betting, tune"}[proc])
    ax2.set_xscale("log")
    ax2.set_xticks(deltas)
    ax2.set_xticklabels(["0.05", "0.1", "0.2"])
    ax2.minorticks_off()
    ax2.set_ylim(30, 75)
    ax2.set_xlabel("failure probability $\\delta$")
    ax2.set_ylabel("accepted traffic (%)")
    ax2.set_title("confidence level", fontsize=8, pad=2.5)
    tidy(ax2)
    for ax, s_ in ((ax1, "a"), (ax2, "b")):
        pos = ax.get_position()
        fig.text(pos.x0 - 0.36 / W, pos.y1 + 0.04 / H, s_, fontsize=10, fontweight="bold", ha="left", va="bottom")
    n_rec = sum(1 for bb in BBS if bb in ps)
    fig.legend(hands[:n_rec], labs[:n_rec], frameon=False, fontsize=7, loc="upper left", ncol=2,
               bbox_to_anchor=(0.0, 1.0), handlelength=1.0, columnspacing=0.5, handletextpad=0.25,
               borderaxespad=0.1, labelspacing=0.25)
    fig.legend(hands[n_rec:], labs[n_rec:], frameon=False, fontsize=7, loc="upper right", ncol=1,
               bbox_to_anchor=(1.0, 1.0), handlelength=1.6, handletextpad=0.3, borderaxespad=0.1, labelspacing=0.2)
    save(fig, "fig6_speakers")


if __name__ == "__main__":
    fig_budget()
    fig_indomain()
    if len(sys.argv) > 1 and sys.argv[1] == "all":
        fig_scores()
        fig_noise()
        fig_speakers()
