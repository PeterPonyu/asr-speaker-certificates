"""Layout audit for matplotlib figures (used by fig_results.py before saving).

Reports, in display coordinates:
  - text or legend boxes that cover a data point (line vertex, scatter point, error-bar end) of any axes,
  - text or legend boxes that leave their own axes and enter another axes,
  - text boxes that overlap each other,
  - horizontal gaps between neighbouring panels wider than a limit (wasted space).
"""
from __future__ import annotations

import numpy as np
from matplotlib.collections import LineCollection, PathCollection


def _data_points(ax):
    pts = []
    for ln in ax.get_lines():
        if not ln.get_visible():
            continue
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        if x.size == 2 and (np.allclose(x, x[0]) or np.allclose(y, y[0])) and ln.get_marker() in ("None", "", None):
            continue  # reference lines (axhline/axvline) are not data
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.any():
            d = ax.transData.transform(np.c_[x[ok], y[ok]])
            if ln.get_linestyle() not in ("None", "", " ") and len(d) > 1:  # densify segments
                tt = np.linspace(0, 1, 25)[:, None]
                d = np.vstack([a + tt * (b - a) for a, b in zip(d[:-1], d[1:])])
            pts.append(d)
    for c in ax.collections:
        if isinstance(c, PathCollection):
            off = c.get_offsets()
            if len(off):
                off = np.asarray(off, float)
                off = off[np.all(np.isfinite(off), axis=1)]
                if len(off):
                    pts.append(c.get_offset_transform().transform(off))
        elif isinstance(c, LineCollection):  # error bars
            for seg in c.get_segments():
                seg = np.asarray(seg, float)
                seg = seg[np.all(np.isfinite(seg), axis=1)]
                if len(seg):
                    pts.append(ax.transData.transform(seg))
    return np.vstack(pts) if pts else np.zeros((0, 2))


def _boxes(fig, ax):
    r = fig.canvas.get_renderer()
    out = []
    for t in ax.texts:
        if t.get_visible() and t.get_text().strip():
            out.append((f"text '{t.get_text()[:24]}'", t.get_window_extent(r)))
    lg = ax.get_legend()
    if lg is not None:
        out.append(("legend", lg.get_window_extent(r)))
    return out


def audit(fig, name, max_gap_in=0.55, pad_px=1.0):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    axes = [a for a in fig.axes if a.get_visible()]
    problems = []
    for i, ax in enumerate(axes):
        pts = _data_points(ax)
        for label, bb in _boxes(fig, ax):
            b = bb.expanded(1.0, 1.0)
            if len(pts):
                inside = (pts[:, 0] >= b.x0 - pad_px) & (pts[:, 0] <= b.x1 + pad_px) & \
                         (pts[:, 1] >= b.y0 - pad_px) & (pts[:, 1] <= b.y1 + pad_px)
                if inside.any():
                    problems.append(f"{name} panel {i}: {label} covers {int(inside.sum())} data points")
            for j, other in enumerate(axes):
                if j != i and b.overlaps(other.get_window_extent(r)):
                    problems.append(f"{name} panel {i}: {label} enters panel {j}")
        tb = [bb for _, bb in _boxes(fig, ax)]
        for a in range(len(tb)):
            for c in range(a + 1, len(tb)):
                if tb[a].overlaps(tb[c]):
                    problems.append(f"{name} panel {i}: two annotations overlap")
    # every text-like element of the figure against every other (titles, letters, labels, legends)
    items = []
    for i, ax in enumerate(axes):
        for t in [ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label] + list(ax.texts):
            if t.get_visible() and t.get_text().strip():
                items.append((f"panel {i} '{t.get_text()[:18]}'", t.get_window_extent(r)))
        x0, x1 = sorted(ax.get_xlim()); y0, y1 = sorted(ax.get_ylim())
        for tk in ax.xaxis.get_major_ticks():
            if x0 - 1e-9 <= tk.get_loc() <= x1 + 1e-9 and tk.label1.get_visible() and tk.label1.get_text().strip():
                items.append((f"panel {i} tick '{tk.label1.get_text()[:8]}'", tk.label1.get_window_extent(r)))
        for tk in ax.yaxis.get_major_ticks():
            if y0 - 1e-9 <= tk.get_loc() <= y1 + 1e-9 and tk.label1.get_visible() and tk.label1.get_text().strip():
                items.append((f"panel {i} tick '{tk.label1.get_text()[:8]}'", tk.label1.get_window_extent(r)))
        if ax.get_legend() is not None:
            items.append((f"panel {i} legend", ax.get_legend().get_window_extent(r)))
    for t in fig.texts:
        if t.get_visible() and t.get_text().strip():
            items.append((f"figure text '{t.get_text()[:12]}'", t.get_window_extent(r)))
    for lg in fig.legends:
        items.append(("figure legend", lg.get_window_extent(r)))
    for a in range(len(items)):
        for c in range(a + 1, len(items)):
            same_axis_ticks = (" tick" in items[a][0] and " tick" in items[c][0]
                               and items[a][0].split(" tick")[0] == items[c][0].split(" tick")[0]
                               and abs(items[a][1].y0 - items[c][1].y0) < 3)  # rotated x labels: boxes only
            if items[a][1].overlaps(items[c][1]) and not same_axis_ticks:
                problems.append(f"{name}: {items[a][0]} overlaps {items[c][0]}")
    fbb = fig.bbox
    for lab, bb in items:
        if bb.x0 < fbb.x0 - 2 or bb.y0 < fbb.y0 - 2 or bb.x1 > fbb.x1 + 2 or bb.y1 > fbb.y1 + 2:
            problems.append(f"{name}: {lab} is clipped by the figure edge")
    # figure-level legends against panels and their data
    for lg in fig.legends:
        b = lg.get_window_extent(r)
        for j, other in enumerate(axes):
            if b.overlaps(other.get_window_extent(r)):
                problems.append(f"{name}: figure legend enters panel {j}")
    # horizontal gaps between panels in the same row (tight boxes include labels)
    dpi = fig.dpi
    rows = {}
    for ax in axes:
        bb = ax.get_tightbbox(r)
        key = round(ax.get_position().y0, 2)
        rows.setdefault(key, []).append(bb)
    for key, bbs in rows.items():
        bbs = sorted(bbs, key=lambda b: b.x0)
        for a, b in zip(bbs, bbs[1:]):
            gap = (b.x0 - a.x1) / dpi
            if gap > max_gap_in:
                problems.append(f"{name}: horizontal gap of {gap:.2f} in between panels")
    for p in problems:
        print("LAYOUT", p)
    return problems
