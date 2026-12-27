"""Fig. 1 schematic: writes analysis/fig1_schematic.svg and article/figures/fig1_schematic.pdf.

Every label is measured with the Arial metrics, so the script checks what a drawing program does not: no two labels
overlap, no arrow or icon touches a label, every arrow shaft is horizontal, vertical or at 45 degrees, and every
arrowhead has the color of its shaft. Symbols are set as in the text of the paper: italic variables, upright
operators and a five-pointed star on the selected threshold. Arial Italic has no Greek glyphs, so Greek variables are
the upright Arial glyphs slanted by 12 degrees, the slant of Arial Italic.

Colors (Okabe-Ito): blue for calibration and the certificate, green for accept, vermilion for defer and refuse,
amber for the shift monitor only, dark grey for the plain data flow.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parents[1]
SVG = ROOT / "analysis" / "fig1_schematic.svg"
PDF = ROOT / "article" / "figures" / "fig1_schematic.pdf"

W, H = 504, 377          # one unit = 0.5 pt; the figure is one column (3.5 in) wide
FS, FT = 14, 15          # 7 pt labels, 7.5 pt headings
GREY, BLUE, TUNE = "#4D4D4D", "#0072B2", "#7F9BB8"
GREEN, GREEN_T = "#009E73", "#00785A"
VERM, VERM_T = "#D55E00", "#B04A00"
AMBER, AMBER_S, AMBER_T = "#E69F00", "#C77700", "#9A5D00"
INK = "#222222"
SLANT = 12               # degrees, the slant of Arial Italic
GREEK = set("απλδ")


def _face(style):
    path = subprocess.run(["fc-match", "-f", "%{file}", f"Arial:style={style}"], capture_output=True, text=True,
                          check=True).stdout
    if "arial" not in path.lower():
        raise SystemExit(f"Arial {style} is not installed (fc-match gave {path})")
    f = TTFont(path)
    cmap, hmtx, upem = f.getBestCmap(), f["hmtx"].metrics, f["head"].unitsPerEm
    return lambda ch: hmtx[cmap[ord(ch)]][0] / upem


FACE = {(False, False): _face("Regular"), (True, False): _face("Bold"),
        (False, True): _face("Italic"), (True, True): _face("Bold Italic")}

out: list[str] = []      # SVG elements
labels: list[tuple] = []  # (x0, y0, x1, y1, text) of every label
segments: list[tuple] = []  # (x0, y0, x1, y1, color) of every arrow shaft
icons: list[tuple] = []  # (x0, y0, x1, y1, name) of every icon


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def runs(text):
    """Split a label into runs. Inside `...` letters are math variables (italic), except the operators E and Pr;
    '*' is the star of the selected threshold."""
    out_runs, math, i = [], False, 0
    while i < len(text):
        c = text[i]
        if c == "`":
            math = not math
            i += 1
            continue
        if math and text.startswith("Pr", i):
            out_runs.append(("Pr", "up")); i += 2; continue
        if math and c == "*":
            out_runs.append(("*", "star")); i += 1; continue
        if math and c in GREEK:
            out_runs.append((c, "greek")); i += 1; continue
        if math and c.isalpha() and c != "E":
            out_runs.append((c, "ital")); i += 1; continue
        out_runs.append((c, "up")); i += 1
    return out_runs


def width(text, size=FS, bold=False):
    w = 0.0
    for s, kind in runs(text):
        if kind == "star":
            w += 0.42 * size
        else:
            f = FACE[(bold, kind == "ital")]
            w += sum(f(ch) for ch in s) * size
    return w


def star(cx, cy, r, color):
    import math
    pts = []
    for k in range(10):
        a = math.pi / 2 + k * math.pi / 5
        rr = r if k % 2 == 0 else r * 0.42
        pts.append(f"{cx + rr * math.cos(a):.2f},{cy - rr * math.sin(a):.2f}")
    return f'<polygon points="{" ".join(pts)}" fill="{color}"/>'


def label(x, y, text, size=FS, bold=False, color=INK, anchor="start", check=True):
    w = width(text, size, bold)
    x0 = x - w / 2 if anchor == "middle" else x
    cur, buf = x0, []
    wt = ' font-weight="bold"' if bold else ""
    pending = ""

    def flush(cur_x):
        nonlocal pending
        if pending:
            buf.append(f'<text x="{cur_x:.2f}" y="{y}" font-size="{size}"{wt} fill="{color}" '
                       f'xml:space="preserve">{esc(pending)}</text>')
        pending = ""

    start = cur
    for s, kind in runs(text):
        if kind == "up":
            if not pending:
                start = cur
            pending += s
            cur += sum(FACE[(bold, False)](ch) for ch in s) * size
            continue
        flush(start)
        if kind == "ital":
            buf.append(f'<text x="{cur:.2f}" y="{y}" font-size="{size}"{wt} font-style="italic" fill="{color}">'
                       f'{esc(s)}</text>')
            cur += sum(FACE[(bold, True)](ch) for ch in s) * size
        elif kind == "greek":
            buf.append(f'<text transform="translate({cur:.2f},{y}) skewX(-{SLANT})" font-size="{size}"{wt} '
                       f'fill="{color}">{esc(s)}</text>')
            cur += FACE[(bold, False)](s) * size
        else:  # star, set as a superscript
            r = 0.19 * size
            buf.append(star(cur + 0.08 * size + r, y - 0.60 * size, r, color))
            cur += 0.42 * size
        start = cur
    flush(start)
    out.extend(buf)
    if check:
        labels.append((x0, y - 0.75 * size, x0 + w + 0.12 * size, y + 0.21 * size, text))
    return x0 + w


def marker_id(color):
    return "ar" + color.lstrip("#")


def arrow(points, color, head=True, dash=None, sw=1.3):
    for (xa, ya), (xb, yb) in zip(points, points[1:]):
        segments.append((xa, ya, xb, yb, color))
    d = "M" + " L".join(f"{x},{y}" for x, y in points)
    extra = f' stroke-dasharray="{dash}"' if dash else ""
    me = f' marker-end="url(#{marker_id(color)})"' if head else ""
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="miter"{extra}{me}/>')


def person(x, y, color):
    out.append(f'<g fill="{color}"><circle cx="{x}" cy="{y - 9}" r="5.2"/>'
               f'<path d="M{x - 9},{y + 8} Q{x - 9},{y - 2} {x},{y - 2} Q{x + 9},{y - 2} {x + 9},{y + 8} z"/></g>')
    return (x - 9, y - 14.2, x + 9, y + 8)


def group_box(boxes, name):
    icons.append((min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes),
                  max(b[3] for b in boxes), name))


def build():
    # ---------------- offline band ----------------
    out.append(f'<rect x="2" y="2" width="500" height="176" rx="9" fill="#F3F7FB" stroke="#C9D9EA" stroke-width="1.2"/>')
    label(12, 21, "Offline: labelled speakers", FT, bold=True)
    group_box([person(26, 58, TUNE), person(44, 54, TUNE), person(62, 58, TUNE)], "tune speakers")
    label(44, 84, "tune split", anchor="middle")
    group_box([person(22, 126, BLUE), person(40, 122, BLUE), person(58, 126, BLUE), person(76, 122, BLUE)],
              "calibration speakers")
    label(10, 152, "calibration units:")
    label(10, 168, "utterances or speakers")

    # threshold grid with the margin over it; the dot marks its peak, where the test order starts
    out.append('<g transform="translate(118,36)">'
               f'<rect x="0" y="0" width="70" height="44" rx="4" fill="#FFFFFF" stroke="{TUNE}" stroke-width="1.2"/>'
               f'<g stroke="{TUNE}" stroke-width="1.1"><line x1="8" y1="36" x2="62" y2="36"/>'
               + "".join(f'<line x1="{x}" y1="36" x2="{x}" y2="31"/>' for x in range(12, 61, 8)) +
               '</g>'
               f'<path d="M10,28 Q30,4 42,12 Q52,18 60,26" fill="none" stroke="{BLUE}" stroke-width="1.6"/>'
               f'<circle cx="38" cy="10.5" r="3.2" fill="{BLUE}"/></g>')
    icons.append((118, 36, 188, 80, "grid"))
    label(153, 95, "grid; order from", anchor="middle")
    label(153, 110, "margin peak", anchor="middle")
    arrow([(78, 58), (114, 58)], GREY)
    arrow([(192, 58), (220, 58)], GREY)
    arrow([(90, 122), (220, 122)], BLUE)

    # certificate
    out.append(f'<rect x="222" y="34" width="272" height="132" rx="8" fill="#FFFFFF" stroke="{BLUE}" stroke-width="1.5"/>')
    out.append(f'<g transform="translate(234,50)"><path d="M22,0 L44,8 L44,28 Q44,48 22,58 Q0,48 0,28 L0,8 z" '
               f'fill="{BLUE}"/><path d="M11,29 L19,37 L34,20" fill="none" stroke="#FFFFFF" stroke-width="4" '
               'stroke-linecap="round" stroke-linejoin="round"/></g>')
    icons.append((234, 50, 278, 108, "shield"))
    label(290, 58, "Learn-then-Test certificate", FT, bold=True)
    label(290, 78, "`p`-values: HB, EB, betting")
    label(290, 96, "Bonferroni or fixed sequence")
    label(240, 123, "margin:  `α − E[Y] = π(λ){α − R(λ)}`")
    label(240, 148, "`λ*` or none,  `Pr[R(λ*) > α] ≤ δ`", bold=True, color=BLUE)

    # ---------------- deployment band ----------------
    out.append(f'<rect x="2" y="188" width="500" height="186" rx="9" fill="#F4FAF6" stroke="#C6E3D1" stroke-width="1.2"/>')
    label(12, 207, "Deployment: no labels", FT, bold=True)

    out.append('<g transform="translate(10,226)"><rect x="0" y="0" width="56" height="40" rx="6" fill="#FFFFFF" '
               'stroke="#999999" stroke-width="1"/><polyline points="5,20 9,20 12,9 15,31 18,14 21,26 24,5 27,35 '
               '30,15 33,25 36,11 39,29 42,18 45,22 51,20" fill="none" stroke="#333333" stroke-width="1.4" '
               'stroke-linejoin="round"/></g>')
    icons.append((10, 226, 66, 266, "speech"))
    label(38, 282, "speech", anchor="middle")
    arrow([(68, 246), (86, 246)], GREY)

    out.append('<g transform="translate(88,226)"><rect x="4" y="4" width="40" height="32" rx="4" fill="#5A5A5A"/>'
               '<g stroke="#5A5A5A" stroke-width="2">'
               + "".join(f'<line x1="{x}" y1="0" x2="{x}" y2="4"/><line x1="{x}" y1="36" x2="{x}" y2="40"/>'
                         for x in (10, 18, 26, 34)) + '</g></g>')
    icons.append((88, 226, 136, 266, "chip"))
    label(112, 251, "ASR", bold=True, color="#FFFFFF", anchor="middle", check=False)
    label(112, 282, "frozen", anchor="middle")
    arrow([(136, 246), (152, 246)], GREY)

    out.append('<g transform="translate(156,222)"><path d="M0,0 L32,0 L42,10 L42,48 L0,48 z" fill="#FFFFFF" '
               'stroke="#777777" stroke-width="1.1"/><path d="M32,0 L32,10 L42,10" fill="none" stroke="#777777" '
               'stroke-width="1.1"/><g stroke="#AAAAAA" stroke-width="1.6"><line x1="6" y1="16" x2="34" y2="16"/>'
               '<line x1="6" y1="24" x2="34" y2="24"/><line x1="6" y1="32" x2="26" y2="32"/></g></g>')
    icons.append((156, 222, 198, 270, "transcript"))
    label(177, 266, "`s`", color=BLUE, anchor="middle", check=False)
    label(177, 286, "1-best, score", anchor="middle")
    arrow([(200, 246), (226, 246)], GREY)

    # gate: a square turned by 45 degrees
    out.append(f'<path d="M258,216 L288,246 L258,276 L228,246 z" fill="#FFFFFF" stroke="{BLUE}" stroke-width="1.5"/>')
    label(258, 251, "`s ≥ λ*`", anchor="middle", check=False)
    arrow([(258, 166), (258, 214)], BLUE, sw=1.4)
    label(264, 205, "`λ*`", color=BLUE)

    # accept and defer branches
    arrow([(288, 246), (304, 246)], GREY, head=False)
    arrow([(304, 246), (304, 228), (332, 228)], GREEN)
    arrow([(304, 246), (304, 272), (336, 272)], VERM)
    out.append(f'<circle cx="348" cy="228" r="14" fill="{GREEN}"/><path d="M341,228 L346,234 L356,221" fill="none" '
               'stroke="#FFFFFF" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>')
    icons.append((334, 214, 362, 242, "accept icon"))
    label(374, 225, "accept", bold=True, color=GREEN_T)
    label(374, 240, "error rate ≤ `α`")
    b = person(350, 272, VERM)
    out.append('<path d="M359,281 L367,273" stroke="#333333" stroke-width="2" stroke-linecap="round"/>')
    icons.append((b[0], b[1], 368, max(b[3], 282), "defer icon"))
    label(374, 270, "defer", bold=True, color=VERM_T)
    label(374, 285, "human transcriber")
    x = label(236, 306, "× non-Chinese: refuse", color=VERM_T)

    # shift monitor
    out.append('<g transform="translate(150,306)">'
               '<path d="M0,40 A30,30 0 0 1 60,40" fill="none" stroke="#DDDDDD" stroke-width="7"/>'
               f'<path d="M51.21,18.79 A30,30 0 0 1 60,40" fill="none" stroke="{AMBER}" stroke-width="7"/>'
               '<line x1="30" y1="40" x2="45" y2="25" stroke="#333333" stroke-width="2.2" stroke-linecap="round"/>'
               '<circle cx="30" cy="40" r="3.2" fill="#333333"/></g>')
    icons.append((146.5, 312.5, 213.5, 346, "gauge"))
    arrow([(180, 291), (180, 310)], AMBER_S, sw=1.2)
    x = label(222, 327, "KS shift monitor", FT, bold=True, color=AMBER_T)
    label(222, 343, "deployment vs. calibration scores")
    label(222, 359, "warning: recalibrate on the new condition")
    arrow([(round(x + 7), 322), (496, 322), (496, 180)], AMBER_S, dash="4,3", sw=1.2)


def check():
    problems = []
    pad = 1.0
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            if a[0] < b[2] + pad and b[0] < a[2] + pad and a[1] < b[3] + pad and b[1] < a[3] + pad:
                problems.append(f"labels overlap: {a[4]!r} / {b[4]!r}")
        for ic in icons:
            if a[0] < ic[2] + pad and ic[0] < a[2] + pad and a[1] < ic[3] + pad and ic[1] < a[3] + pad:
                problems.append(f"label {a[4]!r} touches the {ic[4]}")
        if a[2] > W - 4 or a[0] < 4:
            problems.append(f"label {a[4]!r} leaves the figure")
    for xa, ya, xb, yb, _ in segments:
        dx, dy = abs(xb - xa), abs(yb - ya)
        if not (dx == 0 or dy == 0 or abs(dx - dy) < 1e-9):
            problems.append(f"arrow shaft at an arbitrary angle: ({xa},{ya})-({xb},{yb})")
        for lb in labels:   # an axis-aligned segment against a box, with 2 units of clearance
            x0, x1, y0, y1 = min(xa, xb), max(xa, xb), min(ya, yb), max(ya, yb)
            if x0 < lb[2] + 2 and lb[0] - 2 < x1 and y0 < lb[3] + 2 and lb[1] - 2 < y1:
                problems.append(f"arrow ({xa},{ya})-({xb},{yb}) crosses label {lb[4]!r}")
    return problems


def main():
    build()
    problems = check()
    colors = sorted({s[4] for s in segments})
    defs = "".join(f'<marker id="{marker_id(c)}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
                   f'markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
                   for c in colors)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="3.5in" height="{H / W * 3.5:.2f}in" '
           f'viewBox="0 0 {W} {H}" font-family="Arial, Helvetica, sans-serif" font-size="{FS}" fill="{INK}">\n'
           f'<!-- generated by analysis/fig1_schematic.py; one unit = 0.5 pt -->\n<defs>{defs}</defs>\n'
           + "\n".join(out) + "\n</svg>\n")
    SVG.write_text(svg)
    if problems:
        print("\n".join(problems))
        raise SystemExit(f"{len(problems)} layout problems; the PDF was not written")
    subprocess.run(["inkscape", str(SVG), "--export-type=pdf", f"--export-filename={PDF}"], check=True,
                   capture_output=True)
    print(f"wrote {PDF.name} (0 layout problems; {len(labels)} labels, {len(segments)} arrow segments, "
          f"arrowhead colors {', '.join(colors)})")


if __name__ == "__main__":
    sys.exit(main())
