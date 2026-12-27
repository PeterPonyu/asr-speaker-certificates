"""Shared figure style: Arial, IEEE column widths, colour-blind-safe palette."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = 3.5      # IEEE single column (in)
DCOL = 7.16    # IEEE double column (in)

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "lines.linewidth": 1.3,
    "lines.markersize": 4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "mathtext.fontset": "custom",   # mathematics in Arial too, no DejaVu fallback
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial",  # the bundled Arial Italic lacks glyphs needed for subsetting
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
})

# Okabe-Ito
C = {"paraformer": "#0072B2", "sensevoice": "#D55E00", "belle": "#009E73",
     "whisper": "#CC79A7", "grey": "#7F7F7F", "black": "#000000",
     "utt": "#E69F00", "spk": "#0072B2", "hb": "#56B4E9", "eb": "#E69F00",
     "wsr": "#009E73", "union": "#000000", "plugin": "#D55E00"}
LABEL = {"paraformer": "Paraformer", "sensevoice": "SenseVoice",
         "belle": "Belle-whisper", "whisper": "Whisper"}
MARK = {"paraformer": "o", "sensevoice": "s", "belle": "^", "whisper": "D"}


def panel_label(ax, letter, x=-0.16, y=1.06):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
            va="bottom", ha="left")
