"""Shared publication style for Paper II (Order-to-Role) figures.

The visual identity follows the approved method overview figure (fig_method_overview.py): serif type
matching the ACL manuscript (Times-metric Liberation Serif, STIX fallback and maths), a restrained palette,
white backgrounds, thin axes and subtle grids. Figures are drawn at their printed size.

Semantic colour assignments (the same in every figure):
  BLUE        thematic role; the agent / the correct name; working question; frozen heads; claims that pass
  VERMILION   the patient / the wrong name; failing question; "by"; claims that fail
  CHARCOAL    mention order / focus; answer-position patch; other reference conditions
  GREY        grammatical function; random heads; baselines and references
Agent and patient are names, not outcomes: where a figure plots attention or answers by role (not by
correctness), the agent is blue with filled circles and the patient charcoal with open squares, so that
the patient is never coded as "wrong" (it is the correct answer to a patient question).
Blue and vermilion have almost the same luminance (L* 49 and 46), so every blue/vermilion contrast is also
carried by marker shape or line style; figures therefore read in greyscale and under common colour-vision
deficiencies.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, VERMILION, GREY, LIGHT_BLUE, CHARCOAL = "#4477AA", "#BB4433", "#999999", "#DCE5F0", "#222222"
LIGHT_RED = "#F6DFDA"
GREEN = "#228833"          # fourth categorical hue (Tol bright), used only for the object cleft
MID = "#555555"            # charcoal for data lines (slightly lighter than text)
PALE = "#CCCCCC"           # reference bars and range lines
AXIS, GRIDC, TEXT2 = "#6E6E6E", "#E6E6E6", "#444444"

COL_W, TEXT_W = 3.03, 6.30   # ACL column and text width (inches)
FS, FS_S, FS_T = 7.0, 6.5, 7.2
LW_PRIMARY, LW_SECONDARY, LW_REF = 1.5, 1.0, 0.6   # main result, comparison curves, reference lines
CI_ALPHA = 0.22

MODELS = ["Gemma", "Qwen3.8", "phi-4", "OLMo", "Granite", "Llama 70B", "Qwen2.5 72B"]

RC = {
    "font.family": "serif", "font.serif": ["Liberation Serif", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": FS, "axes.titlesize": FS_T, "axes.labelsize": FS,
    "xtick.labelsize": FS_S, "ytick.labelsize": FS_S, "legend.fontsize": FS_S,
    "axes.linewidth": 0.5, "axes.edgecolor": AXIS, "axes.labelcolor": CHARCOAL,
    "xtick.color": AXIS, "ytick.color": AXIS, "xtick.labelcolor": CHARCOAL, "ytick.labelcolor": CHARCOAL,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.0, "ytick.major.size": 2.0,
    "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "axes.labelpad": 2.5, "axes.titlepad": 4.0,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": GRIDC, "grid.linewidth": 0.45,
    "lines.linewidth": 1.1, "lines.solid_capstyle": "butt", "patch.linewidth": 0,
    "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2,
    "legend.columnspacing": 1.0, "legend.labelspacing": 0.3,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "svg.fonttype": "none",
}


def apply():
    plt.rcParams.update(RC)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRIDC, lw=0.45, zorder=0)
    ax.set_axisbelow(True)


def title(ax, s, loc="left"):
    """Panel heading: bold (Liberation Serif has no semibold), slightly smaller than body bold would be."""
    ax.set_title(s, loc=loc, fontsize=FS_T, color=CHARCOAL, fontweight="bold")


def label_panel(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=FS_T, color=CHARCOAL, ha="right", va="bottom")


def note(ax, x, y, s, ha="left", va="center", color=TEXT2, transform=None, size=None):
    ax.text(x, y, s, ha=ha, va=va, color=color, fontsize=size or FS_S, transform=transform or ax.transAxes)


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, f"{name}.pdf"))
    fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=300)
    plt.close(fig)
