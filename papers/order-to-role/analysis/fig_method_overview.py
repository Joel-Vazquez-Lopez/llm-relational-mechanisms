#!/usr/bin/env python
"""Method overview figure (Figure 1 of Methods): the phenomenon, the name-state transplant and patching.

Schematic only, no data. Single ACL column (3.03 in). Panel (a) can be dropped with --no-panel-a for a
shorter version (course report).

    python papers/order-to-role/analysis/fig_method_overview.py --out papers/order-to-role/results/figures
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

# same palette as build_results.py
INK, TEAL, MUTED, LIGHT, ORANGE, GRID = "#1F2430", "#0F766E", "#7A808C", "#B9B4AA", "#C2551F", "#ECE8E0"
TEAL_BG, ORANGE_BG, BOX_BG = "#E3F1EE", "#F7E6DC", "#F6F4EF"
FS = 5.6
plt.rcParams.update({"svg.fonttype": "path", "font.family": "DejaVu Sans", "pdf.fonttype": 42})


def box(ax, x, y, w, h, title, sub=None, fc=BOX_BG, ec=LIGHT, tc=INK, sc=MUTED, bold=False, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=0.6))
    tx = x + w / 2 if ha == "center" else x + 1.6
    if sub:
        ax.text(tx, y + h * 0.64, title, ha=ha, va="center", fontsize=FS, color=tc, weight="bold" if bold else "normal")
        ax.text(tx, y + h * 0.28, sub, ha=ha, va="center", fontsize=FS - 0.8, color=sc)
    else:
        ax.text(tx, y + h / 2, title, ha=ha, va="center", fontsize=FS, color=tc, weight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, color=INK, lw=0.7):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=5, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0))


def label(ax, x, y, s, size=FS, color=INK, bold=True):
    ax.text(x, y, s, ha="left", va="center", fontsize=size, color=color, weight="bold" if bold else "normal")


def panel_a(ax, y0):
    label(ax, 0, y0 + 25, "(a) Same sentence, different question")
    box(ax, 0, y0, 24, 21, "Daniel watched\nFrank.", sub="same sentence\nstates")
    box(ax, 29, y0 + 12, 51, 9, "Who was the watching done by?", fc="white")
    box(ax, 29, y0, 51, 9, "Who was someone watched by?", fc="white")
    box(ax, 85, y0 + 12, 15, 9, "Daniel", fc=TEAL_BG, ec=TEAL, tc=TEAL, bold=True)
    box(ax, 85, y0, 15, 9, "Frank", fc=ORANGE_BG, ec=ORANGE, tc=ORANGE, bold=True)
    for yy in (y0 + 16.5, y0 + 4.5):
        arrow(ax, 24.5, yy, 28.5, yy, color=MUTED)
        arrow(ax, 80.5, yy, 84.5, yy, color=MUTED)


def panel_b(ax, y0):
    label(ax, 0, y0 + 17, "(b) Name-state transplant")
    box(ax, 0, y0, 30, 13, "Leon watched Mira.", sub="copy one name state")
    box(ax, 35, y0, 34, 13, "Daniel watched Frank.", sub="into one name position")
    box(ax, 74, y0, 26, 13, "Answer shift", sub="role, order, function")
    arrow(ax, 30.5, y0 + 6.5, 34.5, y0 + 6.5)
    arrow(ax, 69.5, y0 + 6.5, 73.5, y0 + 6.5)


def panel_c(ax, y0):
    label(ax, 0, y0 + 30, "(c) Patching from the working into the failing run")
    box(ax, 0, y0 + 19, 64, 8, "Working: … the watching done by? → Daniel", fc=TEAL_BG, ec=TEAL, tc=TEAL, ha="left")
    box(ax, 0, y0, 64, 8, "Failing: … someone watched by? → Frank", fc=ORANGE_BG, ec=ORANGE, tc=ORANGE, ha="left")
    for x, s in ((32, "question\ntokens"), (58, "answer\nposition")):
        arrow(ax, x, y0 + 18.5, x, y0 + 8.5)
        ax.text(x - 1.2, y0 + 13.5, s, ha="right", va="center", fontsize=FS - 0.8, color=MUTED, linespacing=1.05)
    ax.text(68, y0 + 19.5, "Top 20 heads at the\nanswer position:", ha="left", va="center", fontsize=FS - 0.8,
            color=INK, linespacing=1.15)
    ax.text(68, y0 + 8.5, "patch them, remove\nthem, or keep only\nthem (vs. random)", ha="left", va="center",
            fontsize=FS - 0.8, color=MUTED, linespacing=1.15)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="papers/order-to-role/results/figures")
    ap.add_argument("--no-panel-a", action="store_true")
    a = ap.parse_args()
    top = 0 if a.no_panel_a else 31
    H = 33 + 22 + top
    fig = plt.figure(figsize=(3.03, 3.03 * H / 100))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.98])
    ax.set_xlim(0, 100)
    ax.set_ylim(-1, H)
    ax.axis("off")
    panel_c(ax, 0)
    panel_b(ax, 35)
    if not a.no_panel_a:
        panel_a(ax, 57)
    os.makedirs(a.out, exist_ok=True)
    stem = "fig_method_overview" + ("_compact" if a.no_panel_a else "")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(a.out, f"{stem}.{ext}"), dpi=300 if ext == "png" else None)
    print(f"wrote {stem}.pdf/.svg/.png")


if __name__ == "__main__":
    main()
