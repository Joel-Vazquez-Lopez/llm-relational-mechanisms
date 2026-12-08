#!/usr/bin/env python
"""Method overview figure: the phenomenon, the name-state transplant and patching, drawn on token rows.

Schematic only, no data. Single ACL column (3.03 in). --no-panel-a drops panel (a) for a shorter version.

    python papers/order-to-role/analysis/fig_method_overview.py --out papers/order-to-role/results/figures
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

# palette of build_results.py
INK, TEAL, MUTED, LIGHT, ORANGE, GRID = "#1F2430", "#0F766E", "#7A808C", "#B9B4AA", "#C2551F", "#ECE8E0"
TEAL_BG, ORANGE_BG, SHARED = "#E3F1EE", "#F7E6DC", "#ECE8E0"
FS = 5.4
CH, PAD, GAP, ROW = 1.42, 1.5, 0.5, 4.6  # unit width per character, cell padding, gap, row height
plt.rcParams.update({"svg.fonttype": "path", "font.family": "DejaVu Sans", "pdf.fonttype": 42})


def width(tok):
    return CH * len(tok) + PAD


def row(ax, x, y, tokens, fills=None, colors=None, bold=()):
    """Draw tokens as square cells left to right; return {index: (x_left, x_right)}."""
    pos = {}
    for i, t in enumerate(tokens):
        w = width(t)
        fc = (fills or {}).get(i, "white")
        ec = (colors or {}).get(i, LIGHT)
        ax.add_patch(Rectangle((x, y), w, ROW, fc=fc, ec=ec, lw=0.5))
        ax.text(x + w / 2, y + ROW / 2, t, ha="center", va="center", fontsize=FS,
                color=ec if ec != LIGHT else INK, weight="bold" if i in bold else "normal")
        pos[i] = (x, x + w)
        x += w + GAP
    return pos


def arrow(ax, p1, p2, color=INK, lw=0.6, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=4.5, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def title(ax, y, s):
    ax.text(0, y, s, ha="left", va="center", fontsize=FS + 0.6, color=INK, weight="bold")


def note(ax, x, y, s, color=MUTED, ha="left", size=None):
    ax.text(x, y, s, ha=ha, va="center", fontsize=size or FS - 0.4, color=color, linespacing=1.1)


SENT = ["Daniel", "watched", "Frank", "."]


def panel_a(ax, y0):
    title(ax, y0 + 17.5, "(a) Same sentence, different question")
    shared = {i: SHARED for i in range(4)}
    work = SENT + ["Who", "was", "the", "watching", "done", "by", "?"]
    fail = SENT + ["Who", "was", "someone", "watched", "by", "?"]
    pw = row(ax, 0, y0 + 7, work, fills=shared)
    pf = row(ax, 0, y0, fail, fills=shared)
    ax_ = 100 - width("Daniel")
    row(ax, ax_, y0 + 7, ["Daniel"], fills={0: TEAL_BG}, colors={0: TEAL}, bold=(0,))
    row(ax, ax_, y0, ["Frank "], fills={0: ORANGE_BG}, colors={0: ORANGE}, bold=(0,))
    for p, yy in ((pw, y0 + 7), (pf, y0)):
        arrow(ax, (p[max(p)][1] + 0.6, yy + ROW / 2), (ax_ - 0.6, yy + ROW / 2), color=MUTED, lw=0.5)
    x1 = pw[3][1]
    ax.plot([0, 0, x1, x1], [y0 + 12.4, y0 + 13.2, y0 + 13.2, y0 + 12.4], color=MUTED, lw=0.5)
    note(ax, x1 / 2, y0 + 14.6, "identical states", ha="center")
    note(ax, pw[4][0], y0 + 14.6, "only the question differs")


def panel_b(ax, y0):
    title(ax, y0 + 17.5, "(b) Name-state transplant")
    src = row(ax, 0, y0 + 9, ["Leon", "watched", "Mira", "."], fills={0: SHARED})
    base = row(ax, 0, y0, SENT + ["Who", "…", "?"], fills={0: SHARED})
    note(ax, src[3][1] + 1.5, y0 + 9 + ROW / 2, "source sentence (other names, same verb)")
    xs = (src[0][0] + src[0][1]) / 2
    xb = (base[0][0] + base[0][1]) / 2
    arrow(ax, (xs, y0 + 9 - 0.2), (xb, y0 + ROW + 0.2), color=TEAL, lw=0.8)
    note(ax, xs + 3.0, y0 + 6.8, "copy one name's state at layer $\\ell$", color=TEAL)
    end = base[max(base)][1]
    arrow(ax, (end + 0.6, y0 + ROW / 2), (end + 5.0, y0 + ROW / 2), color=MUTED, lw=0.5)
    note(ax, end + 6.0, y0 + ROW / 2, "answer shift, regressed on\nrole, order and function")


def stack(ax, x, y, n=5, w=3.4, h=1.7):
    """A small column of layer cells above a token; returns the y-centres."""
    ys = []
    for k in range(n):
        ax.add_patch(Rectangle((x - w / 2, y + k * h), w, h, fc="white", ec=LIGHT, lw=0.4))
        ys.append(y + k * h + h / 2)
    return ys


def panel_c(ax, y0):
    title(ax, y0 + 28.5, "(c) Patching from the working into the failing run")
    wq = ["…", "Who", "was", "the", "watching", "done", "by", "?", "Answer:"]
    fq = ["…", "Who", "was", "someone", "watched", "by", "?", "Answer:"]
    yw = y0 + 21
    pw = row(ax, 0, yw, wq)
    pf = row(ax, 0, y0, fq)
    ow = row(ax, pw[8][1] + 3.0, yw, ["Daniel"], fills={0: TEAL_BG}, colors={0: TEAL}, bold=(0,))
    of = row(ax, pf[7][1] + 3.0, y0, ["Frank"], fills={0: ORANGE_BG}, colors={0: ORANGE}, bold=(0,))
    arrow(ax, (pw[8][1] + 0.4, yw + ROW / 2), (ow[0][0] - 0.4, yw + ROW / 2), color=MUTED, lw=0.5)
    arrow(ax, (pf[7][1] + 0.4, y0 + ROW / 2), (of[0][0] - 0.4, y0 + ROW / 2), color=MUTED, lw=0.5)
    note(ax, ow[0][1] + 1.5, yw + ROW / 2, "working", color=TEAL)
    note(ax, of[0][1] + 1.5, y0 + ROW / 2, "failing", color=ORANGE)
    # residual-stream columns above two positions of the failing run: "by" and the answer position
    xby = (pf[5][0] + pf[5][1]) / 2
    xans = (pf[7][0] + pf[7][1]) / 2
    yb = stack(ax, xby, y0 + ROW + 1.0)
    ya = stack(ax, xans, y0 + ROW + 1.0)
    wby = (pw[6][0] + pw[6][1]) / 2
    wans = (pw[8][0] + pw[8][1]) / 2
    arrow(ax, (wby, yw - 0.2), (xby, yb[1] + 0.2), color=INK, lw=0.6)
    arrow(ax, (wans, yw - 0.2), (xans + 0.4, ya[3] + 0.2), color=INK, lw=0.6)
    note(ax, xby - 2.4, yb[1], "question token", ha="right")
    note(ax, xans + 2.6, ya[4] + 0.9, "answer position, by layer")
    # attention heads at the answer position
    hx = xans + 6.0
    for k, dy in enumerate((-0.6, 0, 0.6)):
        ax.add_patch(plt.Circle((hx + k * 1.4, ya[2] + dy), 0.55, fc=TEAL, ec="none"))
    arrow(ax, (hx - 0.8, ya[2]), (xans + 1.9, ya[2]), color=TEAL, lw=0.5)
    note(ax, hx + 4.0, ya[2] - 0.2, "top 20 heads: patch, remove\nor keep only (vs. random)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="papers/order-to-role/results/figures")
    ap.add_argument("--no-panel-a", action="store_true")
    a = ap.parse_args()
    top = 0 if a.no_panel_a else 21
    H = 31 + 21 + top
    fig = plt.figure(figsize=(3.03, 3.03 * H / 100))
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, H)
    ax.set_aspect("equal")
    ax.axis("off")
    panel_c(ax, 0)
    panel_b(ax, 32)
    if not a.no_panel_a:
        panel_a(ax, 53)
    os.makedirs(a.out, exist_ok=True)
    stem = "fig_method_overview" + ("_compact" if a.no_panel_a else "")
    for ext in ("pdf", "svg", "png"):
        fig.savefig(os.path.join(a.out, f"{stem}.{ext}"), dpi=300 if ext == "png" else None)
    print(f"wrote {stem}.pdf/.svg/.png")


if __name__ == "__main__":
    main()
