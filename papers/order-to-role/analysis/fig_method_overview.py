#!/usr/bin/env python
"""Method overview figure, two design concepts (schematic, no data).

Concept A (double column): three panels read left to right. (a) one sentence forks into two questions,
with the next-token preference shown as two short bars; (b) residual-state lattices of a source and a base
sentence, with one state copied at layer l; (c) the working and failing runs as lattices aligned from the
end of the question, with three alternative intervention sites and the generated token kept apart from the
answer position.

Concept B (single column): one composition built on the failing prompt. Each token carries a vertical
residual line; the transplant and the three patching sites are marked on those lines.

Drawn in physical units (1 data unit = 0.01 in) so that text and line weights are exact at print size.

    python papers/order-to-role/analysis/fig_method_overview.py --concept A --out papers/order-to-role/results/figures
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch  # noqa: E402

# palette and typography of build_results.py / fig_otr18_compass.py
INK, TEAL, MUTED, LIGHT, ORANGE, GRID = "#1F2430", "#0F766E", "#7A808C", "#B9B4AA", "#C2551F", "#ECE8E0"
SHARE = "#D9D4C9"  # the neutral reference fill of fig10 ("whole state")
plt.rcParams.update({"svg.fonttype": "path", "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
FS, FS_S, FS_T = 7.0, 6.2, 7.6  # body, small, panel title (pt, at print size)
PT = 100 / 72  # data units per point


class Canvas:
    def __init__(self, w_in, h_in):
        self.fig = plt.figure(figsize=(w_in, h_in))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w_in * 100)
        self.ax.set_ylim(0, h_in * 100)
        self.ax.axis("off")
        self.r = self.fig.canvas.get_renderer()

    def width(self, s, size=FS, weight="normal"):
        t = self.ax.text(0, 0, s, fontsize=size, weight=weight)
        bb = t.get_window_extent(self.r)
        t.remove()
        return bb.width / self.fig.dpi * 100

    def text(self, x, y, s, size=FS, color=INK, ha="left", va="baseline", weight="normal", **kw):
        return self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, weight=weight, **kw)

    def line(self, xs, ys, color=LIGHT, lw=0.5, **kw):
        self.ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="butt", **kw)

    def arrow(self, p1, p2, color=INK, lw=0.6, rad=0.0, ms=5):
        self.ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                          shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))

    def dot(self, x, y, r=2.3, fc="white", ec=LIGHT, lw=0.5, z=3):
        self.ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z))

    def title(self, x, y, s):
        self.text(x, y, s, size=FS_T, weight="bold")

    def save(self, out, stem):
        os.makedirs(out, exist_ok=True)
        for ext in ("pdf", "svg"):
            self.fig.savefig(os.path.join(out, f"{stem}.{ext}"))
        self.fig.savefig(os.path.join(out, f"{stem}.png"), dpi=600)
        print(f"wrote {stem}.pdf/.svg/.png")


def words_x(c, x0, words, gap=4.5, size=FS):
    """Left-to-right word centres for plain text set with a fixed gap; returns centres and right edge."""
    xs, x = [], x0
    for w in words:
        wd = c.width(w, size)
        xs.append(x + wd / 2)
        x += wd + gap
    return xs, x - gap


def words_right(c, x_last, words, gap=4.0, size=FS_S):
    """Word centres aligned from the end: the last word is centred on x_last."""
    xs, x = [], x_last
    for k in range(len(words) - 1, -1, -1):
        xs.append(x)
        if k:
            x -= c.width(words[k], size) / 2 + gap + c.width(words[k - 1], size) / 2
    return xs[::-1]


def lattice(c, xs, y0, n, dy, fill=None, ring=None):
    """Residual states: one column of n dots per token; fill / ring: {(col, layer): colour}."""
    for i, x in enumerate(xs):
        c.line([x, x], [y0, y0 + (n - 1) * dy], color=GRID, lw=0.6)
        for k in range(n):
            fc = (fill or {}).get((i, k), (fill or {}).get((i, None), "white"))
            ec = (ring or {}).get((i, k), LIGHT if fc == "white" else fc)
            c.dot(x, y0 + k * dy, fc=fc, ec=ec, lw=0.6 if ec in (TEAL, ORANGE) else 0.45)


def bars(c, x, y, vals, cols, h=3.4, scale=1.0, labels=("Daniel", "Frank")):
    """Next-token preference: two short horizontal bars (relative logits), labelled at the left."""
    for j, (v, col, lab) in enumerate(zip(vals, cols, labels)):
        yy = y - j * (h + 2.2)
        c.text(x - 2, yy, lab, size=FS_S, color=col if col != SHARE else MUTED, ha="right", va="center")
        c.ax.add_patch(plt.Rectangle((x, yy - h / 2), v * scale, h, fc=col, ec="none"))


# ------------------------------------------------------------------------------------------------ concept A
def concept_a(out):
    W, H = 6.30, 1.55
    c = Canvas(W, H)
    top = H * 100 - 8
    PA, PB, PC = 0, 198, 440  # left edges of the three panels (0.01 in)

    # (a) same sentence, different retrieval -------------------------------------------------------------
    c.title(PA, top, "a  One sentence, two questions")
    ys = 118
    sent_w = c.width("Daniel watched Frank.")
    c.text(PA, ys, "Daniel watched Frank.")
    c.line([PA, PA + sent_w], [ys - 4.5, ys - 4.5], color=SHARE, lw=2.4)
    c.text(PA + sent_w + 5, ys, "identical states", size=FS_S, color=MUTED)
    rows = [("Who was the watching done by?", 84, (16, 5)), ("Who was someone watched by?", 50, (6, 15))]
    qx = PA + 12
    for q, y, (vd, vf) in rows:
        c.line([PA + 3, PA + 3, qx - 3], [ys - 9, y + 2.2, y + 2.2], color=LIGHT, lw=0.5)
        c.text(qx, y, q, size=FS_S)
        win, col = ("Daniel", TEAL) if vd > vf else ("Frank", ORANGE)
        c.text(qx + c.width(q, FS_S) + 6, y, win, size=FS_S, color=col, weight="bold")

    # (b) name-state transplant ----------------------------------------------------------------------------
    c.title(PB, top, "b  Name-state transplant")
    n, dy, yl = 5, 13, 48
    src = ["Leon", "watched", "Mira."]
    base = ["Daniel", "watched", "Frank.", "…", "Answer:"]
    sxs, s_end = words_x(c, PB + 12, src, gap=3.4, size=FS_S)
    bxs, b_end = words_x(c, s_end + 11, base, gap=3.4, size=FS_S)
    L = 2
    yL = yl + L * dy
    c.line([PB + 7, b_end + 2], [yL, yL], color=MUTED, lw=0.4, ls=(0, (1.2, 1.6)))
    c.text(PB + 5, yL, r"$\ell$", size=FS, color=MUTED, ha="right", va="center")
    lattice(c, sxs, yl, n, dy, fill={(0, L): TEAL})
    lattice(c, bxs, yl, n, dy, ring={(0, L): TEAL})
    for ws, xs in ((src, sxs), (base, bxs)):
        for w, x in zip(ws, xs):
            c.text(x, yl - 13, w, size=FS_S, ha="center")
    c.text((sxs[0] + sxs[-1]) / 2, yl - 25, "source", size=FS_S, color=MUTED, ha="center")
    c.text((bxs[0] + bxs[-1]) / 2, yl - 25, "base", size=FS_S, color=MUTED, ha="center")
    c.arrow((sxs[0] + 1.5, yL + 2.6), (bxs[0] - 1.5, yL + 2.6), color=TEAL, lw=0.8, rad=-0.38, ms=5)
    c.text(bxs[-1] + 3, yl + (n - 1) * dy + 10, r"$\Delta$ preference for Daniel", size=FS_S, ha="right")
    c.line([bxs[-1], bxs[-1]], [yl + (n - 1) * dy + 3.2, yl + (n - 1) * dy + 7.5], color=INK, lw=0.5)

    # (c) question-dependent retrieval ---------------------------------------------------------------------
    c.title(PC, top, "c  Patching the failing run")
    wq = ["the", "watching", "done", "by", "?", "Answer:"]
    fq = ["someone", "watched", "by", "?", "Answer:"]
    xr = W * 100 - 52
    n, dy = 5, 8.5
    wxs = words_right(c, xr, wq)
    fxs = words_right(c, xr, fq)
    yw, yf = 90, 20
    lattice(c, wxs, yw, n, dy)
    lattice(c, fxs, yf, n, dy)
    for w, x in zip(wq, wxs):
        c.text(x, yw + (n - 1) * dy + 6, w, size=FS_S, ha="center")
    for w, x in zip(fq, fxs):
        c.text(x, yf - 12, w, size=FS_S, ha="center")
    # generated token, kept apart from the answer position
    gx = xr + 16
    c.text(gx, yw + (n - 1) * dy, "Daniel", size=FS_S, color=TEAL, ha="left", va="center", weight="bold")
    c.text(gx, yw + (n - 1) * dy - 9, "working", size=FS_S, color=MUTED, ha="left", va="center")
    c.text(gx, yf + (n - 1) * dy, "Frank", size=FS_S, color=ORANGE, ha="left", va="center", weight="bold")
    c.text(gx, yf + (n - 1) * dy - 9, "failing", size=FS_S, color=MUTED, ha="left", va="center")
    # alternative sites: copy the working state into the same failing state
    i_w, i_f = wq.index("by"), fq.index("by")
    for xw, xf, k, lab in ((wxs[i_w], fxs[i_f], 1, "i"), (xr, xr, 3, "ii")):
        c.dot(xw, yw + k * dy, fc=TEAL, ec=TEAL)
        c.dot(xf, yf + k * dy, fc="white", ec=TEAL, lw=0.8)
        c.arrow((xw, yw + k * dy - 3.0), (xf, yf + k * dy + 3.0), color=TEAL, lw=0.6, ms=4.5)
        c.text(xw - 3.5, (yw + yf) / 2 + k * dy + 2, lab, size=FS_S, color=TEAL, ha="right", style="italic")
    # iii: head outputs written into the answer position (short incoming strokes)
    ky = yf + 2 * dy
    for dyy in (3.2, 0, -3.2):
        c.line([xr + 10.5, xr + 3.0], [ky + dyy, ky], color=TEAL, lw=0.55)
    c.dot(xr, ky, fc="white", ec=TEAL, lw=0.8)
    c.text(xr + 6.5, ky - 7.5, "iii", size=FS_S, color=TEAL, ha="center", va="center", style="italic")
    c.save(out, "fig_method_overview_A")


# ------------------------------------------------------------------------------------------------ concept B
def concept_b(out):
    W, H = 3.03, 1.74
    c = Canvas(W, H)
    words = ["Daniel", "watched", "Frank.", "Who", "was", "someone", "watched", "by?", "Answer:"]
    gap = 3.6
    while True:
        xs, x_end = words_x(c, 4, words, gap=gap, size=FS_S)
        if x_end <= W * 100 - 4 or gap < 1.6:
            break
        gap -= 0.2
    yb = 22                      # baseline of the failing prompt
    y0, y1 = 34, 112             # residual lines
    nl = 7
    layers = [y0 + k * (y1 - y0) / (nl - 1) for k in range(nl)]
    for y in layers:
        c.line([xs[0] - 4, xs[-1] + 4], [y, y], color=GRID, lw=0.35)
    for i, (w, x) in enumerate(zip(words, xs)):
        shared = i < 3
        c.text(x, yb, w, size=FS_S, ha="center")
        c.line([x, x], [y0 - 3, y1], color=SHARE if shared else LIGHT, lw=2.2 if shared else 0.7)
    c.text(xs[0] - 4, yb - 12, "identical under both questions", size=FS_S, color=MUTED, ha="left")
    # generated token, after the answer position
    c.text(x_end - c.width("Frank", FS_S, "bold"), yb - 12, "next token ", size=FS_S, color=MUTED, ha="right")
    c.text(x_end, yb - 12, "Frank", size=FS_S, color=ORANGE, weight="bold", ha="right")
    # transplant: a state from another sentence written into Daniel's residual line at layer l
    L = 3
    yL = layers[L]
    ys = 140
    c.text(xs[0] - 4, ys, "Leon watched Mira.", size=FS_S, color=MUTED)
    lx = xs[0] - 4 + c.width("Leon", FS_S) / 2
    c.line([lx, lx], [ys - 4, ys - 26], color=LIGHT, lw=0.7)
    c.dot(lx, ys - 18, r=2.2, fc=TEAL, ec=TEAL)
    c.arrow((lx + 1.8, ys - 20), (xs[0] + 1.8, yL + 2.0), color=TEAL, lw=0.8, rad=-0.3, ms=4.5)
    c.dot(xs[0], yL, r=2.2, fc="white", ec=TEAL, lw=0.9)
    c.text(xs[0] + 4.0, yL - 1.0, r"$\ell$", size=FS_S, color=TEAL, va="center")
    # working question above the failing one, aligned from the end
    wq = ["the", "watching", "done", "by?", "Answer:"]
    wxs = words_right(c, xs[-1], wq, gap=gap)
    for w, x in zip(wq, wxs):
        c.text(x, ys, w, size=FS_S, color=TEAL, ha="center")
    c.text(wxs[0] - c.width("the", FS_S) / 2 - 3, ys, "…", size=FS_S, color=TEAL, ha="right")
    c.text(x_end - c.width("Daniel", FS_S, "bold"), ys + 12, "next token ", size=FS_S, color=MUTED, ha="right")
    c.text(x_end, ys + 12, "Daniel", size=FS_S, color=TEAL, weight="bold", ha="right")
    # alternative sites: (i) a question-token state, (ii) the answer-position state, (iii) head outputs there
    for xw, xf, k, lab in ((wxs[3], xs[7], 2, "i"), (wxs[4], xs[8], 5, "ii")):
        c.line([xw, xf], [ys - 5, layers[k] + 2.6], color=TEAL, lw=0.55, ls=(0, (2.0, 1.4)))
        c.dot(xf, layers[k], r=2.2, fc="white", ec=TEAL, lw=0.9)
        c.text(xf - 4.5, layers[k] - 0.3, lab, size=FS_S, color=TEAL, ha="right", va="center", style="italic")
    hy = layers[4]
    for dyy in (3.4, 0, -3.4):
        c.line([xs[8] + 12, xs[8] + 3.0], [hy + dyy, hy], color=TEAL, lw=0.55)
    c.dot(xs[8], hy, r=2.2, fc="white", ec=TEAL, lw=0.9)
    c.text(xs[8] + 14, hy, "iii", size=FS_S, color=TEAL, va="center", style="italic")
    c.save(out, "fig_method_overview_B")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--concept", choices=["A", "B", "both"], default="both")
    ap.add_argument("--out", default="papers/order-to-role/results/figures")
    a = ap.parse_args()
    if a.concept in ("A", "both"):
        concept_a(a.out)
    if a.concept in ("B", "both"):
        concept_b(a.out)


if __name__ == "__main__":
    main()
