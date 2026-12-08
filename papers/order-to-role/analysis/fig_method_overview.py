#!/usr/bin/env python
"""Method overview figure (schematic, no data): vector reconstruction of the approved reference design.

(a) Same sentence, different retrieval: identical sentence states, two questions, two answers (the answers
    illustrate the observed phenomenon, not a guaranteed output of every model).
(b) Name-state transplantation: the state of Leon in the source sentence replaces the state of Daniel in the
    base sentence at layer l; the written word is unchanged. We measure the change in preference for Daniel.
(c) Locating retrieval: three alternative interventions copy a working-run representation into the failing
    run: a question-token state ("by"), the residual state at the answer position (the final prompt
    position, "Answer:"), or selected attention-head outputs at that position.

Dot groups are schematic hidden states, not activation values. Drawn at ACL text width (16 cm) in physical
units (1 data unit = 0.01 in). Exports SVG and PDF with embedded TrueType fonts (selectable text).

    python papers/order-to-role/analysis/fig_method_overview.py --out papers/order-to-role/results/figures
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

BLUE, RED, GREY, LBLUE, TEXT = "#4477AA", "#BB4433", "#999999", "#DCE5F0", "#222222"
LRED, DOT, DOT_DARK, RULE, LABEL_BG = "#F6DFDA", "#CBCBCB", "#7A7A7A", "#9A9A9A", "#EFEFEF"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "pdf.fonttype": 42, "svg.fonttype": "none",
})
T_TITLE, T_SENT, T_WORD, T_LAB, T_SMALL = 8.7, 8.2, 7.2, 7.4, 6.8
W_IN, H_IN = 6.30, 2.14  # ACL \textwidth (16.0 cm) at about 3:1


class Fig:
    def __init__(self):
        self.fig = plt.figure(figsize=(W_IN, H_IN), facecolor="white")
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W_IN * 100)
        self.ax.set_ylim(0, H_IN * 100)
        self.ax.axis("off")
        self.r = self.fig.canvas.get_renderer()

    def w(self, s, size, style="normal", weight="normal"):
        t = self.ax.text(0, 0, s, fontsize=size, style=style, weight=weight)
        wd = t.get_window_extent(self.r).width / self.fig.dpi * 100
        t.remove()
        return wd

    def t(self, x, y, s, size=T_LAB, color=TEXT, ha="left", va="baseline", style="normal", weight="normal"):
        return self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, style=style, weight=weight)

    def line(self, xs, ys, color=RULE, lw=0.6):
        self.ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="butt", solid_joinstyle="miter")

    def arrow(self, pts, color=BLUE, lw=0.8):
        """Polyline arrow through pts, head at the last point."""
        for a, b in zip(pts[:-2], pts[1:-1]):
            self.line([a[0], b[0]], [a[1], b[1]], color=color, lw=lw)
        self.ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=6, color=color, lw=lw,
                                          shrinkA=0, shrinkB=0))

    def state(self, x, y, kind="plain", n=4, color=None):
        """A hidden-state group of n dots centred at (x, y). kind: plain | neutral | blue | red | blue_light | red_light."""
        sp, r = 3.9, 1.35
        x0 = x - sp * (n - 1) / 2
        if kind != "plain":
            edge = {"neutral": GREY, "blue": BLUE, "red": RED, "blue_light": BLUE, "red_light": RED}[kind]
            face = {"neutral": "white", "blue": LBLUE, "red": LRED, "blue_light": "white", "red_light": "white"}[kind]
            wd, ht = sp * (n - 1) + 2 * r + 5.2, 2 * r + 4.6
            self.ax.add_patch(FancyBboxPatch((x - wd / 2, y - ht / 2), wd, ht, boxstyle="round,pad=0,rounding_size=1.8",
                                             fc=face, ec=edge, lw=0.7, zorder=2))
        dot = {"plain": DOT, "neutral": DOT_DARK, "blue": BLUE, "red": RED, "blue_light": "#8FAACB",
               "red_light": "#D99486"}[kind]
        for k in range(n):
            self.ax.add_patch(Circle((x0 + k * sp, y), r, fc=dot, ec="none", zorder=3))
        return 2 * r + 4.6  # box height

    def hl(self, x, y, s="h", size=T_SENT + 0.6):
        self.t(x, y, r"$h_{\ell}$", size, ha="right", va="center")


def centres(f, words, x_last, size, min_step=20.0, gap=3.2):
    """Word centres aligned from the end; neighbouring centres at least min_step apart (room for a state group)."""
    xs, x = [], x_last
    for k in range(len(words) - 1, -1, -1):
        xs.append(x)
        if k:
            step = f.w(words[k], size, "italic") / 2 + gap + f.w(words[k - 1], size, "italic") / 2
            x -= max(step, min_step)
    return xs[::-1]


def centres_left(f, words, x_first, size, min_step=20.0, gap=3.2):
    xs, x = [], x_first
    for k, wd in enumerate(words):
        xs.append(x)
        if k + 1 < len(words):
            step = f.w(wd, size, "italic") / 2 + gap + f.w(words[k + 1], size, "italic") / 2
            x += max(step, min_step)
    return xs


# --------------------------------------------------------------------------------------------- panel (a)
def panel_a(f):
    f.t(0, 196, "(a) Same sentence, different retrieval", T_TITLE - 0.3)
    words = ["Daniel", "watched", "Frank."]
    xs = centres_left(f, words, 50, T_SENT, min_step=36)
    for wd, x in zip(words, xs):
        f.t(x, 172, wd, T_SENT, ha="center", style="italic")
    f.hl(22, 152)
    for i, x in enumerate(xs):
        f.state(x, 152, "neutral" if i in (0, 2) else "plain")
    # identical sentence states
    yb = 135
    lab = "identical sentence states"
    lw_ = f.w(lab, T_SMALL, "italic")
    xc = (xs[0] + xs[-1]) / 2
    x_l, x_r = xs[0] - 18, xs[-1] + 18
    f.ax.add_patch(Rectangle((xc - lw_ / 2 - 3, yb - 4.6), lw_ + 6, 9.2, fc=LABEL_BG, ec="none"))
    f.t(xc, yb, lab, T_SMALL, ha="center", va="center", style="italic")
    for xa, xb in ((x_l, xc - lw_ / 2 - 5), (xc + lw_ / 2 + 5, x_r)):
        f.line([xa, xb], [yb, yb], color=GREY, lw=0.6)
    for x in (x_l, x_r):
        f.line([x, x], [yb - 2.5, yb + 2.5], color=GREY, lw=0.6)
    # the two questions
    xq = (44, 132)
    f.line([xc, xc], [yb - 4.6, 120], color=TEXT, lw=0.7)
    f.line([xq[0], xq[1]], [120, 120], color=TEXT, lw=0.7)
    for x in xq:
        f.line([x, x], [120, 114], color=TEXT, lw=0.7)
    for x, lines, col in ((xq[0], ("Who was the", "watching done by?"), BLUE),
                          (xq[1], ("Who was someone", "watched by?"), RED)):
        f.t(x, 104, lines[0], T_SENT - 0.4, col, ha="center", style="italic")
        f.t(x, 93, lines[1], T_SENT - 0.4, col, ha="center", style="italic")
        f.arrow([(x, 86), (x, 69)], color=col, lw=0.7)
    for x, ans, col, bg in ((xq[0], "Daniel", BLUE, LBLUE), (xq[1], "Frank", RED, LRED)):
        aw = f.w(ans, T_SENT + 0.6, "italic") + 18
        f.ax.add_patch(Rectangle((x - aw / 2, 50), aw, 15, fc=bg, ec="none"))
        f.t(x, 57.5, ans, T_SENT + 0.6, col, ha="center", va="center", style="italic")


# --------------------------------------------------------------------------------------------- panel (b)
def panel_b(f, x0):
    f.t(x0, 196, "(b) Name-state ", T_TITLE - 0.3)
    f.t(x0 + f.w("(b) Name-state ", T_TITLE - 0.3), 196, "transplantation", T_TITLE - 0.3, weight="bold")
    src = ["Mira", "was", "watched", "by", "Leon."]
    base = ["Daniel", "watched", "Frank."]
    xs_s = centres_left(f, src, x0 + 55, T_SENT - 0.6, min_step=19.5, gap=2.6)
    xs_b = centres_left(f, base, x0 + 55, T_SENT - 0.6, min_step=33)
    ys_w, ys_h = 172, 154    # source: words above the states
    yb_h, yb_w = 108, 91     # base: states, words below (the arrow lands on the state, not the word)
    f.t(x0, ys_h, "Source", T_LAB, va="center")
    f.t(x0, yb_h, "Base", T_LAB, va="center")
    f.hl(x0 + 44, ys_h)
    f.hl(x0 + 44, yb_h)
    for wd, x in zip(src, xs_s):
        f.t(x, ys_w, wd, T_SENT - 0.6, ha="center", style="italic")
    for wd, x in zip(base, xs_b):
        f.t(x, yb_w, wd, T_SENT - 0.6, ha="center", style="italic")
    hs = 0
    for i, x in enumerate(xs_s):
        hs = f.state(x, ys_h, {0: "neutral", 4: "blue"}.get(i, "plain"))
    for i, x in enumerate(xs_b):
        f.state(x, yb_h, {0: "blue", 2: "neutral"}.get(i, "plain"))
    # Leon's state replaces Daniel's state at layer l; the written word Daniel is unchanged
    xl, xd = xs_s[4], xs_b[0]
    y_mid = 131
    f.arrow([(xl, ys_h - hs / 2), (xl, y_mid), (xd, y_mid), (xd, yb_h + hs / 2 + 0.4)], color=BLUE, lw=0.8)
    f.t((xl + xd) / 2, y_mid + 3.2, r"replace state at layer $\ell$", T_SMALL, BLUE, ha="center", style="italic")
    # what is measured, and what the design separates
    f.t(x0, 73, r"Measure: change in preference for $\mathit{Daniel}$,", T_SMALL)
    f.t(x0 + 6, 63, r"$\Delta(z_{\mathit{Daniel}}-z_{\mathit{Frank}})$", T_SMALL + 0.4)
    f.line([x0, x0 + 152], [55, 55], color=RULE, lw=0.6)
    f.t(x0, 44, "Separates:  thematic role  /", T_SMALL)
    f.t(x0, 34, "mention order  /  grammatical function", T_SMALL)


# --------------------------------------------------------------------------------------------- panel (c)
def panel_c(f, x0):
    f.t(x0, 196, "(c) Locating retrieval", T_TITLE - 0.3)
    wq = ["Who", "was", "the", "watching", "done", "by", "?", "Answer:"]
    fq = ["Who", "was", "someone", "watched", "by", "?", "Answer:"]
    x_ans = 580
    x_heads = 612
    wx = centres(f, wq, x_ans, T_WORD)
    fx = centres(f, fq, x_ans, T_WORD)
    yw_w, yw_h = 168, 150    # working: words above the states
    yf_h, yf_w = 108, 89     # failing: states, words below (arrows reach the states unobstructed)
    for words, xs, yw in ((wq, wx, yw_w), (fq, fx, yf_w)):
        for wd, x in zip(words, xs):
            ital = wd != "Answer:"
            f.t(x, yw, wd, T_WORD, TEXT if ital else GREY, ha="center", style="italic" if ital else "normal")
    f.t(wx[0] - 15, yw_h, "Working", T_SENT, BLUE, ha="right", va="center", style="italic")
    f.t(fx[0] - 15, yf_h, "Failing", T_SENT, RED, ha="right", va="center", style="italic")
    i_bw, i_bf = wq.index("by"), fq.index("by")
    for xs, y, by_i, col in ((wx, yw_h, i_bw, "blue"), (fx, yf_h, i_bf, "red")):
        for i, x in enumerate(xs):
            if i == len(xs) - 1:
                kind = col + "_light"
            elif i == by_i:
                kind = col
            else:
                kind = "plain"
            h = f.state(x, y, kind, n=4 if kind != "plain" else 3)
    # selected attention heads, whose outputs are written at the answer position
    for y, col, bg in ((yw_h, BLUE, LBLUE), (yf_h, RED, LRED)):
        for k in range(3):
            f.ax.add_patch(Rectangle((x_heads - 9 + k * 6.4, y - 2.7), 5.4, 5.4, fc=bg, ec=col, lw=0.6, zorder=3))
        f.line([x_ans + 12.5, x_heads - 10.5], [y, y], color=col, lw=0.5)
    f.t(x_heads - 1.5, yw_h + 6.5, "heads", T_SMALL, GREY, ha="center")
    # answer position = final prompt position (separate from the generated answer)
    f.t(x_ans, 194, "answer position", T_SMALL, ha="center", style="italic")
    f.t(x_ans, 185, "(final prompt position)", T_SMALL, ha="center", style="italic")
    f.arrow([(x_ans, 181), (x_ans, 175.5)], color=TEXT, lw=0.6)
    # three alternative interventions: working representation -> failing representation
    top, bot = yw_h - h / 2 - 0.6, yf_h + h / 2 + 0.6
    for x in (wx[i_bw], x_ans, x_heads - 1.5):
        xt = fx[i_bf] if x == wx[i_bw] else x
        f.arrow([(x, top), (xt, bot)], color=BLUE, lw=0.8)
    # labels, connected by thin lines from the failing-run targets
    cards = [("(i) Patch", "question-token state", "(e.g., $\\mathit{by}$)"),
             ("(ii) Patch", "residual state", "(answer position)"),
             ("(iii) Patch", "attention-head outputs", "(answer position)")]
    cw, ch, cy = 84, 32, 23
    cx = [x0 + 2 + cw / 2 + k * (cw + 7) for k in range(3)]
    srcs = [(fx[i_bf], 76, yf_w - 3.5), (x_ans, 70, yf_w - 3.5), (x_heads - 1.5, 64, yf_h - 4)]
    for (sx, yh, y0), c, lines in zip(srcs, cx, cards):
        f.line([sx, sx, c, c], [y0, yh, yh, cy + ch], color=GREY, lw=0.5)
        f.ax.add_patch(Rectangle((c - cw / 2, cy), cw, ch, fc=LBLUE, ec="none"))
        for j, s in enumerate(lines):
            f.t(c, cy + ch - 8.2 - j * 9.0, s, T_SMALL - 0.3, ha="center")


def legend(f):
    f.line([0, W_IN * 100], [16.5, 16.5], color="#CFCFCF", lw=0.5)
    y = 7
    items = [("dots", "Hidden state (schematic)"), ("box", "Highlighted position"),
             ("arrow", "Copy / patch (replace state)"), ("blue", "Working (correct retrieval)"),
             ("red", "Failing (incorrect retrieval)")]
    glyph_w = {"dots": 13, "box": 15, "arrow": 18, "blue": 11, "red": 11}
    widths = [glyph_w[k] + 5 + f.w(s, T_SMALL) for k, s in items]
    gap = (W_IN * 100 - 6 - sum(widths)) / (len(items) - 1)
    x = 3
    for (k, s), wd in zip(items, widths):
        if k == "dots":
            for j in range(3):
                f.ax.add_patch(Circle((x + 1.5 + j * 4.6, y + 0.4), 1.5, fc=DOT_DARK, ec="none"))
        elif k == "box":
            f.ax.add_patch(FancyBboxPatch((x, y - 3.4), 15, 7.4, boxstyle="round,pad=0,rounding_size=1.8",
                                          fc="white", ec=GREY, lw=0.7))
        elif k == "arrow":
            f.arrow([(x, y + 0.4), (x + 18, y + 0.4)], color=BLUE, lw=0.8)
        else:
            f.ax.add_patch(Rectangle((x, y - 3.4), 11, 7.6, fc=LBLUE if k == "blue" else LRED, ec="none"))
        f.t(x + glyph_w[k] + 5, y, s, T_SMALL, va="center")
        x += wd + gap


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="papers/order-to-role/results/figures")
    a = ap.parse_args()
    f = Fig()
    panel_a(f)
    f.line([181, 181], [26, 202], color="#BFBFBF", lw=0.6)
    panel_b(f, 189)
    f.line([353, 353], [26, 202], color="#BFBFBF", lw=0.6)
    panel_c(f, 360)
    legend(f)
    os.makedirs(a.out, exist_ok=True)
    for ext in ("pdf", "svg"):
        f.fig.savefig(os.path.join(a.out, f"fig_method_overview.{ext}"), facecolor="white")
    f.fig.savefig(os.path.join(a.out, "fig_method_overview.png"), dpi=600, facecolor="white")
    print("wrote fig_method_overview.pdf/.svg/.png")


if __name__ == "__main__":
    main()
