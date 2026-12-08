#!/usr/bin/env python
"""Method overview figure: the experiments as controlled contrasts, set as sentence typography (no data).

(a) One sentence, two questions: the working question retrieves Daniel, the failing one Frank. Patching
    copies a state from the working run into the failing run at one site (the state of "by", the state at
    the answer position, or the outputs of the selected heads there); we measure the recovery R.
(b) One target sentence, four source sentences: the state of the source name (Leon) is copied into the
    target name position. The four sources vary role, mention order and subjecthood independently; we
    measure the change in preference Y and regress it on the three.

Single ACL column (3.03 in), drawn in physical units (1 data unit = 0.01 in).

    python papers/order-to-role/analysis/fig_method_overview.py --out papers/order-to-role/results/figures
"""
from __future__ import annotations

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402

# palette of build_results.py
INK, TEAL, MUTED, LIGHT, ORANGE, GRID = "#1F2430", "#0F766E", "#7A808C", "#B9B4AA", "#C2551F", "#ECE8E0"
plt.rcParams.update({"svg.fonttype": "path", "pdf.fonttype": 42, "font.family": "DejaVu Sans",
                     "mathtext.fontset": "dejavusans"})
FS, FS_S, FS_T = 6.6, 6.0, 7.2


class Page:
    def __init__(self, w_in, h_in):
        self.fig = plt.figure(figsize=(w_in, h_in))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w_in * 100)
        self.ax.set_ylim(0, h_in * 100)
        self.ax.axis("off")
        self.r = self.fig.canvas.get_renderer()

    def w(self, s, size=FS, weight="normal"):
        t = self.ax.text(0, 0, s, fontsize=size, weight=weight)
        wd = t.get_window_extent(self.r).width / self.fig.dpi * 100
        t.remove()
        return wd

    def t(self, x, y, s, size=FS, color=INK, ha="left", weight="normal", va="baseline"):
        self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, weight=weight)

    def runs(self, x, y, parts, size=FS, ha="left"):
        """Typeset (text, colour, weight) pieces on one baseline; returns {i: (x0, x1)}."""
        total = sum(self.w(s, size, wt) for s, _, wt in parts)
        x = x - total if ha == "right" else x
        pos = {}
        for i, (s, col, wt) in enumerate(parts):
            wd = self.w(s, size, wt)
            self.t(x, y, s, size, col, weight=wt)
            pos[i] = (x, x + wd)
            x += wd
        return pos

    def line(self, xs, ys, color=LIGHT, lw=0.5):
        self.ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="butt", solid_joinstyle="miter")

    def arrow(self, p1, p2, color=INK, lw=0.55):
        self.ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=4.2, color=color, lw=lw,
                                          shrinkA=0, shrinkB=0))


N, B = "normal", "bold"


def panel_a(p, y_top):
    p.t(0, y_top, "a", FS_T, weight=B)
    p.t(9, y_top, "Same sentence, different question", FS_T, weight=B)
    y_s, y_w, y_f = y_top - 15, y_top - 31, y_top - 56
    p.runs(0, y_s, [("Daniel", INK, B), (" watched ", INK, N), ("Frank", INK, B), (".", INK, N)])
    x_q = 9           # questions indented under the sentence
    x_by = x_q + max(p.w("Who was the watching done by?"), p.w("Who was someone watched by?"))
    x_ans = x_by + 7  # the answer position
    w_ans = p.w("Answer:")
    x_out = x_ans + w_ans + 6
    qw = p.runs(x_by, y_w, [("Who was the watching done ", INK, N), ("by", INK, N), ("?", INK, N)], ha="right")
    qf = p.runs(x_by, y_f, [("Who was someone watched ", INK, N), ("by", INK, N), ("?", INK, N)], ha="right")
    for y in (y_w, y_f):
        p.t(x_ans, y, "Answer:", color=MUTED)
        p.line([3, 3, x_q - 3], [y_s - 4, y + 2.3, y + 2.3], color=LIGHT, lw=0.5)
    p.t(x_out, y_w, "Daniel", color=TEAL, weight=B)
    p.t(x_out, y_f, "Frank", color=ORANGE, weight=B)
    p.t(x_out + p.w("Daniel", FS, B) + 5, y_w, "working", FS_S, MUTED)
    p.t(x_out + p.w("Daniel", FS, B) + 5, y_f, "failing", FS_S, MUTED)
    # patching sites: copy one state from the working run into the failing run
    top, bot = y_w - 3.2, y_f + 7.0
    xb = (qw[1][0] + qw[1][1]) / 2
    xa = x_ans + w_ans / 2
    p.arrow((xb, top), (xb, bot))
    p.arrow((xa - 5, top), (xa - 5, bot))
    p.arrow((xa + 5, top), (xa + 5, bot))
    ym = (top + bot) / 2 - 1.9
    p.t(xb - 3, ym, "state", FS_S, MUTED, ha="right")
    p.t(xa - 8, ym, "state", FS_S, MUTED, ha="right")
    p.t(xa + 8, ym, "20 heads", FS_S, MUTED)
    p.t(0, y_f - 14, r"recovery  $R=(m_{\rm patched}-m_{\rm fail})\,/\,(m_{\rm work}-m_{\rm fail})$,"
        r"  $m=z_{\rm Daniel}-z_{\rm Frank}$", FS_S, INK)
    return y_f - 30


def panel_b(p, y_top):
    p.t(0, y_top, "b", FS_T, weight=B)
    p.t(9, y_top, "Different source state, same target sentence", FS_T, weight=B)
    rows = [
        ([("Leon", INK, B), (" watched Mira.", INK, N)], (1, 1, 1)),
        ([("Mira was watched by ", INK, N), ("Leon", INK, B), (".", INK, N)], (1, 0, 0)),
        ([("It was ", INK, N), ("Leon", INK, B), (" that Mira watched.", INK, N)], (0, 1, 0)),
        ([("It was by Mira that ", INK, N), ("Leon", INK, B), (" was watched.", INK, N)], (0, 0, 1)),
    ]
    x_s = 9
    cols = [196, 222, 250]
    y_h = y_top - 14
    for x, h in zip(cols, ("agent", "first", "subject")):
        p.t(x, y_h, h, FS_S, MUTED, ha="center")
    p.t(x_s, y_h, "source (state of Leon)", FS_S, MUTED)
    dy = 10.5
    ys = [y_h - 11 - k * dy for k in range(4)]
    for (parts, flags), y in zip(rows, ys):
        p.runs(x_s, y, parts, size=FS)
        for x, f in zip(cols, flags):
            p.t(x, y, "✓" if f else "–", FS, INK if f else LIGHT, ha="center")
    # all four sources feed the same target position
    y_t = ys[-1] - 25
    tgt = p.runs(x_s, y_t, [("Daniel", INK, B), (" watched ", INK, N), ("Frank", INK, B),
                            (".  Who watched someone?  ", INK, N), ("Answer:", MUTED, N)])
    xd = (tgt[0][0] + tgt[0][1]) / 2
    p.line([3, 3], [ys[0] + 2.4, ys[-1] + 2.4], color=INK, lw=0.5)
    for y in ys:
        p.line([3, 6], [y + 2.4, y + 2.4], color=INK, lw=0.5)
    p.line([3, 3, xd], [ys[-1] + 2.4, y_t + 13, y_t + 13], color=INK, lw=0.5)
    p.arrow((xd, y_t + 13), (xd, y_t + 6.6))
    p.t(xd + 4, y_t + 14.2, r"copy at layer $\ell$", FS_S, MUTED)
    p.t(0, y_t - 14, r"change in preference  $Y=\Delta\,(z_{\rm Daniel}-z_{\rm Frank})$", FS_S, INK)
    return y_t - 14


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="papers/order-to-role/results/figures")
    a = ap.parse_args()
    W, H = 3.03, 1.98
    p = Page(W, H)
    y = panel_a(p, H * 100 - 8)
    end = panel_b(p, y - 2)
    print(f"bottom margin {end:.1f} (0.01 in)")
    os.makedirs(a.out, exist_ok=True)
    for ext in ("pdf", "svg"):
        p.fig.savefig(os.path.join(a.out, f"fig_method_overview.{ext}"))
    p.fig.savefig(os.path.join(a.out, "fig_method_overview.png"), dpi=600)
    print("wrote fig_method_overview.pdf/.svg/.png")


if __name__ == "__main__":
    main()
