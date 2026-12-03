"""Main-paper figures for Order-to-Role, plus PDF versions sized for the ACL two-column format.

New figures (SVG in figures/, PDF in figures/paper/):
  fig7_heldout_forest       every frozen claim on test0: estimate and 95% family-bootstrap interval per
                            model, with the pass threshold (FREEZE.md §3, FREEZE_70B.md)
  fig8_head_repair          frozen top-20 heads vs 20 random heads on test0 (C5), English core for all
                            seven models, with the BX / Spanish / Galician test0 repair for the core five
  fig0_schematic            the account in one picture (a draft to edit; no data)

PDF versions of the seven-model figures (from figures_seven.py) are written to figures/paper/ at
ACL widths (column 3.15 in, full width 6.5 in) with 7–8 pt type.

  python papers/order-to-role/analysis/figures_paper.py --results results --out papers/order-to-role/results
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")  # no build timestamp in the PDFs, so rebuilds are identical

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figures_seven as F  # noqa: E402

B = F.B
plt = B.plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ORDER = ["Gemma", "Qwen3.8", "phi-4", "OLMo", "Granite", "Llama 70B", "Qwen2.5 72B"]
CLAIMS = [
    # id, title, field, ci field, threshold, x-label
    ("C1", "C1  selective failure", "estimate", "ci", 0, "working − failing accuracy"),
    ("C2", "C2  role on the names", "role", "role_ci", 0, "role coefficient (logits)"),
    ("C3", "C3  weaker read-out when wrong", "c2_minus_c3", "c2_minus_c3_ci", 0, "C2 − C3 (logits)"),
    ("C5", "C5  heads beat random heads", "top_minus_random", "top_minus_random_ci", 0, "top − random repair"),
    ("C6", "C6  “by” carries the failure", "damage", "ci", 0, "damage (share of gap)"),
    ("C7", "C7  knows the agent", "share_agent_after_prefix", "ci", 0.5, "agent share after the prefix"),
    ("C8", "C8  patient “by” also damages", "damage", "ci", 0, "damage (share of gap)"),
]


PAPER_TITLE = {"C1": "C1 selective failure", "C2": "C2 role on names", "C3": "C3 wrong items",
               "C5": "C5 heads > random", "C6": "C6 “by” damage", "C7": "C7 knows the agent", "C8": "C8 patient “by”"}


def load_tables(out):
    conf = os.path.join(out, "confirmatory")
    core = json.load(open(os.path.join(conf, "test0_core.json")))["table"]
    big = json.load(open(os.path.join(conf, "test0_70b_core.json")))["table"]
    rows = {}
    for label, slug, *_ in B.MODELS:
        rows[B.SHORT[slug]] = (big if F.is_big(slug) else core)[F.CONF_KEY[slug]]
    extra = {}
    for tag in ("bx-transitive", "es", "gl"):
        t = json.load(open(os.path.join(conf, f"test0_{tag}.json")))["table"]
        extra[tag] = {B.SHORT[s]: t[F.CONF_KEY[s]] for _, s, *_ in B.MODELS if F.CONF_KEY[s] in t}
    return rows, extra


# ----------------------------------------------------------------------------- forest
def fig_forest(out, path, paper=False):
    rows, _ = load_tables(out)
    fs = 7 if paper else 10
    fig, axes = plt.subplots(2, 4, figsize=(6.5, 3.9) if paper else (13, 6.6))
    flat = axes.ravel()
    ys = {m: (len(ORDER) - 1 - i) - (0.6 if i >= 5 else 0) for i, m in enumerate(ORDER)}
    for ax, (cid, title, fld, cifld, thr, xlab) in zip(flat, CLAIMS):
        for m in ORDER:
            c = rows[m].get(cid, {})
            y = ys[m]
            if fld not in c:
                ax.text(thr + 0.03, y, "no claim", fontsize=fs - 1, color=B.LIGHT, va="center", ha="left")
                continue
            lo, hi = c[cifld]
            ok = c["verdict"] == "PASS"
            col = B.TEAL if ok else B.ORANGE
            ax.plot([lo, hi], [y, y], color=col, lw=1.6 if paper else 2.2, solid_capstyle="round")
            ax.scatter([c[fld]], [y], s=14 if paper else 34, color=col, zorder=3)
            if not ok:
                ax.text(hi, y + 0.42, "fail (control)" if cid == "C5" else "fail", fontsize=fs - 1, color=B.ORANGE,
                        ha="right", va="center")
        ax.axvline(thr, color=B.INK, lw=0.9, ls=(0, (3, 2)))
        ax.set_title(PAPER_TITLE[cid] if paper else title, loc="left", fontsize=fs, color=B.INK)
        ax.set_xlabel(xlab, fontsize=fs - 1, color=B.MUTED)
        ax.set_yticks([ys[m] for m in ORDER], ORDER if ax in (flat[0], flat[4]) else [""] * len(ORDER),
                      fontsize=fs)
        ax.set_ylim(min(ys.values()) - 0.7, len(ORDER) - 0.3)
        ax.axhline((ys["Granite"] + ys["Llama 70B"]) / 2, color="#E4DFD6", lw=0.8)
        ax.tick_params(length=0, labelsize=fs - 1)
        ax.grid(axis="x", color=B.GRID)
        ax.set_axisbelow(True)
        lo_x, hi_x = ax.get_xlim()
        ax.set_xlim(min(lo_x, thr - 0.05 * (hi_x - lo_x)), hi_x)
    # eighth cell: C4 and the key
    k = flat[-1]
    k.axis("off")
    c4 = [f"{m}: L{rows[m]['C4']['first_crossing']}" for m in ORDER]
    k.text(0, 1.0, "C4  handover at the frozen layer", fontsize=fs, color=B.INK, va="top", weight="bold")
    k.text(0, 0.86, "passes in 7 of 7 models\n" + ", ".join(c4[:3]) + ",\n" + ", ".join(c4[3:5]) + ",\n"
           + ", ".join(c4[5:]), fontsize=fs - 1,
           color=B.MUTED, va="top", linespacing=1.4)
    k.text(0, 0.42, "dashed line: pass threshold (lower bound\nof the interval must lie beyond it)",
           fontsize=fs - 1, color=B.MUTED, va="top", linespacing=1.4)
    k.text(0, 0.14, "Held-out name pairs (test0), frozen claims.\nBelow the thin line: 70B addendum.",
           fontsize=fs - 1, color=B.MUTED, va="top", linespacing=1.4)
    fig.tight_layout(w_pad=0.6, h_pad=1.0)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- head repair
def fig_heads(out, path, paper=False):
    rows, extra = load_tables(out)
    fs = 7 if paper else 10
    fig, ax = plt.subplots(figsize=(3.15, 2.7) if paper else (8, 4.6))
    order = ORDER  # one fixed model order in every figure
    for i, m in enumerate(order):
        y = len(order) - 1 - i - (0.6 if m in ("Llama 70B", "Qwen2.5 72B") else 0)
        c = rows[m]["C5"]
        ax.plot([c["random"], c["top"]], [y, y], color="#D8D3CA", lw=4 if not paper else 3, solid_capstyle="round",
                zorder=1)
        ax.scatter([c["random"]], [y], s=26 if paper else 60, color=B.LIGHT, zorder=3)
        ax.scatter([c["top"]], [y], s=30 if paper else 70, color=B.TEAL if c["verdict"] == "PASS" else B.ORANGE,
                   zorder=4)
        for tag, mk in (("bx-transitive", "^"), ("es", "s"), ("gl", "D")):
            e = extra[tag].get(m, {}).get("C5")
            if e and e.get("top") is not None:
                ax.scatter([e["top"]], [y], marker=mk, s=12 if paper else 26, facecolor="white", edgecolor=B.INK,
                           linewidth=0.8, zorder=5)
        ax.text(-0.04, y, m, ha="right", va="center", fontsize=fs, color=B.INK)
    ax.set_yticks([])
    ax.set_xlim(-0.08, 1.0)
    ax.axvline(0, color="#C9C4BA", lw=0.8)
    ax.grid(axis="x", color=B.GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=fs - 1)
    ax.set_xlabel("Share of the failing answer repaired (test0, held-out name pairs)", fontsize=fs - 1, color=B.MUTED)
    ax.scatter([], [], s=30, color=B.TEAL, label="frozen top-20 heads, English")
    ax.scatter([], [], s=26, color=B.LIGHT, label="20 random heads, same layers")
    ax.scatter([], [], s=30, color=B.ORANGE, label="phi-4: repairs, but fails a C5 control")
    for lab, mk in (("BX", "^"), ("Spanish", "s"), ("Galician", "D")):
        ax.scatter([], [], marker=mk, s=16, facecolor="white", edgecolor=B.INK, linewidth=0.8,
                   label=f"top-20 on {lab}")
    if paper:
        ax.legend(frameon=False, fontsize=fs - 1.5, loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=2,
                  handletextpad=0.3, columnspacing=0.8)
    else:
        ax.legend(frameon=False, fontsize=fs - 1, loc="lower right", handletextpad=0.3)
    for s_ in ("left",):
        ax.spines[s_].set_visible(False)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- schematic
def fig_schematic(path, paper=False):
    """Working vs failing question on the same sentence: same role code on the names, different
    instruction at "by", so the handover heads fetch the agent in one run and the patient in the other."""
    W, H = (6.5, 3.1) if paper else (13, 6.2)
    fs = 6.0 if paper else 10.5
    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.axis("off")
    cw = 0.56 * fs / 72 / (W / 100)            # width of one character in data units
    TEAL_BG, ORANGE_BG, GREY_BG = "#D6EEEA", "#F6DDCF", "#ECE8E0"

    def box(x, y, w, h, text, fc="white", ec="#C9C4BA", tc=B.INK, bold=False, lw=0.9, ha="center", size=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=0.9", fc=fc, ec=ec, lw=lw))
        ax.text(x + w / 2 if ha == "center" else x + 1, y + h / 2, text, ha=ha, va="center",
                fontsize=size or fs, color=tc, weight="bold" if bold else "normal", linespacing=1.25)

    def arrow(p0, p1, col=B.INK, rad=0.0, ls="-", lw=1.0):
        ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7 if paper else 12, color=col, lw=lw,
                                     ls=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=1, shrinkB=1))

    def strip(y, question, answer, good):
        toks = [("Daniel", "agent"), ("watched", None), ("Frank", "patient"), (".", None)] + \
               [(t, "by" if t == "by" else None) for t in question] + [("?", None)]
        x, pos, h = 14, {}, 5.2
        for t, kind in toks:
            w = 1.8 + cw * len(t) * (1.12 if kind else 1.0)
            fc = {"agent": TEAL_BG, "patient": ORANGE_BG, "by": GREY_BG}.get(kind, "white")
            ec = {"agent": B.TEAL, "patient": B.ORANGE, "by": B.MUTED}.get(kind, "#C9C4BA")
            box(x, y, w, h, t, fc=fc, ec=ec, bold=bool(kind))
            pos.setdefault(t, (x + w / 2, x + w))
            x += w + 0.8
        ax_x = 86
        box(ax_x, y - 0.4, 13, h + 0.8, f"{answer}  {'✓' if good else '✗'}", fc=B.TEAL if good else B.ORANGE,
            ec=B.TEAL if good else B.ORANGE, tc="white", bold=True)
        return pos, (ax_x, y + h / 2)

    # rows
    yw, yf = 41, 9
    ax.text(0, yw + 2.6, "working\nquestion", fontsize=fs, color=B.MUTED, va="center", linespacing=1.2)
    ax.text(0, yf + 2.6, "failing\nquestion", fontsize=fs, color=B.ORANGE, va="center", linespacing=1.2)
    pw, aw = strip(yw, ["Who", "was", "the", "watching", "done", "by"], "Daniel", True)
    pf, af = strip(yf, ["Who", "was", "someone", "watched", "by"], "Frank", False)

    # fetch arcs: names -> answer, above each strip
    arrow((pw["Daniel"][0], yw + 5.6), (aw[0] + 1, aw[1] + 3.4), col=B.TEAL, rad=-0.18, lw=1.3)
    arrow((pf["Frank"][0], yf + 5.6), (af[0] + 1, af[1] + 3.4), col=B.ORANGE, rad=-0.16, lw=1.3)

    # middle band: the three stages (depth note inside each box)
    ym, bh = 23.5, 10.5

    def stage(x, w, text, depth, fc="#F4F2EE", ec="#D8D3CA"):
        ax.add_patch(FancyBboxPatch((x, ym), w, bh, boxstyle="round,pad=0.2,rounding_size=0.9", fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, ym + bh * 0.62, text, ha="center", va="center", fontsize=fs, color=B.INK, linespacing=1.25)
        ax.text(x + w / 2, ym + 1.5, depth, ha="center", va="center", fontsize=fs - 1.2, color=B.MUTED)

    name_mid = (pw["Daniel"][0] + pw["Frank"][0]) / 2
    stage(name_mid - 15, 30, "① same role code on the names\nin both runs (the sentence comes first)", "mid layers")
    by_x = (pw["by"][0] + pf["by"][0]) / 2
    stage(by_x - 11, 16, "② “by” sets which\nrole to fetch", "early–mid layers")
    x3 = by_x + 7
    stage(x3, 93 - x3, "③ ~20 heads read\nthe names by role", "handover (40–85% depth)", fc="#E8F3F1", ec=B.TEAL)
    for x0 in (pw["Daniel"][0], pw["Frank"][0]):
        arrow((x0, yw - 0.2), (name_mid + (x0 - name_mid) * 0.5, ym + bh + 0.2), col="#B9B4AA", lw=0.8)
    for x0 in (pf["Daniel"][0], pf["Frank"][0]):
        arrow((x0, yf + 5.4), (name_mid + (x0 - name_mid) * 0.5, ym - 0.2), col="#B9B4AA", lw=0.8)
    arrow((pw["by"][0], yw - 0.2), (by_x - 1, ym + bh + 0.2), col=B.MUTED, lw=0.9)
    arrow((pf["by"][0], yf + 5.4), (by_x - 1, ym - 0.2), col=B.MUTED, lw=0.9)

    # repair: from the working run into the failing run
    arrow((95.5, yw - 0.6), (95.5, yf + 6.0), col=B.INK, ls=(0, (3, 2)), lw=0.9)
    ax.text(97.2, (yw + yf) / 2 + 2.5, "patch", fontsize=fs - 0.8, color=B.INK, rotation=90, va="center")
    ax.text(50, 2.2, "Patching the 20 heads, or the state of “by”, from the working run into the failing run "
            "turns  Frank ✗  into  Daniel ✓", ha="center", fontsize=fs - 0.3, color=B.INK, style="italic")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- paper versions
def paper_versions(res, out):
    pdir = os.path.join(out, "figures", "paper")
    os.makedirs(pdir, exist_ok=True)
    rc = {"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
          "legend.fontsize": 6.5, "lines.linewidth": 1.4, "pdf.fonttype": 42, "svg.fonttype": "path"}
    F.FS, F.SMALL = 7, 6
    with plt.rc_context(rc):
        fig_schematic(os.path.join(pdir, "fig0_schematic.pdf"), paper=True)
        fig_forest(out, os.path.join(pdir, "fig7_heldout_forest.pdf"), paper=True)
        fig_heads(out, os.path.join(pdir, "fig8_head_repair.pdf"), paper=True)
        F.fig_behaviour_test0(out, os.path.join(pdir, "fig1b_failing_question_test0.pdf"), res=res,
                              figsize=(3.15, 2.2), fs=6)
        _, rc_curves = B.role_code(res)
        F.add_role_bands(res, rc_curves)
        pipe, pipe_curves = B.pipeline(res)
        for kind, curves, name in (("role", rc_curves, "fig2b_role_code_by_layer.pdf"),
                                   ("pipe", pipe_curves, "fig3b_question_to_answer.pdf")):
            orig = plt.subplots

            def small(*a, **k):
                k["figsize"] = (6.5, 3.3)
                return orig(*a, **k)
            plt.subplots = small
            try:
                F.grid_figure(curves, os.path.join(pdir, name), kind)
            finally:
                plt.subplots = orig
        orig = plt.subplots

        def small4(*a, **k):
            k["figsize"] = (3.15, 2.4)
            return orig(*a, **k)
        plt.subplots = small4
        try:
            F.fig_layer_order7(pipe, os.path.join(pdir, "fig4b_layer_order.pdf"))
        finally:
            plt.subplots = orig
    F.FS, F.SMALL = 11, 9.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="papers/order-to-role/results")
    a = ap.parse_args()
    F.extend()
    figs = os.path.join(a.out, "figures")
    fig_forest(a.out, os.path.join(figs, "fig7_heldout_forest.svg"))
    fig_heads(a.out, os.path.join(figs, "fig8_head_repair.svg"))
    fig_schematic(os.path.join(figs, "fig0_schematic.svg"))
    paper_versions(a.results, a.out)
    print("wrote fig0, fig7, fig8 (SVG) and the paper PDFs")


if __name__ == "__main__":
    main()
