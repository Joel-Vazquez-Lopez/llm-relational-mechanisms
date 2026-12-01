"""Seven-model figures for Order-to-Role: the five core models (FREEZE.md) plus the two 70B-class
models (FREEZE_70B.md), and one page per model for the supplement.

Uses build_results.py's own readers and styles unchanged; it only adds the two 70B models with their
frozen settings and draws figures sized for seven models. Nothing is re-chosen here: layers are the
frozen ones from FREEZE.md §4 and FREEZE_70B.md §2.

  figures/fig1b_failing_question_test0.svg   behaviour on held-out names (test0 C1), all seven models
  figures/fig2b_role_code_by_layer.svg       OTR-03 role / function / order across depth (dev)
  figures/fig3b_question_to_answer.svg       OTR-14 swaps and OTR-13 "by" across depth (dev)
  figures/fig4b_layer_order.svg              role peak, "by" peak and handover per model
  figures/per_model/<model>.svg              the three dev panels for one model

  python papers/order-to-role/analysis/figures_seven.py --results results --out papers/order-to-role/results
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_results as B  # noqa: E402

plt = B.plt
BIG = [
    # label, slug, n_layers, role layer, "by" layer, handover (FREEZE_70B.md §2)
    ("Llama 3.3 70B", "meta-llama__Llama-3.3-70B-Instruct", 80, 34, 14, 38),
    ("Qwen2.5 72B", "Qwen__Qwen2.5-72B-Instruct", 80, 48, 30, 58),
]
BIG_FILES = {
    "meta-llama__Llama-3.3-70B-Instruct": dict(
        otr03="otr03_meta-llama__Llama-3.3-70B-Instruct_dev_20261127T142356.json",
        otr09="otr09_meta-llama__Llama-3.3-70B-Instruct_dev_20261127T121453.json",
        otr13="otr13_meta-llama__Llama-3.3-70B-Instruct_dev_20261128T033437.json",
        otr14="otr14_meta-llama__Llama-3.3-70B-Instruct_dev_20261128T110310.json"),
    "Qwen__Qwen2.5-72B-Instruct": dict(
        otr03="otr03_Qwen__Qwen2.5-72B-Instruct_dev_20261128T061954.json",
        otr09="otr09_Qwen__Qwen2.5-72B-Instruct_dev_20261127T121538.json",
        otr13="otr13_Qwen__Qwen2.5-72B-Instruct_dev_20261128T093203.json",
        otr14="otr14_Qwen__Qwen2.5-72B-Instruct_dev_20261128T113135.json"),
}
BIG_SHORT = {"meta-llama__Llama-3.3-70B-Instruct": "Llama 70B", "Qwen__Qwen2.5-72B-Instruct": "Qwen2.5 72B"}
CONF_KEY = {"google__gemma-4-31B-it": "google/gemma-4-31B-it", "Qwen__Qwen3.8-27B": "Qwen/Qwen3.8-27B",
            "microsoft__phi-4": "microsoft/phi-4", "allenai__Olmo-3.1-32B-Instruct": "allenai/Olmo-3.1-32B-Instruct",
            "ibm-granite__granite-4.2-30b": "ibm-granite/granite-4.2-30b",
            "meta-llama__Llama-3.3-70B-Instruct": "meta-llama/Llama-3.3-70B-Instruct",
            "Qwen__Qwen2.5-72B-Instruct": "Qwen/Qwen2.5-72B-Instruct"}


def extend():
    B.MODELS = list(B.MODELS) + [m for m in BIG if m not in B.MODELS]
    B.FREEZE_FILES.update(BIG_FILES)
    B.SHORT.update(BIG_SHORT)


def is_big(slug):
    return slug in BIG_FILES


# ----------------------------------------------------------------------------- panels
def panel_role(ax, c, nL, role):
    dx = [layer / nL for layer in c["layers"]]
    ax.axhline(0, color="#D8D3CA", lw=1)
    ax.plot(dx, c["function"], color=B.LIGHT, lw=1.6, ls=(0, (2, 2)), label="grammatical function")
    ax.plot(dx, c["order"], color=B.MUTED, lw=1.6, label="order / focus")
    ax.plot(dx, c["role"], color=B.TEAL, lw=2.4, label="thematic role")
    ax.axvline(role / nL, color=B.TEAL, lw=1, ls=(0, (4, 3)), alpha=0.6)


def panel_pipe(ax, c, nL, ho):
    px = [layer / nL for layer in c["p_layers"]]
    ax.fill_between(px, c["swap_question_lo"], c["swap_question_hi"], color=B.MUTED, alpha=0.18, lw=0)
    ax.plot(px, c["swap_question"], color=B.MUTED, lw=2, label="swap the whole question")
    ax.fill_between(px, c["swap_answer_lo"], c["swap_answer_hi"], color=B.INK, alpha=0.15, lw=0)
    ax.plot(px, c["swap_answer"], color=B.INK, lw=2.2, label="patch the answer position")
    bx = [layer / nL for layer in c["by_layers"]]
    ax.plot(bx, c["by_damage"], color=B.ORANGE, lw=1.8, label="“by” from the failing question (damage)")
    ax.axvline(ho / nL, color=B.INK, lw=1, ls=(0, (4, 3)), alpha=0.6)


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=B.INK)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1], ["in", "50%", "out"])
    ax.grid(axis="y", color=B.GRID)
    ax.tick_params(length=0)


def grid_figure(curves, path, kind):
    """Seven panels in a 2 x 4 grid; the eighth cell holds the legend."""
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.2), sharey=True)
    flat = axes.ravel()
    for ax, (label, slug, nL, role, by, ho) in zip(flat, B.MODELS):
        c = curves[slug]
        if kind == "role":
            panel_role(ax, c, nL, role)
        else:
            panel_pipe(ax, c, nL, ho)
            ax.set_ylim(-0.1, 1.65)
        style(ax, label + ("*" if is_big(slug) else ""))
    h, lab = flat[0].get_legend_handles_labels()
    leg = flat[-1]
    leg.axis("off")
    leg.legend(h[::-1] if kind == "role" else h, lab[::-1] if kind == "role" else lab, frameon=False,
               loc="center left", fontsize=10,
               title=("dashed: frozen role layer" if kind == "role" else "dashed: frozen handover layer")
               + "\n* 70B addendum (FREEZE_70B)",
               title_fontsize=9.5)
    axes[0, 0].set_ylabel("Transplant coefficient (logits)" if kind == "role" else "Share of the working–failing gap")
    axes[1, 0].set_ylabel(axes[0, 0].get_ylabel())
    for ax in axes[1, :3]:
        ax.set_xlabel("Relative depth")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_layer_order7(rows, path):
    order = ["Gemma", "Qwen3.8", "Granite", "phi-4", "OLMo", "Llama 70B", "Qwen2.5 72B"]
    rows = sorted(rows, key=lambda r: order.index(r["model"]))
    fig, ax = plt.subplots(figsize=(8.5, 4.9))
    n = len(rows)
    for i, r in enumerate(rows):
        y = n - 1 - i + (-0.5 if r["model"] in BIG_SHORT.values() else 0)
        R, Bd, H = 100 * r["role_depth"], 100 * r["by_depth"], 100 * r["handover_depth"]
        ax.plot([min(R, Bd), H], [y, y], color="#D8D3CA", lw=5, solid_capstyle="round", zorder=1)
        ax.scatter([Bd], [y], s=90, facecolor="white", edgecolor=B.MUTED, linewidth=2, zorder=3)
        ax.scatter([R], [y], s=100, color=B.TEAL, zorder=4)
        ax.scatter([H], [y], s=100, color=B.INK, zorder=4)
        ax.text(H + 2, y, f"handover L{r['handover_layer']} of {r['n_layers']}", va="center", fontsize=9.5,
                color=B.MUTED)
        r["_y"] = y
    ax.axhline(n - 5 - 0.75, color="#E4DFD6", lw=1)
    ax.text(1, n - 5 - 0.88, "70B addendum (FREEZE_70B)", fontsize=8.5, color=B.MUTED, va="top")
    ax.set_yticks([r["_y"] for r in rows], [r["model"] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["input", "25%", "50%", "75%", "output"])
    ax.set_ylim(min(r["_y"] for r in rows) - 0.6, n - 0.3)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=B.GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("Relative depth (frozen dev layers; in Gemma the role and “by” peaks coincide at L28)")
    ax.scatter([], [], s=90, facecolor="white", edgecolor=B.MUTED, linewidth=2, label="“by” peak (OTR-13)")
    ax.scatter([], [], s=100, color=B.TEAL, label="role peak (OTR-03)")
    ax.scatter([], [], s=100, color=B.INK, label="answer handover (OTR-09)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=9.5)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_behaviour_test0(out_dir, path):
    """Held-out names (test0): generation accuracy under the working and the failing question (C1)."""
    core = json.load(open(os.path.join(out_dir, "confirmatory", "test0_core.json")))["table"]
    big = json.load(open(os.path.join(out_dir, "confirmatory", "test0_70b_core.json")))["table"]
    rows = []
    for label, slug, *_ in B.MODELS:
        t = (big if is_big(slug) else core)[CONF_KEY[slug]]["C1"]
        rows.append((B.SHORT[slug], t["working"], t["failing"], t["ci"], is_big(slug)))
    rows.sort(key=lambda r: (r[4], -r[2]))
    x = np.arange(len(rows)) + np.array([0.6 if r[4] else 0 for r in rows])
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.36
    for xi, (name, wk, fl, ci, big_) in zip(x, rows):
        ax.bar(xi - w / 2 - 0.01, 100 * wk, w, color=B.TEAL)
        ax.bar(xi + w / 2 + 0.01, 100 * fl, w, color=B.ORANGE)
        ax.text(xi - w / 2, 100 * wk + 1.5, f"{100 * wk:.0f}", ha="center", fontsize=10, color=B.INK)
        ax.text(xi + w / 2, 100 * fl + 1.5, f"{100 * fl:.0f}", ha="center", fontsize=10, color=B.ORANGE)
    from matplotlib.patches import Patch
    handles = [Patch(color=B.TEAL, label="“Who was the V-ing done by?” (working)"),
               Patch(color=B.ORANGE, label="“Who was someone V-ed by?” (failing)")]
    ax.axvline((x[4] + x[5]) / 2, color="#E4DFD6", lw=1)
    ax.text((x[4] + x[5]) / 2 + 0.1, 106, "70B addendum", fontsize=8.5, color=B.MUTED)
    ax.set_xticks(x, [r[0].replace(" ", "\n", 1) if r[4] else r[0] for r in rows])
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylabel("Agent named (held-out names, test0)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="y", color=B.GRID)
    ax.set_axisbelow(True)
    ax.legend(handles=handles, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def per_model(rc_curves, pipe_curves, pipe_rows, out):
    os.makedirs(out, exist_ok=True)
    by_model = {r["model"]: r for r in pipe_rows}
    for label, slug, nL, role, by, ho in B.MODELS:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 0.8]))
        panel_role(axes[0], rc_curves[slug], nL, role)
        style(axes[0], "Role code on the names (OTR-03)")
        axes[0].set_ylabel("logits")
        panel_pipe(axes[1], pipe_curves[slug], nL, ho)
        axes[1].set_ylim(-0.1, 1.65)
        style(axes[1], "Question to answer (OTR-13/14)")
        axes[1].set_ylabel("share of gap")
        r = by_model[B.SHORT[slug]]
        ax = axes[2]
        for y, (name, val, col, face) in enumerate([("answer handover", r["handover_depth"], B.INK, B.INK),
                                                     ("role peak", r["role_depth"], B.TEAL, B.TEAL),
                                                     ("“by” peak", r["by_depth"], B.MUTED, "white")]):
            ax.scatter([val], [y], s=110, color=face, edgecolor=col, linewidth=2, zorder=3)
            ax.text(val + 0.04, y, f"L{round(val * nL)}", va="center", fontsize=9.5, color=B.MUTED)
        ax.set_yticks([0, 1, 2], ["answer handover", "role peak", "“by” peak"])
        ax.set_ylim(-0.6, 2.6)
        style(ax, "Frozen layers")
        heads = f"top-20 heads repair {r['top20_repair_heldout']:.2f} vs random {r['random20_repair_heldout']:.2f}"
        ax.set_xlabel(heads, fontsize=9)
        fig.suptitle(f"{label}  ·  {nL} layers" + ("  ·  70B addendum" if is_big(slug) else ""), x=0.01,
                     ha="left", fontsize=12.5, color=B.INK)
        h0, l0 = axes[0].get_legend_handles_labels()
        h1, l1 = axes[1].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.legend(h0[::-1] + h1, l0[::-1] + l1, frameon=False, ncol=6, fontsize=8.5, loc="lower center",
                   bbox_to_anchor=(0.5, -0.06))
        name = B.SHORT[slug].replace(" ", "_").lower()
        fig.savefig(os.path.join(out, f"{name}.svg"), bbox_inches="tight", facecolor="white")
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="papers/order-to-role/results")
    a = ap.parse_args()
    extend()
    figs = os.path.join(a.out, "figures")
    _, rc_curves = B.role_code(a.results)
    pipe, pipe_curves = B.pipeline(a.results)
    for (label, slug, nL, role, by, ho), r in zip(B.MODELS, pipe):  # frozen layers must match the raw curves
        assert r["handover_recomputed"] == ho and r["by_peak_recomputed"] == by, (label, r)
    fig_behaviour_test0(a.out, os.path.join(figs, "fig1b_failing_question_test0.svg"))
    grid_figure(rc_curves, os.path.join(figs, "fig2b_role_code_by_layer.svg"), "role")
    grid_figure(pipe_curves, os.path.join(figs, "fig3b_question_to_answer.svg"), "pipe")
    fig_layer_order7(pipe, os.path.join(figs, "fig4b_layer_order.svg"))
    per_model(rc_curves, pipe_curves, pipe, os.path.join(figs, "per_model"))
    print("wrote 4 seven-model figures and", len(B.MODELS), "per-model pages")


if __name__ == "__main__":
    main()
