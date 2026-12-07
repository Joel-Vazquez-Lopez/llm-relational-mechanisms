#!/usr/bin/env python
"""Two summary figures for the Paper II front page and appendix.

fig14_fullsentence  one name vs full sentence under the failing question (test0, frozen scorer), with the
                    exploratory statement-pattern score where it differs, and the frozen prediction per model.
fig15_sp_battery    question-families battery (exploratory, dev): stranded to/for/from questions, the active agent
                    control, and passive by-phrase questions on active and on passive sentences.

    python papers/order-to-role/analysis/fig_frontpage.py --tables papers/order-to-role/results/tables \
        --out papers/order-to-role/results/figures
"""
from __future__ import annotations

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

INK, TEAL, MUTED, LIGHT, ORANGE, GRID = "#1F2430", "#0F766E", "#7A808C", "#B9B4AA", "#C2551F", "#ECE8E0"
plt.rcParams.update({
    "svg.fonttype": "path", "pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": "#C9C4BA", "axes.labelcolor": "#4B5262", "xtick.color": "#7A808C", "ytick.color": "#4B5262",
    "axes.spines.top": False, "axes.spines.right": False,
})
ORDER = ["Gemma", "Qwen3.8", "phi-4", "OLMo", "Granite", "Llama 70B", "Qwen2.5 72B"]
SHORT = {"google/gemma-4-31B-it": "Gemma", "Qwen/Qwen3.8-27B": "Qwen3.8", "microsoft/phi-4": "phi-4",
         "allenai/Olmo-3.1-32B-Instruct": "OLMo", "ibm-granite/granite-4.2-30b": "Granite",
         "meta-llama/Llama-3.3-70B-Instruct": "Llama 70B", "Qwen/Qwen2.5-72B-Instruct": "Qwen2.5 72B"}


def save(fig, base):
    for ext in ("svg", "pdf"):
        fig.savefig(f"{base}.{ext}", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def axis(ax, n):
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-0.6, n - 0.4)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def fig_fullsentence(tables, out):
    rows = {SHORT[r["model"]]: r for r in csv.DictReader(open(os.path.join(tables, "fullsentence_test0.csv")))}
    models = [m for m in ORDER if m in rows]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for y, m in enumerate(models):
        r = rows[m]
        one, full, sens = float(r["fs1_one"]), float(r["fs1_full"]), float(r["sens_full"])
        ax.plot([one, full], [y, y], color=LIGHT, lw=3, solid_capstyle="round", zorder=1)
        ax.scatter([one], [y], s=55, color=MUTED, zorder=3)
        ax.scatter([full], [y], s=65, color=TEAL, zorder=4)
        if abs(sens - full) > 0.03:
            ax.scatter([sens], [y], s=70, facecolor="white", edgecolor=TEAL, lw=1.6, zorder=2)
        pred = r["prediction"]
        note = {"PASS": "predicted gain: held", "no gain": "predicted no gain: held", "none": "no prediction"}[pred]
        if m == "Llama 70B":
            note = "no prediction; replies scored ambiguous"
        ax.text(1.05, y, note, va="center", fontsize=8.5, color=MUTED, transform=ax.get_yaxis_transform())
    axis(ax, len(models))
    ax.set_yticks(range(len(models)), models)
    ax.set_xlabel("accuracy under the failing question (held-out name pairs)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=MUTED, label="one name"),
                       Line2D([], [], marker="o", ls="", color=TEAL, label="full sentence (frozen scorer)"),
                       Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=TEAL,
                              label="full sentence, statement patterns credited")],
              frameon=False, ncol=3, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.0))
    save(fig, os.path.join(out, "fig14_fullsentence"))


def fig_sp(tables, out):
    rows = {r["model"]: r for r in csv.DictReader(open(os.path.join(tables, "sp_battery_dev.csv")))}
    models = [m for m in ORDER if m in rows]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for y, m in enumerate(models):
        r = rows[m]
        v = {k: float(r[k]) for k in ("stranded_obl_active", "agent_ctrl_active", "pass_agent_active", "pass_agent_passive")}
        ax.plot([v["pass_agent_active"], v["agent_ctrl_active"]], [y, y], color=LIGHT, lw=3,
                solid_capstyle="round", zorder=1)
        ax.scatter([v["stranded_obl_active"]], [y - 0.18], s=40, marker="s", color=TEAL, zorder=3)
        ax.scatter([v["agent_ctrl_active"]], [y], s=55, color=INK, zorder=4)
        ax.scatter([v["pass_agent_active"]], [y], s=65, color=ORANGE, zorder=5)
        ax.scatter([v["pass_agent_passive"]], [y + 0.18], s=45, facecolor="white", edgecolor=ORANGE, lw=1.6, zorder=3)
    axis(ax, len(models))
    ax.set_xlim(0.4, 1.02)
    ax.set_yticks(range(len(models)), models)
    ax.set_xlabel("accuracy (development data, exploratory)")
    ax.legend(handles=[
        Line2D([], [], marker="s", ls="", color=TEAL, label="stranded to/for/from question"),
        Line2D([], [], marker="o", ls="", color=INK, label="active agent question"),
        Line2D([], [], marker="o", ls="", color=ORANGE, label="passive by-phrase question, active sentence"),
        Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=ORANGE,
               label="same question, passive sentence")],
        frameon=False, ncol=2, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.0))
    save(fig, os.path.join(out, "fig15_sp_battery"))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", default="papers/order-to-role/results/tables")
    ap.add_argument("--out", default="papers/order-to-role/results/figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_fullsentence(a.tables, a.out)
    fig_sp(a.tables, a.out)


if __name__ == "__main__":
    main()
