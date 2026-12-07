#!/usr/bin/env python
"""OTR-20 summary table and figure (exploratory, development data).

For each model: mean attention of the frozen top-20 heads (and of random same-layer heads) from the answer
position to the agent's and the patient's name, under the working question, the patient question and the
failing question split by which name the model prefers; plus the share of items whose frozen heads attend
more to the name the model prefers.

    python papers/order-to-role/analysis/otr20_summary.py --results results/attention_dev \
        --tables papers/order-to-role/results/tables --figures papers/order-to-role/results/figures
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

SHORT = {"gemma-4-31B-it": "Gemma", "Qwen3.8-27B": "Qwen3.8", "phi-4": "phi-4", "Olmo-3.1-32B-Instruct": "OLMo",
         "granite-4.2-30b": "Granite", "Llama-3.3-70B-Instruct": "Llama 70B", "Qwen2.5-72B-Instruct": "Qwen2.5 72B"}
ORDER = list(SHORT.values())
CONDS = [("working", "working question"), ("patient", "patient question"),
         ("failing_prefers_agent", "failing, prefers agent"), ("failing_prefers_patient", "failing, prefers patient")]
INK, TEAL, ORANGE, MUTED, GRID = "#1F2430", "#0F766E", "#C2551F", "#7A808C", "#ECE8E0"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results/attention_dev")
    ap.add_argument("--tables", default="papers/order-to-role/results/tables")
    ap.add_argument("--figures", default="papers/order-to-role/results/figures")
    a = ap.parse_args()
    runs = {}
    for f in glob.glob(os.path.join(a.results, "otr20_*.json")):
        d = json.load(open(f))
        runs[SHORT.get(d["model"].split("/")[-1], d["model"])] = d["summary"]
    models = [m for m in ORDER if m in runs]
    rows = []
    for m in models:
        for c, _ in CONDS:
            s = runs[m].get(c)
            if s:
                rows.append({"model": m, "condition": c, "n": s["n"], "top_attn_agent": s["top_attn_agent"],
                             "top_attn_patient": s["top_attn_patient"], "random_attn_agent": s["random_attn_agent"],
                             "random_attn_patient": s["random_attn_patient"],
                             "share_attends_to_preferred": s["share_top_attends_to_preferred_name"]})
    os.makedirs(a.tables, exist_ok=True)
    with open(os.path.join(a.tables, "otr20_attention_dev.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})

    plt.rcParams.update({"svg.fonttype": "path", "pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(CONDS), figsize=(9.6, 3.0), sharey=True)
    for ax, (c, title) in zip(axes, CONDS):
        for y, m in enumerate(models):
            s = runs[m].get(c)
            if not s:
                continue
            A, P = s["top_attn_agent"], s["top_attn_patient"]
            ax.plot([A, P], [y, y], color="#D9D4CA", lw=2.5, zorder=1)
            ax.scatter([A], [y], color=TEAL, s=36, zorder=3)
            ax.scatter([P], [y], color=ORANGE, s=36, zorder=3)
        ax.set_title(title, fontsize=9, loc="left", color=INK)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0, 0.3)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].set_yticks(range(len(models)), models)
    axes[0].invert_yaxis()
    fig.supxlabel("mean attention of the frozen top-20 heads from the answer position", fontsize=9, color=MUTED)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=TEAL, label="to the agent's name"),
                        Line2D([], [], marker="o", ls="", color=ORANGE, label="to the patient's name")],
               frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 1.06), fontsize=8.5)
    fig.tight_layout()
    os.makedirs(a.figures, exist_ok=True)
    for ext in ("svg", "pdf"):
        fig.savefig(os.path.join(a.figures, f"fig16_otr20_attention.{ext}"), bbox_inches="tight", facecolor="white")


if __name__ == "__main__":
    main()
