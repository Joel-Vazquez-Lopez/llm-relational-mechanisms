#!/usr/bin/env python
"""OTR-17 figure: a single role direction moves the answer, mainly in passives and clefts (exploratory, dev).

For each model, at its frozen role layer, the mean movement of the answer margin toward the other name
(logits; -delta) under three edits of both name states, evaluated on held-out name-pair families:
  reference   whole-state swap with the role-swapped partner sentence (same names, same order, other role)
  role (k=1)  swap only the fitted rank-1 role direction between the two names
  order       swap only the fitted order direction
Split by construction: plain actives (first name = agent) vs passives and clefts.
Intervals: 2,000 family-bootstrap resamples, seed 2026.

    python papers/order-to-role/analysis/fig_otr17_role_direction.py --results results \
        --out papers/order-to-role/results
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
import numpy as np  # noqa: E402

INK, MUTED, GRID, REF = "#1F2430", "#7A808C", "#ECE8E0", "#CFCAC0"
ROLE, ORDER = "#008C80", "#C2551F"  # validated pair (CVD dE 13.1, both >= 3:1 on white)
SEED, NBOOT = 2026, 2000
ORDER_MODELS = ["Gemma", "Qwen3.8", "phi-4", "OLMo", "Granite", "Llama 70B", "Qwen2.5 72B"]
SHORT = {"gemma-4-31B-it": "Gemma", "Qwen3.8-27B": "Qwen3.8", "phi-4": "phi-4",
         "Olmo-3.1-32B-Instruct": "OLMo", "granite-4.2-30b": "Granite",
         "Llama-3.3-70B-Instruct": "Llama 70B", "Qwen2.5-72B-Instruct": "Qwen2.5 72B"}
GROUPS = {"Plain actives": ("active",), "Passives and clefts": ("passive", "object_cleft", "by_cleft")}
EDITS = [("reference", "whole state (reference)"), ("swap_role_k1", "role direction only"),
         ("swap_order", "order direction only")]


def family_ci(items, key, rng):
    fam = {}
    for x in items:
        fam.setdefault(x["family_id"], []).append(-(x[key] - x["ld"]))
    means = np.array([np.mean(v) for v in fam.values()])
    boots = [rng.choice(means, len(means)).mean() for _ in range(NBOOT)]
    return float(means.mean()), *np.percentile(boots, [2.5, 97.5]).tolist()


def collect(results_dir):
    rows = []
    for f in sorted(glob.glob(os.path.join(results_dir, "otr17_*_dev_*.json"))):
        d = json.load(open(f))
        name = SHORT[d["model"].split("/")[-1]]
        items = d["results"][str(d["role_layer"])]["items"]
        for g, cons in GROUPS.items():
            sub = [x for x in items if x["construction"] in cons]
            for key, _ in EDITS:
                m, lo, hi = family_ci(sub, key, np.random.default_rng(SEED))
                rows.append({"model": name, "layer": d["role_layer"], "group": g, "edit": key,
                             "movement": m, "lo": lo, "hi": hi, "n_items": len(sub), "file": os.path.basename(f)})
    return rows


def plot(rows, path_base):
    plt.rcParams.update({"svg.fonttype": "path", "font.family": "DejaVu Sans", "font.size": 9,
                         "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), sharex=True, sharey=True)
    get = {(r["model"], r["group"], r["edit"]): r for r in rows}
    ys = np.arange(len(ORDER_MODELS))[::-1]
    h = 0.24
    xmax = max(r["hi"] for r in rows) * 1.05
    for ax, g in zip(axes, GROUPS):
        for i, m in enumerate(ORDER_MODELS):
            y = ys[i]
            ref = get[(m, g, "reference")]["movement"]
            ax.barh(y + h, ref, height=h * 0.9, color=REF, edgecolor="none", zorder=2)
            for j, (key, col) in enumerate((("swap_role_k1", ROLE), ("swap_order", ORDER))):
                r = get[(m, g, key)]
                yy = y - j * h
                ax.barh(yy, r["movement"], height=h * 0.9, color=col, edgecolor="none", zorder=3)
                ax.plot([r["lo"], r["hi"]], [yy, yy], color=INK, lw=0.8, zorder=4)
        ax.axvline(0, color="#B9B4AA", lw=0.8, zorder=1)
        ax.set_title(g, loc="left", fontsize=10, color=INK, weight="bold")
        ax.set_xlim(min(-1.5, min(r["lo"] for r in rows) * 1.1), xmax)
        ax.grid(axis="x", color=GRID, lw=0.7, zorder=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color("#B9B4AA")
        ax.tick_params(colors=MUTED, length=0)
        ax.set_xlabel("Answer moves toward the other name (logits)", color=MUTED, fontsize=8.5)
    axes[0].set_yticks(ys, ORDER_MODELS, color=INK)
    axes[0].text(0.98, 1.0, "first name is the agent", transform=axes[0].transAxes,
                 ha="right", va="bottom", fontsize=7.5, color=MUTED)
    axes[1].text(0.98, 1.0, "agent marked by the construction", transform=axes[1].transAxes,
                 ha="right", va="bottom", fontsize=7.5, color=MUTED)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (REF, ROLE, ORDER)]
    fig.legend(handles, [e[1] for e in EDITS], loc="lower center", ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.55, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("svg", "pdf", "png"):
        fig.savefig(f"{path_base}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="papers/order-to-role/results")
    a = p.parse_args()
    rows = collect(a.results)
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    with open(os.path.join(a.out, "tables", "otr17_by_construction_dev.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(rows, os.path.join(a.out, "figures", "fig10_otr17_role_direction"))


if __name__ == "__main__":
    main()
