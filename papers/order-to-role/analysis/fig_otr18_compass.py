#!/usr/bin/env python
"""OTR-18 compass: where the agent sits relative to the patient, by construction and depth (exploratory, dev).

Inputs: results/otr18ml_*_dev_*.json (role and order axes refitted at each layer on the OTR-17 fitting
families; only evaluation families are used here).

For each model, layer and construction we take the mean agent-minus-patient difference of the name
states along the role coordinate (p_role) and along the order coordinate orthogonal to role
(p_order_perp). Each difference is divided by the pooled within-cell SD of that coordinate at that layer
(cell = construction x name slot), so arrows at different depths are on a common scale even though
the axes are refitted per layer.

Outputs:
  tables/otr18_compass_dev.csv     model, layer, relative depth, construction, role_sep_sd, order_sep_sd,
                                   n_agent, n_patient, sd_role, sd_order
  figures/fig13_otr18_compass_Gemma.svg/pdf/png   one panel, Gemma, all sampled depths (main text)
  figures/fig13_otr18_compass_all.svg/pdf/png     seven panels, one per model (appendix)

Reading the figure: up = the agent comes earlier, right = the agent lies further toward the agent side
of the role direction. Faint arrows are early layers, dark arrows late layers.

The role direction is fitted to separate agents from patients, so some separation is expected by
construction; the informative pattern is the direction of each construction's arrow.

    python papers/order-to-role/analysis/fig_otr18_compass.py --results results --out papers/order-to-role/results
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
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#1F2430", "#7A808C", "#ECE8E0"
CONS = ["active", "passive", "object_cleft", "by_cleft"]
CONS_LABEL = {"active": "Active", "passive": "Passive", "object_cleft": "Object cleft", "by_cleft": "By-cleft"}
COL = {"active": "#4A5160", "passive": "#008C80", "object_cleft": "#2F6FB0", "by_cleft": "#C2551F"}
LABEL_POS = {"active": (-1.5, 20), "by_cleft": (9.5, 17), "passive": (14.5, -19.5), "object_cleft": (11, -6.5)}
SHORT = {"gemma-4-31B-it": "Gemma", "Qwen3.8-27B": "Qwen3.8", "phi-4": "phi-4",
         "Olmo-3.1-32B-Instruct": "OLMo", "granite-4.2-30b": "Granite",
         "Llama-3.3-70B-Instruct": "Llama 70B", "Qwen2.5-72B-Instruct": "Qwen2.5 72B"}
ORDER = ["Gemma", "Qwen3.8", "phi-4", "OLMo", "Granite", "Llama 70B", "Qwen2.5 72B"]
XLAB = "role separation (SD; agent further →)"
YLAB = "order separation (SD; agent earlier ↑)"


def short(model):
    return SHORT.get(model.split("/")[-1], model.split("/")[-1])


def pooled_sd(pts, key):
    resid = []
    for c in CONS:
        for s in ("first_name", "second_name"):
            v = np.array([p[key] for p in pts if p["construction"] == c and p["slot"] == s], dtype=float)
            if len(v):
                resid.extend(v - v.mean())
    return float(np.std(resid))


def compass_rows(d):
    """Agent-minus-patient separation per layer and construction, in pooled within-cell SD units."""
    rows = []
    for layer in sorted(int(x) for x in d["layers"]):
        pts = [p for p in d["by_layer"][str(layer)]["points"] if p["set"] == "eval"]
        sr, so = pooled_sd(pts, "p_role"), pooled_sd(pts, "p_order_perp")
        for c in CONS:
            ag = [p for p in pts if p["construction"] == c and p["role"] == 1]
            pa = [p for p in pts if p["construction"] == c and p["role"] == 0]
            rows.append({
                "model": short(d["model"]), "layer": layer,
                "rel_depth": layer / d["n_layers"], "construction": c,
                "role_sep_sd": (np.mean([p["p_role"] for p in ag]) - np.mean([p["p_role"] for p in pa])) / sr,
                "order_sep_sd": (np.mean([p["p_order_perp"] for p in ag])
                                 - np.mean([p["p_order_perp"] for p in pa])) / so,
                "n_agent": len(ag), "n_patient": len(pa), "sd_role": sr, "sd_order": so})
    return rows


def style():
    plt.rcParams.update({"svg.fonttype": "path", "pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8})


def save(fig, base):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(f"{base}.{ext}", dpi=220 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def panel(ax, rows, title=None, labels=False):
    for c in CONS:
        rc = sorted((r for r in rows if r["construction"] == c), key=lambda r: r["layer"])
        n = len(rc)
        for i, r in enumerate(rc):
            alpha = 0.25 + 0.75 * i / max(n - 1, 1)
            ax.annotate("", xy=(r["role_sep_sd"], r["order_sep_sd"]), xytext=(0, 0),
                        arrowprops=dict(arrowstyle="-|>", color=COL[c], lw=1.0 + 0.8 * (i == n - 1),
                                        alpha=alpha, mutation_scale=8, shrinkA=0, shrinkB=0))
        if labels:
            x, y = LABEL_POS[c]
            ax.text(x, y, CONS_LABEL[c], color=COL[c], fontsize=7.5, ha="center", va="center", fontweight="bold")
    ax.axhline(0, color=GRID, lw=0.8, zorder=0)
    ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    ax.set_xlim(-10, 20)
    ax.set_ylim(-23, 23)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=6.5)
    if title:
        ax.set_title(title, fontsize=8, color=INK, loc="left")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="papers/order-to-role/results")
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.results, "otr18ml_*_dev_*.json")))
    if not files:
        raise SystemExit("no otr18ml_*_dev_*.json files found")
    by_model = {}
    for f in files:
        d = json.load(open(f))
        by_model[short(d["model"])] = compass_rows(d)
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    allrows = [r for m in ORDER if m in by_model for r in by_model[m]]
    with open(os.path.join(a.out, "tables", "otr18_compass_dev.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(allrows[0]))
        w.writeheader()
        for r in allrows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})

    style()
    if "Gemma" in by_model:
        fig, ax = plt.subplots(figsize=(3.3, 3.0))
        panel(ax, by_model["Gemma"], labels=True)
        ax.set_xlabel(XLAB, color=MUTED, fontsize=7.5)
        ax.set_ylabel(YLAB, color=MUTED, fontsize=7.5)
        ax.text(0.99, 0.02, "faint = early layers, dark = late", transform=ax.transAxes, ha="right",
                fontsize=6.5, color=MUTED)
        save(fig, os.path.join(a.out, "figures", "fig13_otr18_compass_Gemma"))

    models = [m for m in ORDER if m in by_model]
    fig, axs = plt.subplots(2, 4, figsize=(7, 3.8))
    axs = axs.ravel()
    for ax, m in zip(axs, models):
        panel(ax, by_model[m], title=m)
    for ax in axs[len(models):]:
        ax.axis("off")
    axs[-1].legend(handles=[Line2D([], [], color=COL[c], lw=2, label=CONS_LABEL[c]) for c in CONS],
                   loc="center", frameon=False, fontsize=7.5, title="construction", title_fontsize=7.5)
    fig.supxlabel(XLAB, color=MUTED, fontsize=7.5)
    fig.supylabel(YLAB, color=MUTED, fontsize=7.5)
    fig.tight_layout()
    save(fig, os.path.join(a.out, "figures", "fig13_otr18_compass_all"))


if __name__ == "__main__":
    main()
