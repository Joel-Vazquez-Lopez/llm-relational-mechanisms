#!/usr/bin/env python
"""OTR-18 analysis: name-state geometry along the OTR-17 role/order axes (exploratory, dev).

Inputs: results/otr18_*_dev_*.json. Outputs:
  tables/otr18_edit_sizes_dev.csv   per model x construction x name slot (evaluation families only):
      role separation   mean p_role(agent) - mean p_role(patient)
      swap_role_norm    mean |coordinate change| under the OTR-17 rank-1 role swap (= full-space edit norm)
      swap_order_norm   the same for the order swap
      reference_norm    mean full-space norm of the OTR-17 reference edit
      role_share_of_ref swap_role_norm / reference_norm (how much of the reference edit the role swap is)
  figures/fig11_otr18_geometry_<model>.svg/pdf/png
      rows = constructions, columns = first / second name; x = role coordinate, y = order coordinate
      (orthogonalised against role); evaluation states only, colour = role.
  figures/fig11_otr18_edit_sizes.svg/pdf/png   swap_role_norm vs reference_norm by construction, all models.

    python papers/order-to-role/analysis/fig_otr18_geometry.py --results results --out papers/order-to-role/results
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#1F2430", "#7A808C", "#ECE8E0"
AGENT, PATIENT, REF = "#008C80", "#C2551F", "#CFCAC0"
CONS = ["active", "passive", "object_cleft", "by_cleft"]
CONS_LABEL = {"active": "Active", "passive": "Passive", "object_cleft": "Object cleft", "by_cleft": "By-cleft"}
SLOT_LABEL = {"first_name": "First name", "second_name": "Second name"}
SHORT = {"gemma-4-31B-it": "Gemma", "Qwen3.8-27B": "Qwen3.8", "phi-4": "phi-4",
         "Olmo-3.1-32B-Instruct": "OLMo", "granite-4.2-30b": "Granite",
         "Llama-3.3-70B-Instruct": "Llama 70B", "Qwen2.5-72B-Instruct": "Qwen2.5 72B"}
ORDER = ["Gemma", "Qwen3.8", "phi-4", "OLMo", "Granite", "Llama 70B", "Qwen2.5 72B"]


def short(model):
    return SHORT.get(model.split("/")[-1], model.split("/")[-1])


def style():
    plt.rcParams.update({"svg.fonttype": "path", "pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8.5})


def save(fig, base):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(f"{base}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def table(d):
    rows = []
    pts = [p for p in d["points"] if p["set"] == "eval"]
    for c in CONS:
        for s in ("first_name", "second_name"):
            ps = [p for p in pts if p["construction"] == c and p["slot"] == s]
            es = [e[s] for e in d["edits"] if e["construction"] == c]
            ag = [p["p_role"] for p in ps if p["role"] == 1]
            pa = [p["p_role"] for p in ps if p["role"] == 0]
            sr = float(np.mean([e["swap_role_k1_norm"] for e in es]))
            rn = float(np.mean([e["reference_norm"] for e in es]))
            rows.append({"model": short(d["model"]), "layer": d["layer"], "construction": c, "slot": s,
                         "role_of_this_name": "agent" if ag and not pa else ("patient" if pa and not ag else "mixed"),
                         "mean_p_role": float(np.mean([p["p_role"] for p in ps])),
                         "swap_role_norm": sr, "swap_order_norm": float(np.mean([e["swap_order_norm"] for e in es])),
                         "reference_norm": rn, "role_share_of_ref": sr / rn if rn else float("nan"),
                         "ref_dcoord_role": float(np.mean([e["reference_dcoord_role"] for e in es])),
                         "n_states": len(ps), "cos_role_order": d["cosines"]["cos_role_order"]})
    return rows


def scatter(d, base):
    style()
    pts = [p for p in d["points"] if p["set"] == "eval"]
    fig, axes = plt.subplots(len(CONS), 2, figsize=(5.2, 7.2), sharex=True, sharey=True)
    xs = [p["p_role"] for p in pts]
    ys = [p["p_order_perp"] for p in pts]
    pad = lambda a: (min(a) - 0.08 * (max(a) - min(a)), max(a) + 0.08 * (max(a) - min(a)))  # noqa: E731
    for i, c in enumerate(CONS):
        for j, s in enumerate(("first_name", "second_name")):
            ax = axes[i, j]
            for role, col in ((0, PATIENT), (1, AGENT)):
                q = [p for p in pts if p["construction"] == c and p["slot"] == s and p["role"] == role]
                ax.scatter([p["p_role"] for p in q], [p["p_order_perp"] for p in q], s=9, color=col, alpha=0.55,
                           linewidths=0, zorder=3)
            ax.axvline(0, color="#B9B4AA", lw=0.7, zorder=1)
            ax.grid(color=GRID, lw=0.6, zorder=0)
            ax.set_xlim(*pad(xs))
            ax.set_ylim(*pad(ys))
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(colors=MUTED, length=0, labelsize=7)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            if i == 0:
                ax.set_title(SLOT_LABEL[s], fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(CONS_LABEL[c], fontsize=8.5, color=INK)
    fig.supxlabel("Role coordinate (agent →)", fontsize=8.5, color=MUTED)
    fig.supylabel("Order coordinate, orthogonal to role", fontsize=8.5, color=MUTED, x=-0.02)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=5) for c in (AGENT, PATIENT)]
    fig.legend(handles, ["agent", "patient"], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.02))
    fig.suptitle(f"{short(d['model'])}, layer {d['layer']} (held-out name pairs; cos(role, order) = "
                 f"{d['cosines']['cos_role_order']:.2f})", fontsize=8, color=MUTED, y=1.05)
    fig.tight_layout()
    save(fig, base)


def edit_sizes(rows, base):
    style()
    models = [m for m in ORDER if any(r["model"] == m for r in rows)] or sorted({r["model"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    for ax, s in zip(axes, ("first_name", "second_name")):
        y = np.arange(len(models))[::-1]
        h = 0.18
        for k, c in enumerate(CONS):
            vals = [next((r["role_share_of_ref"] for r in rows if r["model"] == m and r["construction"] == c
                          and r["slot"] == s), np.nan) for m in models]
            ax.barh(y + (1.5 - k) * h, vals, height=h * 0.9, color=[AGENT, "#6BB8AE", "#9FCFC8", "#C9E5E1"][k],
                    edgecolor="none", label=CONS_LABEL[c], zorder=3)
        ax.set_title(SLOT_LABEL[s], loc="left", fontsize=9.5, color=INK, weight="bold")
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED, length=0)
        ax.set_xlabel("Role-swap edit size / reference edit size", fontsize=8.5, color=MUTED)
    axes[0].set_yticks(np.arange(len(models))[::-1], models, color=INK)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.55, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, base)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="papers/order-to-role/results")
    a = p.parse_args()
    files = sorted(glob.glob(os.path.join(a.results, "otr18_*_dev_*.json")))
    if not files:
        raise SystemExit("no otr18_*_dev_*.json files found")
    latest = {}
    for f in files:  # keep the newest file per model
        latest[json.load(open(f))["model"]] = f
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    rows = []
    for model, f in latest.items():
        d = json.load(open(f))
        rows += table(d)
        scatter(d, os.path.join(a.out, "figures", f"fig11_otr18_geometry_{short(model).replace(' ', '_')}"))
    with open(os.path.join(a.out, "tables", "otr18_edit_sizes_dev.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    edit_sizes(rows, os.path.join(a.out, "figures", "fig11_otr18_edit_sizes"))
    print(f"{len(latest)} model(s); wrote table and figures to {a.out}")


if __name__ == "__main__":
    main()
