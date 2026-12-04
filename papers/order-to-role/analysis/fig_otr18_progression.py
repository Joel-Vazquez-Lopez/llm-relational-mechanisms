#!/usr/bin/env python
"""OTR-18 progression: how name states separate by role across depth (exploratory, dev).

Inputs: results/otr18ml_*_dev_*.json (axes refitted at each layer on the OTR-17 fitting families).
Outputs:
  tables/otr18_progression_dev.csv   per model x layer x construction x slot (evaluation families):
      mean role coordinate and role separation d' = (mean agent - mean patient) / pooled SD, where a
      construction-slot cell holds both roles across sentences only for second names in role-varying cells;
      plus a per-layer summary: second-name separation agent vs patient (pooled over constructions)
  figures/fig12_otr18_progression_<model>.svg/pdf/png
      one panel per layer (left to right = deeper): x = role coordinate, y = order coordinate (orthogonal
      to role); evaluation states only; colour = role; marker = construction.
  figures/fig12_otr18_progression_summary.svg/pdf/png
      second-name role separation (d') against relative depth, one line per model.

    python papers/order-to-role/analysis/fig_otr18_progression.py --results results --out papers/order-to-role/results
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
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#1F2430", "#7A808C", "#ECE8E0"
AGENT, PATIENT = "#008C80", "#C2551F"
CONS = ["active", "passive", "object_cleft", "by_cleft"]
MARK = {"active": "o", "passive": "s", "object_cleft": "^", "by_cleft": "D"}
CONS_LABEL = {"active": "active", "passive": "passive", "object_cleft": "object cleft", "by_cleft": "by-cleft"}
SHORT = {"gemma-4-31B-it": "Gemma", "Qwen3.8-27B": "Qwen3.8", "phi-4": "phi-4",
         "Olmo-3.1-32B-Instruct": "OLMo", "granite-4.2-30b": "Granite",
         "Llama-3.3-70B-Instruct": "Llama 70B", "Qwen2.5-72B-Instruct": "Qwen2.5 72B"}
ORDER = ["Gemma", "Qwen3.8", "phi-4", "OLMo", "Granite", "Llama 70B", "Qwen2.5 72B"]
LINE = {"Gemma": "#257de0", "Qwen3.8": "#f47230", "phi-4": "#00b894", "OLMo": "#f2a600", "Granite": "#ee7fac",
        "Llama 70B": "#008a17", "Qwen2.5 72B": "#6a4ce2"}


def short(model):
    return SHORT.get(model.split("/")[-1], model.split("/")[-1])


def style():
    plt.rcParams.update({"svg.fonttype": "path", "pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8.5})


def save(fig, base):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(f"{base}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def dprime(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    sd = np.sqrt(0.5 * (a.var(ddof=1) + b.var(ddof=1)))
    return float((a.mean() - b.mean()) / sd) if sd > 0 else float("nan")


def rows_for(d):
    out = []
    for L in d["layers"]:
        blk = d["by_layer"][str(L)]
        pts = [p for p in blk["points"] if p["set"] == "eval"]
        second = [p for p in pts if p["slot"] == "second_name"]
        sep = dprime([p["p_role"] for p in second if p["role"] == 1], [p["p_role"] for p in second if p["role"] == 0])
        for c in CONS:
            for s in ("first_name", "second_name"):
                q = [p for p in pts if p["construction"] == c and p["slot"] == s]
                out.append({"model": short(d["model"]), "layer": L, "rel_depth": L / d["n_layers"],
                            "construction": c, "slot": s, "role": q[0]["role"] if q else None,
                            "mean_p_role": float(np.mean([p["p_role"] for p in q])) if q else float("nan"),
                            "second_name_dprime": sep,
                            "readout_role_ne_order": blk["readout_check"]["accuracy_role_ne_order"],
                            "cos_role_order": blk["cosines"]["cos_role_order"], "n": len(q)})
    return out


def panels(d, base):
    style()
    Ls = sorted(d["layers"])
    fig, axes = plt.subplots(1, len(Ls), figsize=(1.75 * len(Ls) + 0.6, 2.6), squeeze=False)
    for ax, L in zip(axes[0], Ls):
        pts = [p for p in d["by_layer"][str(L)]["points"] if p["set"] == "eval"]
        for c in CONS:
            for role, col in ((0, PATIENT), (1, AGENT)):
                q = [p for p in pts if p["construction"] == c and p["role"] == role]
                ax.scatter([p["p_role"] for p in q], [p["p_order_perp"] for p in q], s=7, marker=MARK[c],
                           color=col, alpha=0.5, linewidths=0, zorder=3)
        ax.axvline(0, color="#B9B4AA", lw=0.6, zorder=1)
        ax.set_title(f"L{L} ({100 * L / d['n_layers']:.0f}%)", fontsize=8.5, color=INK)
        ax.grid(color=GRID, lw=0.5, zorder=0)
        ax.tick_params(colors=MUTED, length=0, labelsize=6.5)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0][0].set_ylabel("order coordinate", fontsize=8, color=MUTED)
    fig.supxlabel("role coordinate (agent →), axes refitted at each layer", fontsize=8, color=MUTED, y=-0.02)
    h = [plt.Line2D([], [], marker="o", ls="", color=c, ms=5) for c in (AGENT, PATIENT)]
    h += [plt.Line2D([], [], marker=MARK[c], ls="", color=MUTED, ms=5) for c in CONS]
    fig.legend(h, ["agent", "patient"] + [CONS_LABEL[c] for c in CONS], loc="upper center", ncol=6,
               frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.13))
    fig.suptitle(f"{short(d['model'])}: name states across depth (held-out name pairs)", fontsize=8.5,
                 color=MUTED, y=1.2)
    fig.tight_layout()
    save(fig, base)


def summary(rows, base):
    style()
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    models = [m for m in ORDER if any(r["model"] == m for r in rows)] or sorted({r["model"] for r in rows})
    for m in models:
        pts = sorted({(r["rel_depth"], r["second_name_dprime"]) for r in rows if r["model"] == m})
        ax.plot([100 * x for x, _ in pts], [y for _, y in pts], marker="o", ms=4, lw=1.8,
                color=LINE.get(m, INK), label=m)
    ax.set_xlabel("depth in the network (%)", color=MUTED)
    ax.set_ylabel("role separation of second names (d′)", color=MUTED)
    ax.grid(color=GRID, lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    save(fig, base)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="papers/order-to-role/results")
    a = p.parse_args()
    latest = {}
    for f in sorted(glob.glob(os.path.join(a.results, "otr18ml_*_dev_*.json"))):
        latest[json.load(open(f))["model"]] = f
    if not latest:
        raise SystemExit("no otr18ml_*_dev_*.json files found")
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "figures"), exist_ok=True)
    rows = []
    for model, f in latest.items():
        d = json.load(open(f))
        rows += rows_for(d)
        panels(d, os.path.join(a.out, "figures", f"fig12_otr18_progression_{short(model).replace(' ', '_')}"))
    with open(os.path.join(a.out, "tables", "otr18_progression_dev.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary(rows, os.path.join(a.out, "figures", "fig12_otr18_progression_summary"))
    print(f"{len(latest)} model(s); wrote table and figures to {a.out}")


if __name__ == "__main__":
    main()
