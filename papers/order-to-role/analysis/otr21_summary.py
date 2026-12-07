#!/usr/bin/env python
"""OTR-21 summary table (exploratory, development data): faithfulness of the frozen answer-position heads.

For each model and scope: the share of the full model's margin that mean-ablating every head in the scope
removes ("none"), and the faithfulness (M(keep top) - M(none)) / (M(full) - M(none)) of the frozen top-20
heads and of random 20-head keep-sets, for the working, normal and patient questions and for the gap
working - failing, with family-bootstrap intervals (computed by scripts/otr21_faithfulness.py).
Faithfulness is only interpretable where "none" removes a substantial part of the margin; the table marks
cells where it removes less than half.

    python papers/order-to-role/analysis/otr21_summary.py --results results/faithfulness_dev \
        --tables papers/order-to-role/results/tables
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

SHORT = {"gemma-4-31B-it": "Gemma", "Qwen3.8-27B": "Qwen3.8", "phi-4": "phi-4", "Olmo-3.1-32B-Instruct": "OLMo",
         "granite-4.2-30b": "Granite", "Llama-3.3-70B-Instruct": "Llama 70B", "Qwen2.5-72B-Instruct": "Qwen2.5 72B"}
ORDER = list(SHORT.values())
QS = ("working", "normal", "patient", "gap")
SCOPES = ("from_first", "head_layers")
MIN_REMOVED = 0.5


def load(results):
    runs = {}
    for f in sorted(glob.glob(os.path.join(results, "otr21_*.json"))):
        r = json.load(open(f))
        runs[SHORT[r["model"].split("/")[1]]] = r  # latest file per model wins
    return runs


def rows(runs):
    out = []
    for m in ORDER:
        if m not in runs:
            continue
        r = runs[m]
        for s in SCOPES:
            for q in QS:
                c = r["summary"][s][q]
                mm = c["top"]["mean_margin"]
                removed = (mm["base"] - mm["none"]) / mm["base"] if abs(mm["base"]) > 1e-6 else float("nan")
                out.append({"model": m, "scope": s, "question": q, "n_scope_heads": r["scope_n_heads"][s],
                            "margin_full": mm["base"], "margin_none": mm["none"], "margin_keep_top": mm["top"],
                            "margin_keep_random": c["random"]["mean_margin"]["random"], "share_removed_by_none": removed,
                            "faith_top": c["top"]["faithfulness"], "faith_top_lo": c["top"]["ci"][0],
                            "faith_top_hi": c["top"]["ci"][1], "faith_random": c["random"]["faithfulness"],
                            "faith_random_lo": c["random"]["ci"][0], "faith_random_hi": c["random"]["ci"][1],
                            "interpretable": removed >= MIN_REMOVED, "n_eval": r["n_eval"], "n_families": r["n_families"]})
    return out


def tex(rs):
    get = {(x["model"], x["scope"], x["question"]): x for x in rs}

    def cell(m, s, q, key="faith_top"):
        x = get[(m, s, q)]
        v = f"{x[key]:.2f}"
        return v if x["interpretable"] else f"({v})"

    lines = [
        r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
        r" & Removed & \multicolumn{3}{c}{Top-20 kept} & Random \\", r"\cmidrule(lr){3-5}",
        r"Model & by ablation & Working & Patient & Gap & kept \\", r"\midrule"]
    for m in ORDER:
        if (m, "from_first", "working") not in get:
            continue
        rnd = max(get[(m, "from_first", q)]["faith_random"] for q in QS)
        lines.append(f"{m} & {get[(m, 'from_first', 'working')]['share_removed_by_none']:.2f} & "
                     f"{cell(m, 'from_first', 'working')} & {cell(m, 'from_first', 'patient')} & "
                     f"{cell(m, 'from_first', 'gap')} & {rnd:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Faithfulness of the frozen top-20 heads (exploratory, development data). At the answer "
              r"position, every head from the first frozen-head layer to the last layer is mean-ablated except the "
              r"kept ones. \emph{Removed}: share of the working-question margin lost when all of them are ablated. "
              r"Faithfulness $=(M_\text{kept}-M_\text{none})/(M_\text{full}-M_\text{none})$ for the working and patient "
              r"questions and the working--failing gap; values above 1 mean the kept heads give a larger margin than "
              r"the full model. Random: the largest value for 20 random heads over the four measures. Parentheses: "
              r"ablating all heads removes less than half of the margin, so the ratio is unstable. Qwen3.8 has "
              r"full attention only in every fourth layer, so its scope contains five layers.}",
              r"\label{tab:faithfulness}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results/faithfulness_dev")
    ap.add_argument("--tables", default="papers/order-to-role/results/tables")
    a = ap.parse_args()
    rs = rows(load(a.results))
    os.makedirs(a.tables, exist_ok=True)
    with open(os.path.join(a.tables, "otr21_faithfulness_dev.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)
    with open(os.path.join(a.tables, "a_faithfulness.tex"), "w") as f:
        f.write(tex(rs))
    print(tex(rs))


if __name__ == "__main__":
    main()
