#!/usr/bin/env python
"""Derived tables for numbers the manuscript cites that had no table of their own.

  test0_head_flips.csv     C5 on test0 (frozen comparison: transfer.by_k["20"], all_items vs random_same_layers,
                           as in scripts/otr_freeze_score.py): repair and the share of items initially preferring
                           the wrong name whose next-token preference switches to the correct one, per model and set.
  otr16_mediation_dev.csv  OTR-16, all seven models (development): repair from patching only "by", and the share of
                           that repair carried through the frozen 20 heads, lost when they are held, and carried through
                           random heads; computed by OTR-16 on items meeting its by-effect threshold.
  otr17_summary_dev.csv    OTR-17 at the frozen role layer (development, evaluation families): share of the whole-state
                           swap recovered by swapping only the role direction (k=1), the order direction and random
                           directions, plus the role/order cosine and the read-out accuracy where role and order differ.

    python papers/order-to-role/analysis/paper_numbers.py --results results --out papers/order-to-role/results/tables
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re

import numpy as np

SHORT = {"gemma-4-31B-it": "Gemma", "Qwen3.8-27B": "Qwen3.8", "phi-4": "phi-4",
         "Olmo-3.1-32B-Instruct": "OLMo", "granite-4.2-30b": "Granite",
         "Llama-3.3-70B-Instruct": "Llama 70B", "Qwen2.5-72B-Instruct": "Qwen2.5 72B"}
ORDER = list(SHORT.values())


def short(model):
    return SHORT.get(model.split("/")[-1], model)


def write(path, rows):
    rows = sorted(rows, key=lambda r: (ORDER.index(r["model"]) if r["model"] in ORDER else 99, str(r.get("set", ""))))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print("wrote", path, len(rows), "rows")


def head_flips(results):
    rows = []
    for f in sorted(glob.glob(os.path.join(results, "otr09_*_test0*.json"))):
        d = json.load(open(f))
        tr = ((d.get("transfer") or {}).get("by_k") or {}).get("20")
        if not tr:
            continue
        m = re.search(r"_test0_?([a-z\-]*)_\d{8}T", os.path.basename(f))
        top, rnd = tr.get("all_items", {}), tr.get("random_same_layers", {})
        rows.append({"model": short(d["model"]), "set": (m.group(1) if m and m.group(1) else "core"),
                     "top20_repair": top.get("repair"), "random20_repair": rnd.get("repair"),
                     "top20_flip_to_correct": top.get("flip_to_correct"),
                     "random20_flip_to_correct": rnd.get("flip_to_correct"),
                     "n_items": len(top.get("items", [])), "file": os.path.basename(f)})
    return rows


def mediation(results):
    rows = []
    for f in sorted(glob.glob(os.path.join(results, "otr16_*_dev_*.json"))):
        d = json.load(open(f))
        s = d["summary"]["all"]
        rows.append({"model": short(d["model"]), "by_layer": d["by_layer"], "by_repair": s.get("by_repair"),
                     "through_heads": s.get("mediated"), "lost_heads_held": s.get("blocked"),
                     "through_random": s.get("mediated_random"), "n_items": d["n_items"],
                     "n_in_shares": d["n_in_shares"], "min_by_effect": d["min_by_effect"],
                     "file": os.path.basename(f)})
    return rows


def otr17(results):
    rows = []
    for f in sorted(glob.glob(os.path.join(results, "otr17_*_dev_*.json"))):
        d = json.load(open(f))
        r = d["results"][str(d["role_layer"])]
        s = r["summary"]
        rnd = [s[k]["share_of_reference"] for k in s if k.startswith("swap_random_k1_")]
        rows.append({"model": short(d["model"]), "role_layer": d["role_layer"],
                     "share_role_k1": s["swap_role_k1"]["share_of_reference"],
                     "share_role_k1_lo": s["swap_role_k1"]["share_ci95"][0],
                     "share_role_k1_hi": s["swap_role_k1"]["share_ci95"][1],
                     "share_order": s["swap_order"]["share_of_reference"],
                     "share_random_k1_mean": float(np.mean(rnd)) if rnd else None,
                     "share_random_k1_max_abs": float(np.max(np.abs(rnd))) if rnd else None,
                     "cos_role_order": r["cosines"]["role_order"],
                     "readout_role_acc_role_ne_order": r["readout_role_direction"]["accuracy_role_ne_order"],
                     "n_eval_prompts": r["n_eval_prompts"], "file": os.path.basename(f)})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="papers/order-to-role/results/tables")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    write(os.path.join(a.out, "test0_head_flips.csv"), head_flips(a.results))
    write(os.path.join(a.out, "otr16_mediation_dev.csv"), mediation(a.results))
    write(os.path.join(a.out, "otr17_summary_dev.csv"), otr17(a.results))


if __name__ == "__main__":
    main()
