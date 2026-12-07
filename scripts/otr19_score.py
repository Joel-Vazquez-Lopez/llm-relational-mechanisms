#!/usr/bin/env python
"""Score OTR-19 knockout runs against FREEZE_KNOCKOUT.md (claims K1-K4, check K0).

Per model and question, with paired item-level differences and 2,000 bootstrap resamples over name-pair
families (seed 2026):
  margin effect      d_i = (base_i - top_i) - (base_i - rand_i) = rand_i - top_i, rand_i = mean over random sets
  accuracy effect    a_i = [base_i > 0] - [top_i > 0] - mean_j([base_i > 0] - [rand_ij > 0])
  kept share         mean(top) / mean(base) and mean(rand) / mean(base) (descriptive)

Claims (FREEZE_KNOCKOUT.md):
  K1 working question: 95% CI of mean d above zero                       (all seven models)
  K2 ordinary agent question: 95% CI of mean d above zero                (all seven models)
  K3 working question: 95% CI of mean a above zero                       (phi-4 and Qwen3.8 only)
  K4 working question: correct share with the top heads ablated >= .50   (all seven models)
  K5 patient question: 95% CI of mean d above zero                       (all seven models)
  K0 check, not a claim: random ablation changes the working correct share by at most .05.

    python scripts/otr19_score.py --results results/knockout_test1 --out papers/order-to-role/results/tables
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import numpy as np

SHORT = {"gemma-4-31B-it": "Gemma", "Qwen3.8-27B": "Qwen3.8", "phi-4": "phi-4",
         "Olmo-3.1-32B-Instruct": "OLMo", "granite-4.2-30b": "Granite",
         "Llama-3.3-70B-Instruct": "Llama 70B", "Qwen2.5-72B-Instruct": "Qwen2.5 72B"}
ORDER = list(SHORT.values())
K3_MODELS = {"phi-4", "Qwen3.8"}  # FREEZE_KNOCKOUT.md: only where the dev interval excluded zero
SCORER_VERSION = "1.1.0"


def fam_ci(fams, vals, n_boot=2000, seed=2026):
    by = {}
    for f, v in zip(fams, vals):
        by.setdefault(f, []).append(v)
    keys = sorted(by)
    sums = np.array([sum(by[k]) for k in keys])
    cnts = np.array([len(by[k]) for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.mean(vals)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def score_run(d):
    m = SHORT.get(d["model"].split("/")[-1], d["model"])
    recs = d["records"]
    fams = [r["family_id"] for r in recs]
    out = {"model": m, "split": d["split"], "n_items": len(recs), "n_families": len(set(fams))}
    for q in ("working", "normal", "patient"):
        base = np.array([r[q]["baseline"] for r in recs])
        top = np.array([r[q]["top"] for r in recs])
        rnd = np.array([np.mean(r[q]["random"]) for r in recs])
        rnd_acc = np.array([np.mean([x > 0 for x in r[q]["random"]]) for r in recs])
        dm = rnd - top
        da = (base > 0).astype(float) - (top > 0) - ((base > 0).astype(float) - rnd_acc)
        est, lo, hi = fam_ci(fams, dm)
        aest, alo, ahi = fam_ci(fams, da)
        out[q] = {"acc_base": float((base > 0).mean()), "acc_top": float((top > 0).mean()), "acc_random": float(rnd_acc.mean()),
                  "kept_top": float(top.mean() / base.mean()), "kept_random": float(rnd.mean() / base.mean()),
                  "margin_effect": est, "margin_effect_ci": [lo, hi], "acc_effect": aest, "acc_effect_ci": [alo, ahi]}
    w, n = out["working"], out["normal"]
    verdict = lambda ok: "PASS" if ok else "FAIL"
    out["K1"] = verdict(w["margin_effect_ci"][0] > 0)
    out["K2"] = verdict(n["margin_effect_ci"][0] > 0)
    out["K3"] = verdict(w["acc_effect_ci"][0] > 0) if m in K3_MODELS else "not claimed"
    out["K4"] = verdict(w["acc_top"] >= 0.50)
    out["K5"] = verdict(out["patient"]["margin_effect_ci"][0] > 0)
    out["K0_check"] = "ok" if abs(w["acc_base"] - w["acc_random"]) <= 0.05 else "exceeds .05"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results/knockout_test1")
    ap.add_argument("--out", default="papers/order-to-role/results/tables")
    a = ap.parse_args()
    runs = [score_run(json.load(open(f))) for f in sorted(glob.glob(os.path.join(a.results, "otr19_*.json")))]
    runs.sort(key=lambda r: ORDER.index(r["model"]) if r["model"] in ORDER else 99)
    if not runs:
        raise SystemExit("no otr19_*.json files found")
    split = runs[0]["split"]
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for r in runs:
        for q in ("working", "normal", "patient"):
            x = r[q]
            rows.append({"model": r["model"], "question": q, "n_items": r["n_items"], "n_families": r["n_families"],
                         "acc_base": x["acc_base"], "acc_top": x["acc_top"], "acc_random": x["acc_random"],
                         "kept_top": x["kept_top"], "kept_random": x["kept_random"],
                         "margin_effect": x["margin_effect"], "margin_lo": x["margin_effect_ci"][0],
                         "margin_hi": x["margin_effect_ci"][1], "acc_effect": x["acc_effect"],
                         "acc_lo": x["acc_effect_ci"][0], "acc_hi": x["acc_effect_ci"][1]})
    with open(os.path.join(a.out, f"knockout_{split}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    verdicts = {r["model"]: {k: r[k] for k in ("K1", "K2", "K3", "K4", "K5", "K0_check")} for r in runs}
    json.dump({"scorer_version": SCORER_VERSION, "split": split, "verdicts": verdicts},
              open(os.path.join(a.out, f"knockout_{split}_verdicts.json"), "w"), indent=1)
    for r in runs:
        w = r["working"]
        print(f"{r['model']:12s} working acc {w['acc_base']:.2f} -> top {w['acc_top']:.2f} / rand {w['acc_random']:.2f}; "
              f"kept top {w['kept_top']:.2f} rand {w['kept_random']:.2f} | K1 {r['K1']} K2 {r['K2']} K3 {r['K3']} "
              f"K4 {r['K4']} K5 {r['K5']} K0 {r['K0_check']}")


if __name__ == "__main__":
    main()
