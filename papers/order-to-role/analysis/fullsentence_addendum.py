#!/usr/bin/env python
"""Full-sentence addendum (docs/order_to_role/FREEZE_FULLSENTENCE.md): FS1-FS3 per model.

Pairs every full-sentence generation file with the one-name file of the same model, split and question
(items matched by item_id) and reports, with 2,000 family-bootstrap resamples (seed 2026, the frozen
scorer's item_mean_test):
  FS1  failing-question accuracy, full sentence minus one name (paired); verdict vs the frozen predictions
  FS2  share of full-sentence failing replies "<patient> ... was ... by <agent>" (descriptive)
  FS3  working-question accuracy with full sentences (descriptive; expected >= .90)

    python papers/order-to-role/analysis/fullsentence_addendum.py --fs-dir results/fullsentence_test0 \
        --onename-dir results --split test0
    python papers/order-to-role/analysis/fullsentence_addendum.py --fs-dir results --onename-dir results --split dev
"""
from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import json
import os
import random
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
FS_INSTR, ONE_INSTR = "Answer with a full sentence.", "Reply with one name only."
FAIL_T, WORK_T = "Who was someone {past} by?", "Who was the {ing} done by?"
PRED = {"google/gemma-4-31B-it": "PASS", "Qwen/Qwen3.8-27B": "PASS", "microsoft/phi-4": "PASS",
        "allenai/Olmo-3.1-32B-Instruct": "no gain", "ibm-granite/granite-4.2-30b": "no gain",
        "meta-llama/Llama-3.3-70B-Instruct": "none", "Qwen/Qwen2.5-72B-Instruct": "none"}
MAIN = {"active", "passive", "object_cleft", "by_cleft"}


def _scorer():
    spec = importlib.util.spec_from_file_location("ofs", ROOT / "scripts" / "otr_freeze_score.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


S = _scorer()


def agent_patient(item_id):
    a, p = item_id.split(":")[0].split(">")
    return a, p


def statement_form(output, item_id):
    """True if the reply has the form '<patient> ... was ... by <agent>'."""
    a, p = agent_patient(item_id)
    return re.match(rf"\W*{re.escape(p)}\b.*\bwas\b.*\bby\s+{re.escape(a)}\b", output.strip(), re.S) is not None


def index(dirs, split):
    """(model, question_template, instruction) -> newest file, over generation files of this split."""
    out = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, f"otrgen_*_{split}_q-*.json"))):
            try:
                D = json.load(open(f))
            except (OSError, ValueError):
                continue
            if D.get("question_role") != "agent" or D.get("stimuli", "otr") != "otr":
                continue
            key = (D["model"], D.get("question_template", ""), D.get("instruction", ""))
            if key not in out or os.path.basename(f).rsplit("_", 1)[-1] > os.path.basename(out[key]).rsplit("_", 1)[-1]:
                out[key] = f
    return out


def rows_of(path):
    return {r["item_id"]: r for r in json.load(open(path))["rows"] if r["construction"] in MAIN}


def analyse(fs_dir, one_dir, split, seed=S.SEED):
    fs, one = index([fs_dir], split), index([one_dir], split)
    models = sorted({m for (m, t, i) in fs if i == FS_INSTR})
    table, unmatched = [], {}
    for m in models:
        r = {"model": m, "split": split, "prediction": PRED.get(m, "none")}
        ff, fo = fs.get((m, FAIL_T, FS_INSTR)), one.get((m, FAIL_T, ONE_INSTR))
        wf = fs.get((m, WORK_T, FS_INSTR))
        if ff and fo:
            A, B = rows_of(ff), rows_of(fo)
            ids = sorted(set(A) & set(B))
            items = [(S.family_of(i), float(bool(A[i]["correct"])) - float(bool(B[i]["correct"]))) for i in ids]
            est, (lo, hi), n, nf = S.item_mean_test(items, np.random.default_rng(seed))
            r.update(fs1_full=float(np.mean([bool(A[i]["correct"]) for i in ids])),
                     fs1_one=float(np.mean([bool(B[i]["correct"]) for i in ids])),
                     fs1_diff=est, fs1_lo=lo, fs1_hi=hi, fs1_items=n, fs1_families=nf,
                     fs1_verdict="PASS" if lo > 0 else "no gain")
            r["fs1_matches_prediction"] = (r["prediction"] == "none") or (r["fs1_verdict"] == r["prediction"])
            # Secondary, NOT frozen: credit replies that state the relation ("<patient> ... was ... by <agent>"),
            # which the frozen extractor can mark ambiguous (e.g. "Alice was someone who was tickled by Daniel").
            adj = [(S.family_of(i), float(bool(A[i]["correct"]) or statement_form(A[i]["output"], i))
                    - float(bool(B[i]["correct"]))) for i in ids]
            es, (ls, hs), _, _ = S.item_mean_test(adj, np.random.default_rng(seed))
            r.update(sens_full=float(np.mean([bool(A[i]["correct"]) or statement_form(A[i]["output"], i) for i in ids])),
                     sens_diff=es, sens_lo=ls, sens_hi=hs,
                     n_ambiguous=sum(A[i].get("kind") == "ambiguous" for i in ids),
                     n_ambiguous_statement=sum(A[i].get("kind") == "ambiguous" and statement_form(A[i]["output"], i)
                                               for i in ids))
            st = [(S.family_of(i), float(statement_form(A[i]["output"], i))) for i in A]
            e2, (l2, h2), n2, _ = S.item_mean_test(st, np.random.default_rng(seed))
            r.update(fs2_statement_share=e2, fs2_lo=l2, fs2_hi=h2, fs2_items=n2)
            miss = [A[i]["output"] for i in A if not statement_form(A[i]["output"], i)]
            random.Random(seed).shuffle(miss)
            unmatched[m] = miss[:20]
            r.update(file_full_fail=os.path.basename(ff), file_one_fail=os.path.basename(fo))
        if wf:
            W = rows_of(wf)
            wi = [(S.family_of(i), float(bool(x["correct"]))) for i, x in W.items()]
            e3, (l3, h3), n3, _ = S.item_mean_test(wi, np.random.default_rng(seed))
            r.update(fs3_working_full=e3, fs3_lo=l3, fs3_hi=h3, fs3_items=n3, file_full_work=os.path.basename(wf))
        table.append(r)
    return table, unmatched


def latex(table, path):
    short = lambda m: m.split("/")[-1]  # noqa: E731
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Model & One name & Full sentence & Difference [CI] & Crediting statements [CI] & Statement form & Working (full) \\",
             r"\midrule"]
    for r in table:
        if "fs1_diff" not in r:
            continue
        lines.append(f"{short(r['model'])} & {r['fs1_one']:.2f} & {r['fs1_full']:.2f} & "
                     f"{r['fs1_diff']:.2f} [{r['fs1_lo']:.2f}, {r['fs1_hi']:.2f}] & "
                     f"{r['sens_diff']:.2f} [{r['sens_lo']:.2f}, {r['sens_hi']:.2f}] & {r['fs2_statement_share']:.2f} & "
                     f"{r.get('fs3_working_full', float('nan')):.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fs-dir", default="results/fullsentence_test0")
    p.add_argument("--onename-dir", default="results")
    p.add_argument("--split", default="test0", choices=("dev", "test0"))
    p.add_argument("--out", default="papers/order-to-role/results")
    a = p.parse_args()
    table, unmatched = analyse(a.fs_dir, a.onename_dir, a.split)
    if not table:
        raise SystemExit("no full-sentence files found")
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    keys = sorted({k for r in table for k in r}, key=lambda k: (k != "model", k))
    with open(os.path.join(a.out, "tables", f"fullsentence_{a.split}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(table)
    Path(os.path.join(a.out, "tables", f"fullsentence_{a.split}_unmatched.json")).write_text(
        json.dumps(unmatched, indent=1, ensure_ascii=False))
    latex(table, os.path.join(a.out, "tables", f"fullsentence_{a.split}.tex"))
    for r in table:
        if "fs1_diff" in r:
            print(f"{r['model']:36} one {r['fs1_one']:.2f} full {r['fs1_full']:.2f} diff {r['fs1_diff']:+.2f} "
                  f"[{r['fs1_lo']:+.2f},{r['fs1_hi']:+.2f}] {r['fs1_verdict']:7} (pred {r['prediction']}) "
                  f"statement {r['fs2_statement_share']:.2f} working {r.get('fs3_working_full', float('nan')):.2f}")
        else:
            print(f"{r['model']:36} incomplete")


if __name__ == "__main__":
    main()
