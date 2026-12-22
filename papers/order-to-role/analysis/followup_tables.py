"""Tables for the test-set-3 block and the later follow-up analyses. CPU only, no inference.

Reads raw outputs from the repository's results/ folder and writes to results/tables/ here:

  test3_transfer.csv         block X (OTR-22): role direction fitted on one construction family,
                             tested on the other; FREEZE_TEST3 X1-X5 verdicts per model and direction
  test3_head_baseline.csv    block Y (OTR-23): repair by frozen top-20 vs control20 vs random heads,
                             paired family bootstrap of frozen - control (Y1)
  test3_head_removal.csv     OTR-23 removal (reported, not claimed): share of margin kept after mean
                             ablation of frozen / control / random heads, three questions
  dev_control_head_overlap.csv   overlap of the ordinary-contrast scan's top-20 with the frozen top-20
  dev_question_first.csv     OTR-24: sentence-first vs question-first prompts
  dev_question_reading.csv   OTR-25: rephrase probe per model and question
  dev_question_reading_gap.csv   OTR-25: accuracy gap (agent rewrite - patient rewrite) on the failing
                             question, raw with family bootstrap, within construction and within verb
  dev_head_search_30.csv     OTR-26: heads searched from 30% depth vs the frozen heads (from 55%)

Bootstrap: 2,000 resamples of name-pair families, seed 2026.

    python papers/order-to-role/analysis/followup_tables.py
"""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results"
OUT = Path(__file__).resolve().parents[1] / "results" / "tables"
N_BOOT, SEED = 2000, 2026

MODELS = [  # short name, slug, frozen dev OTR-09 file
    ("Gemma", "google__gemma-4-31B-it", "otr09_google__gemma-4-31B-it_dev_20261118T164326.json"),
    ("Qwen3.8", "Qwen__Qwen3.8-27B", "otr09_Qwen__Qwen3.8-27B_dev_20261118T162630.json"),
    ("phi-4", "microsoft__phi-4", "otr09_microsoft__phi-4_dev_20261119T093535.json"),
    ("OLMo", "allenai__Olmo-3.1-32B-Instruct", "otr09_allenai__Olmo-3.1-32B-Instruct_dev_20261119T095922.json"),
    ("Granite", "ibm-granite__granite-4.2-30b", "otr09_ibm-granite__granite-4.2-30b_dev_20261119T140015.json"),
    ("Llama 70B", "meta-llama__Llama-3.3-70B-Instruct",
     "otr09_meta-llama__Llama-3.3-70B-Instruct_dev_20261127T121453.json"),
    ("Qwen2.5 72B", "Qwen__Qwen2.5-72B-Instruct", "otr09_Qwen__Qwen2.5-72B-Instruct_dev_20261127T121538.json"),
]


def one(pattern: str) -> dict:
    fs = sorted(glob.glob(str(RES / pattern)))
    assert len(fs) == 1, (pattern, fs)
    return json.loads(Path(fs[0]).read_text())


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {OUT / name} ({len(rows)} rows)")


def family_boot(values, families, stat=np.mean):
    fams = sorted(set(families))
    idx = {f: [i for i, x in enumerate(families) if x == f] for f in fams}
    rng = np.random.default_rng(SEED)
    arr = np.asarray(values, dtype=float)
    out = []
    for _ in range(N_BOOT):
        pick = rng.choice(len(fams), len(fams), replace=True)
        out.append(stat(arr[[j for p in pick for j in idx[fams[p]]]]))
    return [float(x) for x in np.percentile(out, [2.5, 97.5])]


def transfer():
    rows = []
    for short, slug, _ in MODELS:
        for fit, ev, lab in (("active-passive", "object_cleft-by_cleft", "A: canonical to clefts"),
                             ("object_cleft-by_cleft", "active-passive", "B: clefts to canonical")):
            d = one(f"otr22_test3/otr22_{slug}_test3_{fit}_to_{ev}_*.json")
            r = d["results"][str(d["role_layer"])]
            s = r["summary"]
            role = s["swap_role_k1"]
            rnd = float(np.mean([abs(s[f"swap_random_k1_{i}"]["delta"]) for i in range(5)]))
            eq = float(np.mean([abs(s[f"eqnorm_random_k1_{i}"]["delta"]) for i in range(5)]))
            rows.append({"model": short, "direction": lab, "layer": d["role_layer"], "n_items": role["n"],
                         "n_families": role["n_families"], "role_delta": role["delta"],
                         "role_ci_lo": role["delta_ci95"][0], "role_ci_hi": role["delta_ci95"][1],
                         "share_of_reference": role["share_of_reference"],
                         "reference_delta": s["reference"]["delta"], "random_k1_mean_abs": rnd,
                         "eqnorm_mean_abs": eq, "X1_X2_ci_below_0": role["delta_ci95"][1] < 0,
                         "X3_random_below_fifth": rnd < abs(role["delta"]) / 5,
                         "X5_eqnorm_below_half": eq < abs(role["delta"]) / 2,
                         "X4_share_ge_.30": role["share_of_reference"] >= 0.30})
    write("test3_transfer.csv", rows)


def head_baseline():
    ctrl = one("headbase_dev/otr23_control_heads.json")["models"]
    rows, krows, orows = [], [], []
    for short, slug, _ in MODELS:
        full = next(m for m in ctrl if m.replace("/", "__") == slug)
        c = ctrl[full]
        orows.append({"model": short, "n_overlap_top20": c["n_overlap_top20"],
                      "control20": " ".join(c["control20"])})
        d = one(f"headbase_test3/repair/otr09_{slug}_test3_*.json")
        ce = d["circuit_eval"]
        top, nh, rnd = ce["by_k"]["20"]["top"], ce["named_heads"], ce["by_k"]["20"]["random"]
        assert sorted(nh["heads"]) == sorted(c["control20"])
        a = {x["item_id"]: (x["repair"], x["family_id"]) for x in top["items"]}
        b = {x["item_id"]: x["repair"] for x in nh["items"]}
        ids = [i for i in a if i in b]
        diff = [a[i][0] - b[i] for i in ids]
        lo, hi = family_boot(diff, [a[i][1] for i in ids])
        rows.append({"model": short, "n_items": len(ids), "n_families": len({a[i][1] for i in ids}),
                     "repair_frozen": top["repair"], "repair_control": nh["repair"],
                     "repair_random": rnd["repair"], "frozen_minus_control": float(np.mean(diff)),
                     "ci_lo": lo, "ci_hi": hi, "Y1_ci_above_0": lo > 0})
        kf = one(f"headbase_test3/ko_frozen/otr19_{slug}_test3_*.json")["summary"]
        kc = one(f"headbase_test3/ko_control/otr19_{slug}_test3_*.json")["summary"]
        row = {"model": short}
        for q, lab in (("working", "working"), ("normal", "agent"), ("patient", "patient")):
            row[f"{lab}_kept_frozen"] = kf[q]["margin_kept_top"]
            row[f"{lab}_kept_control"] = kc[q]["margin_kept_top"]
            row[f"{lab}_kept_random"] = kf[q]["margin_kept_random"]
        krows.append(row)
    write("dev_control_head_overlap.csv", orows)
    write("test3_head_baseline.csv", rows)
    write("test3_head_removal.csv", krows)


def question_first():
    rows = []
    for short, slug, frozen in MODELS:
        fz = set(json.loads((RES / frozen).read_text())["head_scan"]["top20"])
        row, tops = {"model": short}, {}
        for order, k in (("sentence-first", "sf"), ("question-first", "qf")):
            d = one(f"qfirst_dev/{order}/otr09_{slug}_dev_*.json")
            b = d["baseline"]
            n = sum(b[c]["n"] for c in b)
            rep = d["residual"]["all"]["repair"]
            ho = next((l for l, x in zip(d["residual_layers"], rep) if x is not None and x >= 0.5), None)
            row[f"{k}_failing_acc"] = sum(b[c]["base_agent_preferred"] * b[c]["n"] for c in b) / n
            row[f"{k}_working_acc"] = sum(b[c]["source_agent_preferred"] * b[c]["n"] for c in b) / n
            row[f"{k}_handover_rel_depth"] = None if ho is None else ho / (d["n_layers"] - 1)
            row[f"{k}_top20_repair"] = d["circuit_eval"]["by_k"]["20"]["top"]["repair"]
            tops[order] = set(d["head_scan"]["top20"])
        row["top20_shared_between_orders"] = len(tops["sentence-first"] & tops["question-first"])
        row["sf_top20_equals_frozen"] = len(tops["sentence-first"] & fz)
        rows.append(row)
    write("dev_question_first.csv", rows)


def question_reading():
    rows, grows = [], []
    for short, slug, _ in MODELS:
        d = one(f"qread_dev/otr25_{slug}_dev_*.json")
        for q, s in d["summary"].items():
            rows.append({"model": short, "question": q, "n": s["n"], "answer_accuracy": s["answer_accuracy"],
                         "rephrase_agent": s["rephrase_agent"], "rephrase_patient": s["rephrase_patient"],
                         "rephrase_unclear": s["rephrase_unclear"],
                         "acc_if_rephrased_agent": s["rephrase_acc_if_read_right"] if q != "patient" else None,
                         "acc_if_rephrased_patient": s["rephrase_acc_if_misread"] if q != "patient" else None})
        F = [r for r in d["rows"] if r["question"] == "failing" and r["rephrase_reading"] in ("agent", "patient")]
        ag = [r for r in F if r["rephrase_reading"] == "agent"]
        pa = [r for r in F if r["rephrase_reading"] == "patient"]

        def gap(rs):
            a = [r["answer_correct"] for r in rs if r["rephrase_reading"] == "agent"]
            p = [r["answer_correct"] for r in rs if r["rephrase_reading"] == "patient"]
            return (np.mean(a) - np.mean(p)) if a and p else None

        def within(key):
            diffs, w = [], []
            for v in sorted({r[key] for r in F}):
                g = [r for r in F if r[key] == v]
                a = [r["answer_correct"] for r in g if r["rephrase_reading"] == "agent"]
                p = [r["answer_correct"] for r in g if r["rephrase_reading"] == "patient"]
                if a and p:
                    diffs.append(np.mean(a) - np.mean(p))
                    w.append(min(len(a), len(p)))
            return (float(np.average(diffs, weights=w)) if diffs else None), len(diffs)

        fams = sorted({r["family_id"] for r in F})
        byfam = {f: [r for r in F if r["family_id"] == f] for f in fams}
        rng = np.random.default_rng(SEED)
        bs = []
        for _ in range(N_BOOT):
            g = gap([r for p in rng.choice(len(fams), len(fams), replace=True) for r in byfam[fams[p]]])
            if g is not None:
                bs.append(g)
        wc, nc = within("construction")
        wv, nv = within("lemma")
        grows.append({"model": short, "n_rephrased_agent": len(ag), "n_rephrased_patient": len(pa),
                      "gap": gap(F), "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5)),
                      "gap_within_construction": wc, "n_constructions": nc,
                      "gap_within_verb": wv, "n_verbs": nv})
    write("dev_question_reading.csv", rows)
    write("dev_question_reading_gap.csv", grows)


def head_search_30():
    rows = []
    for short, slug, frozen in MODELS:
        fz = json.loads((RES / frozen).read_text())
        new = one(f"headfrom30_dev/scan/otr09_{slug}_dev_*.json")
        kn = one(f"headfrom30_dev/ko_new/otr19_{slug}_dev_*.json")["summary"]
        kf = one(f"headfrom30_dev/ko_frozen/otr19_{slug}_dev_*.json")["summary"]
        L = new["n_layers"]
        depth = [int(h.split(".")[0]) / (L - 1) for h in new["head_scan"]["top20"]]
        rows.append({"model": short,
                     "shared_with_frozen": len(set(new["head_scan"]["top20"]) & set(fz["head_scan"]["top20"])),
                     "new_heads_below_55pct": sum(x < 0.55 for x in depth), "shallowest_new_head": min(depth),
                     "repair_frozen": fz["circuit_eval"]["by_k"]["20"]["top"]["repair"],
                     "repair_new": new["circuit_eval"]["by_k"]["20"]["top"]["repair"],
                     "working_kept_frozen": kf["working"]["margin_kept_top"],
                     "working_kept_new": kn["working"]["margin_kept_top"],
                     "patient_kept_frozen": kf["patient"]["margin_kept_top"],
                     "patient_kept_new": kn["patient"]["margin_kept_top"]})
    write("dev_head_search_30.csv", rows)


if __name__ == "__main__":
    transfer()
    head_baseline()
    question_first()
    question_reading()
    head_search_30()
