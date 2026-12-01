"""Three development (exploratory) tables for Order-to-Role that the hub described but did not tabulate.

Same conventions as dev_intervals.py: name-pair families (or WIKI sentences) resampled, 2,000 resamples,
seed 2026, percentile 95% intervals. All three are dev-only and exploratory; none is a frozen claim.

  battery_dev.csv          question battery (25-26 Nov runs, scripts/slurm/otrq_battery_pelle.sbatch):
                           generation accuracy per model x question wording, n = 256 each
  prompt_formats_dev.csv   OTR-15: failing vs working question under six prompt formats
                           (labels, nolabel, natural, system, fewshot, sampling), n = 128 per cell
  wiki_verb_split_dev.csv  OTR-09 on WIKI-ROLES (real names): frozen English top-20 heads vs 20 random heads
                           from the same layers, all items (the OTR-09 "transfer" block),
                           split into prototypical agent-patient verbs and the weak-agent verbs
                           (succeed, replace, join, meet, marry, follow, divorce, befriend)

The verb split needs the WIKI-ROLES item set, published separately on Hugging Face (Jovaz/wiki-roles,
data/wiki_roles_v0.2.jsonl). Pass it with --wiki-file; without it the third table is skipped and the other two
are still written. Input sha256s go to extra_tables_inputs.json next to the tables.

  python papers/order-to-role/analysis/extra_tables.py --results results \\
      --out papers/order-to-role/results/tables [--wiki-file data/wiki-roles/data/wiki_roles_v0.2.jsonl]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))
import build_results as B  # noqa: E402
from dev_intervals import SEED, family_of_item, mean_ci  # noqa: E402

# Question battery: (file slug, question as asked, role asked, what it varies). Order = table order.
BATTERY = [
    ("q-who-was-someone-past-by", "Who was someone {past} by?", "agent", "failing question (reference)"),
    ("q-by-whom-was-someone-past", "By whom was someone {past}?", "agent", "placeholder, fronted by"),
    ("q-who-was-patient-past-by", "Who was {patient} {past} by?", "agent", "patient named, stranded by"),
    ("q-by-whom-was-patient-past", "By whom was {patient} {past}?", "agent", "patient named, fronted by"),
    ("q-who-past-someone", "Who {past} someone?", "agent", "active wh-question, placeholder"),
    ("q-who-past-patient", "Who {past} {patient}?", "agent", "active wh-question, patient named"),
    ("q-who-was-the-ing-done-by", "Who was the {ing} done by?", "agent", "working question (reference)"),
    ("q-who-did-agent-lemma", "Who did {agent} {lemma}?", "patient", "patient question, active"),
    ("q-who-was-past-by-agent", "Who was {past} by {agent}?", "patient", "patient question, passive"),
]
FORMATS = ["labels", "nolabel", "natural", "system", "fewshot", "sampling"]
WEAK = {"succeed", "replace", "join", "meet", "marry", "follow", "divorce", "befriend"}
WIKI_RUNS = {  # per-item WIKI reruns (real names); earlier WIKI runs keep only means
    "google__gemma-4-31B-it": "otr09_google__gemma-4-31B-it_dev_wiki-en-real_20261127T002358.json",
    "Qwen__Qwen3.8-27B": "otr09_Qwen__Qwen3.8-27B_dev_wiki-en-real_20261126T173841.json",
    "microsoft__phi-4": "otr09_microsoft__phi-4_dev_wiki-en-real_20261126T230257.json",
    "allenai__Olmo-3.1-32B-Instruct": "otr09_allenai__Olmo-3.1-32B-Instruct_dev_wiki-en-real_20261126T234807.json",
    "ibm-granite__granite-4.2-30b": "otr09_ibm-granite__granite-4.2-30b_dev_wiki-en-real_20261126T233734.json",
}


def r3(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 3)


def by_family(rows, value):
    out = {}
    for x in rows:
        out.setdefault(family_of_item(x["item_id"]), []).append(value(x))
    return out


def paired_diff(rows_a, rows_b, rng):
    """Mean(a) - mean(b) over shared items, resampling families together."""
    A = {x["item_id"]: float(bool(x["correct"])) for x in rows_a}
    Bm = {x["item_id"]: float(bool(x["correct"])) for x in rows_b}
    ids = sorted(set(A) & set(Bm))
    vals = {}
    for i in ids:
        vals.setdefault(family_of_item(i), []).append(A[i] - Bm[i])
    return mean_ci(vals, rng)


# ----------------------------------------------------------------------------- battery
def battery(res, used):
    out = []
    for _, slug, *_ in B.MODELS:
        for qslug, question, role, what in BATTERY:
            name = B.pick(res, f"otrgen_{slug}_dev_{qslug}_2026112[56]*", last=True)
            if not name:
                continue
            used.append(name)
            d = json.load(open(os.path.join(res, name)))
            rng = np.random.default_rng(SEED)
            m, (lo, hi) = mean_ci(by_family(d["rows"], lambda x: float(bool(x["correct"]))), rng)
            out.append(dict(model=B.SHORT[slug], question=question, role_asked=role, varies=what,
                            accuracy=r3(m), lo=r3(lo), hi=r3(hi), named_rate=r3(d.get("named_rate")),
                            n=len(d["rows"]), file=name))
    return out


# ----------------------------------------------------------------------------- OTR-15 prompt formats
def prompt_formats(res, used):
    out = []
    for _, slug, *_ in B.MODELS:
        name = B.pick(res, f"otr15_{slug}_dev_2026112*", last=True)
        if not name:
            continue
        used.append(name)
        d = json.load(open(os.path.join(res, name)))
        for fmt in FORMATS:
            rows = [x for x in d["rows"] if x["format"] == fmt]
            fail = [x for x in rows if x["question_kind"] == "failing"]
            work = [x for x in rows if x["question_kind"] == "working"]
            if not fail or not work:
                continue
            rng = np.random.default_rng(SEED)
            f, (flo, fhi) = mean_ci(by_family(fail, lambda x: float(bool(x["correct"]))), rng)
            w, (wlo, whi) = mean_ci(by_family(work, lambda x: float(bool(x["correct"]))), rng)
            dm, (dlo, dhi) = paired_diff(work, fail, rng)
            out.append(dict(model=B.SHORT[slug], format=fmt, failing=r3(f), failing_lo=r3(flo), failing_hi=r3(fhi),
                            working=r3(w), working_lo=r3(wlo), working_hi=r3(whi), working_minus_failing=r3(dm),
                            diff_lo=r3(dlo), diff_hi=r3(dhi), n_failing=len(fail), n_working=len(work), file=name))
    return out


# ----------------------------------------------------------------------------- WIKI verb split
def wiki_lemmas(wiki_file):
    """(article_id, idx) -> lemma, indexed exactly as otr09 builds WIKI items (load_records order)."""
    from relational_lab.experiments import wiki_roles as wr
    return {(str(r.get("article_id", "")), idx): r["lemma"] for idx, r in enumerate(wr.load_records(wiki_file))}


def wiki_verb_split(res, wiki_file, used, k="20"):
    lem = wiki_lemmas(wiki_file)
    out = []
    for _, slug, *_ in B.MODELS:
        name = WIKI_RUNS.get(slug)
        if not name or not os.path.exists(os.path.join(res, name)):
            continue
        used.append(name)
        # "transfer" = the frozen English top-20 heads (ranked in the FREEZE.md OTR-09 file, checked below)
        # against 20 random heads from the same layers. Not "circuit_eval", whose "top" heads are re-ranked
        # on WIKI itself in runs with a head scan (Qwen3.8).
        tr = json.load(open(os.path.join(res, name)))["transfer"]
        frozen = B.FREEZE_FILES[slug]["otr09"]
        if os.path.basename(tr["from"]) != frozen:
            raise SystemExit(f"{name}: heads transferred from {tr['from']}, not the frozen {frozen}")
        bk = tr["by_k"][k]
        top = {x["item_id"]: x["repair"] for x in bk["all_items"]["items"]}
        rnd = {x["item_id"]: x["repair"] for x in bk["random_same_layers"]["items"]}
        for group in ("all", "prototypical", "weak"):
            vt, vr, vd, n = {}, {}, {}, 0
            for i in sorted(set(top) & set(rnd)):
                _, aid, idx, *_ = i.split(":")
                lemma = lem.get((aid, int(idx)))
                if lemma is None:
                    raise SystemExit(f"{name}: item {i} not in {wiki_file} - wrong records file?")
                if group != "all" and (lemma in WEAK) != (group == "weak"):
                    continue
                fam = f"wiki:{aid}:{idx}"
                if top[i] is None or rnd[i] is None:
                    continue
                vt.setdefault(fam, []).append(top[i])
                vr.setdefault(fam, []).append(rnd[i])
                vd.setdefault(fam, []).append(top[i] - rnd[i])
                n += 1
            if not n:
                continue
            rng = np.random.default_rng(SEED)
            t, (tlo, thi) = mean_ci(vt, rng)
            r, (rlo, rhi) = mean_ci(vr, rng)
            dm, (dlo, dhi) = mean_ci(vd, rng)
            out.append(dict(model=B.SHORT[slug], verbs=group, top20_repair=r3(t), top20_lo=r3(tlo), top20_hi=r3(thi),
                            random_repair=r3(r), random_lo=r3(rlo), random_hi=r3(rhi), top_minus_random=r3(dm),
                            diff_lo=r3(dlo), diff_hi=r3(dhi), n_items=n, file=name))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="papers/order-to-role/results/tables")
    ap.add_argument("--wiki-file", default=None, help="WIKI-ROLES jsonl (download: hf download Jovaz/wiki-roles ...); omit to skip")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    used, written = [], {}
    for fname, rows in (("battery_dev.csv", battery(a.results, used)),
                        ("prompt_formats_dev.csv", prompt_formats(a.results, used))):
        B.write_csv(os.path.join(a.out, fname), rows)
        written[fname] = len(rows)
    inputs = {n: B.sha256(os.path.join(a.results, n)) for n in sorted(set(used))}
    if a.wiki_file:
        rows = wiki_verb_split(a.results, a.wiki_file, used)
        B.write_csv(os.path.join(a.out, "wiki_verb_split_dev.csv"), rows)
        written["wiki_verb_split_dev.csv"] = len(rows)
        inputs = {n: B.sha256(os.path.join(a.results, n)) for n in sorted(set(used))}
        inputs[os.path.basename(a.wiki_file)] = B.sha256(a.wiki_file)
    else:
        print("no --wiki-file: wiki_verb_split_dev.csv not rebuilt")
    side = os.path.join(a.out, "extra_tables_inputs.json")
    old = json.load(open(side)) if os.path.exists(side) else {}
    if not a.wiki_file:  # keep the WIKI inputs recorded by an earlier run with the records file
        inputs = {**{k: v for k, v in old.get("inputs", {}).items() if k not in inputs}, **inputs}
    json.dump({"script": "papers/order-to-role/analysis/extra_tables.py", "n_boot": 2000, "seed": SEED,
               "inputs": inputs}, open(side, "w"), indent=1, sort_keys=True)
    print(json.dumps(written))


if __name__ == "__main__":
    main()
