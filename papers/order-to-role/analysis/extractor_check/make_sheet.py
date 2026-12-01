"""Blind hand-label sheet for the answer extractor (scripts/otr_generate_check.extract_answer).

Population: Spanish and Galician test0 generation replies that the extractor did NOT classify as a
bare name ("direct"); English test0 replies are all bare names and need no check. Stratified by
extractor kind, plus a few "direct" rows as a sanity anchor. The sheet hides the extractor's output.

  python papers/order-to-role/analysis/extractor_check/make_sheet.py --results results
"""
import argparse, csv, glob, json, os, random, re

QUOTA = {"statement": 50, "inferred": 50, "ambiguous": 20, "none": 20, "direct": 10}
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    pool = {k: [] for k in QUOTA}
    files = sorted(glob.glob(os.path.join(a.results, "otrgen_*_test0_es_*.json")))
    files += sorted(glob.glob(os.path.join(a.results, "otrgen_*_test0_gl_*.json")))
    for f in files:
        d = json.load(open(f))
        model = d["model"].split("/")[-1]
        for r in d["rows"]:
            if r["kind"] in pool:
                pool[r["kind"]].append((os.path.basename(f), model, r))
    rng = random.Random(a.seed)
    picked = []
    for k, n in QUOTA.items():
        rows = pool[k]
        picked += rng.sample(rows, min(n, len(rows)))
    rng.shuffle(picked)
    key, sheet = [], []
    for i, (f, model, r) in enumerate(picked, 1):
        a_, b_ = r["item_id"].split(":")[1].split(">")
        if rng.random() < 0.5:  # item IDs list the agent first; shuffle so the sheet stays blind
            a_, b_ = b_, a_
        sent = r["prompt"].split("\n")[0].split(":", 1)[1].strip()
        sid = f"X{i:03d}"
        sheet.append({"id": sid, "sentence": sent, "question": r["question"], "reply": r["output"].strip(),
                      "name_1": a_, "name_2": b_, "label": "", "note": ""})
        key.append({"id": sid, "file": f, "model": model, "lang": r["item_id"][:2], "item_id": r["item_id"],
                    "kind": r["kind"], "extracted": r["extracted"] or "", "answer": r["answer"],
                    "frozen_correct": bool(r["correct"])})
    for name, rows in (("sheet.csv", sheet), ("key.csv", key)):
        with open(os.path.join(HERE, name), "w", newline="", encoding="utf-8") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print({k: len(v) for k, v in pool.items()}, "->", len(sheet), "rows")


if __name__ == "__main__":
    main()
