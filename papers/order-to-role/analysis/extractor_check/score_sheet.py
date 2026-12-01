"""Compare the hand labels in sheet.csv with the extractor (key.csv).

label = the name the reply gives as its answer to the question (exactly as in name_1/name_2),
        or BOTH (gives both / can't tell which), or NONE (no answer, refuses, other name).
Reports agreement with the extractor by kind, and how often the frozen correct/incorrect
judgement would change.
"""
import csv, os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sheet = {r["id"]: r for r in csv.DictReader(open(os.path.join(HERE, "sheet.csv"), encoding="utf-8"))}
key = {r["id"]: r for r in csv.DictReader(open(os.path.join(HERE, "key.csv"), encoding="utf-8"))}
by = defaultdict(Counter)
flips = []
for i, k in key.items():
    lab = sheet[i]["label"].strip()
    if not lab:
        continue
    human = lab if lab in (sheet[i]["name_1"], sheet[i]["name_2"]) else None
    ext = k["extracted"] or None
    by[k["kind"]]["n"] += 1
    by[k["kind"]]["agree"] += human == ext
    human_correct = human == k["answer"]
    if human_correct != (k["frozen_correct"] == "True"):
        flips.append((i, k["model"], k["lang"], k["kind"], sheet[i]["reply"][:80], ext, lab))
tot = Counter()
for kind, c in sorted(by.items()):
    tot.update(c)
    print(f"{kind:10s} {c['agree']}/{c['n']} agree ({c['agree'] / c['n']:.0%})")
print(f"all        {tot['agree']}/{tot['n']} agree ({tot['agree'] / max(tot['n'], 1):.0%}); "
      f"correct/incorrect judgement changes in {len(flips)} rows")
for f in flips:
    print("  ", *f)
