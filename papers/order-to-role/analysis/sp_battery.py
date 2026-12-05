#!/usr/bin/env python
"""SP battery on seven models (exploratory, dev): scores the predictions in
docs/order_to_role/SP_BATTERY_PREDICTIONS.md from results/sp_battery_dev/*.json.

"Active sentences" = po, do, stranded-cleft and pied-piped-cleft forms; "passive sentences" =
pass_theme and pass_recip. Passive agent questions = pass_agent_stranded + pass_agent_piped.
Accuracy uses the stored `correct` field (ambiguous / none = wrong), as in every generation run.

Outputs (papers/order-to-role/results/tables/):
  sp_battery_dev.csv          one row per model: the quantities behind P1-P5 and answer-kind shares
  sp_battery_dev.tex          appendix table
  sp_battery_predictions.json verdict per prediction, with the per-model values

    python papers/order-to-role/analysis/sp_battery.py --results results/sp_battery_dev --out papers/order-to-role/results/tables
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import json
import os

SHORT = {"gemma-4-31B-it": "Gemma", "Qwen3.8-27B": "Qwen3.8", "phi-4": "phi-4",
         "Olmo-3.1-32B-Instruct": "OLMo", "granite-4.2-30b": "Granite",
         "Llama-3.3-70B-Instruct": "Llama 70B", "Qwen2.5-72B-Instruct": "Qwen2.5 72B"}
ORDER = ["Gemma", "Qwen3.8", "phi-4", "OLMo", "Granite", "Llama 70B", "Qwen2.5 72B"]
FRAMES = ("to", "for", "from")


def acc(v):
    return sum(v) / len(v) if v else float("nan")


def summarise(d):
    g = collections.defaultdict(list)
    wrong = collections.Counter()
    kinds = collections.Counter(r["kind"] for r in d["rows"])
    for r in d["rows"]:
        sent = "passive" if r["construction"].split("_", 1)[1].startswith("pass") else "active"
        frame = r["construction"].split("_")[0]
        v = r["voice"]
        g[(v, sent)].append(r["correct"])
        if v.startswith("pass_agent"):
            g[("pass_agent", sent)].append(r["correct"])
            if sent == "active":
                g[("pass_agent_frame", frame)].append(r["correct"])
                if not r["correct"]:
                    wrong["other" if r["extracted"] not in (None, r["answer"]) else "none"] += 1
    row = {"model": SHORT.get(d["model"].split("/")[-1], d["model"]), "n": len(d["rows"]),
           "stranded_obl_active": acc(g[("stranded", "active")]),
           "piped_obl_active": acc(g[("piped", "active")]),
           "agent_ctrl_active": acc(g[("agent", "active")]),
           "pass_agent_active": acc(g[("pass_agent", "active")]),
           "pass_agent_stranded_active": acc(g[("pass_agent_stranded", "active")]),
           "pass_agent_piped_active": acc(g[("pass_agent_piped", "active")]),
           "pass_agent_passive": acc(g[("pass_agent", "passive")]),
           "pass_obl_active": acc(g[("pass_obl_stranded", "active")] + g[("pass_obl_subject", "active")]),
           **{f"pass_agent_active_{f}": acc(g[("pass_agent_frame", f)]) for f in FRAMES},
           "pass_agent_active_errors": sum(wrong.values()),
           "pass_agent_active_errors_other_name": wrong["other"],
           "share_ambiguous_or_none": (kinds["ambiguous"] + kinds["none"]) / len(d["rows"])}
    row["hardest_frame"] = min(FRAMES, key=lambda f: row[f"pass_agent_active_{f}"])
    return row


def verdicts(rows):
    v = {}
    p1 = {r["model"]: r["stranded_obl_active"] for r in rows}
    v["P1"] = {"rule": "stranded oblique on active sentences >= .90 in every model",
               "values": p1, "held": all(x >= .90 for x in p1.values())}
    p2 = {r["model"]: [r["pass_agent_active"], r["agent_ctrl_active"]] for r in rows}
    k2 = sum(a < b for a, b in p2.values())
    v["P2"] = {"rule": "passive agent Q (active) < agent control (active) in >= 5/7",
               "values": p2, "count": k2, "held": k2 >= 5}
    p3 = {r["model"]: r["pass_agent_passive"] for r in rows}
    k3 = sum(x >= .90 for x in p3.values())
    v["P3"] = {"rule": "passive agent Q on passive sentences >= .90 in >= 6/7",
               "values": p3, "count": k3, "held": k3 >= 6}
    p4 = {r["model"]: [r["pass_agent_active_errors_other_name"], r["pass_agent_active_errors"]] for r in rows}
    elig = {m: x for m, x in p4.items() if x[1] >= 20}
    v["P4"] = {"rule": "most wrong passive-agent answers name the other participant (models with >= 20 errors)",
               "values": p4, "held": all(o > n / 2 for o, n in elig.values())}
    p5 = {r["model"]: r["hardest_frame"] for r in rows}
    k5 = sum(x == "from" for x in p5.values())
    v["P5"] = {"rule": "'from' is the hardest frame for passive agent Q (active) in >= 4/7",
               "values": p5, "count": k5, "held": k5 >= 4}
    return v


def tex(rows):
    f = lambda x: f"{x:.2f}".replace("0.", ".") if x < 1 else "1.00"
    out = [r"\begin{tabular}{lccccccc}", r"\toprule",
           r" & \multicolumn{3}{c}{Active sentences} & Passive sent. & \multicolumn{3}{c}{Passive agent Q, active, by frame} \\",
           r"\cmidrule(lr){2-4}\cmidrule(lr){5-5}\cmidrule(lr){6-8}",
           r"Model & Stranded obl. & Agent ctrl. & Passive agent Q & Passive agent Q & \textit{to} & \textit{for} & \textit{from} \\",
           r"\midrule"]
    for r in rows:
        out.append(f"{r['model']} & {f(r['stranded_obl_active'])} & {f(r['agent_ctrl_active'])} & "
                   f"{f(r['pass_agent_active'])} & {f(r['pass_agent_passive'])} & "
                   + " & ".join(f(r[f'pass_agent_active_{x}']) for x in FRAMES) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default="results/sp_battery_dev")
    ap.add_argument("--out", default="papers/order-to-role/results/tables")
    a = ap.parse_args()
    rows = [summarise(json.load(open(f))) for f in sorted(glob.glob(os.path.join(a.results, "*.json")))]
    rows.sort(key=lambda r: ORDER.index(r["model"]) if r["model"] in ORDER else 99)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "sp_battery_dev.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: round(x, 4) if isinstance(x, float) else x for k, x in r.items()})
    open(os.path.join(a.out, "sp_battery_dev.tex"), "w").write(tex(rows))
    v = verdicts(rows)
    json.dump(v, open(os.path.join(a.out, "sp_battery_predictions.json"), "w"), indent=1)
    for k, x in v.items():
        print(k, "HELD" if x["held"] else "NOT HELD", "-", x["rule"], x.get("count", ""))
    for r in rows:
        print(f"{r['model']:12s} strObl {r['stranded_obl_active']:.2f} agent {r['agent_ctrl_active']:.2f} "
              f"pA(act) {r['pass_agent_active']:.2f} [str {r['pass_agent_stranded_active']:.2f} pip {r['pass_agent_piped_active']:.2f}] "
              f"pA(pas) {r['pass_agent_passive']:.2f} to/for/from {r['pass_agent_active_to']:.2f}/"
              f"{r['pass_agent_active_for']:.2f}/{r['pass_agent_active_from']:.2f} "
              f"err {r['pass_agent_active_errors_other_name']}/{r['pass_agent_active_errors']} amb {r['share_ambiguous_or_none']:.3f}")


if __name__ == "__main__":
    main()
