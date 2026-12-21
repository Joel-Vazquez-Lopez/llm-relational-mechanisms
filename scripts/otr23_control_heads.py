#!/usr/bin/env python
"""OTR-23 (FREEZE_TEST3.md, block Y): pick the control heads for the head baseline. CPU only, no test data.

The frozen top-20 heads (C5) were ranked by how well they repair the FAILING question from the working one.
A stronger baseline than random heads is a set of heads that demonstrably matter for answering role
questions in general. The control scan (stage A, development data) runs the same OTR-09 head scan on the
ORDINARY contrast: base = patient question "Who did someone {lemma}?", source = agent question
"Who {past} someone?" (patching a head from the agent question into the patient question moves the
answer to the agent). Rule, fixed in FREEZE_TEST3.md:
    control20 = the 20 best-ranked heads of the control scan that are NOT in the frozen top-20.
The overlap between the control scan's own top-20 and the frozen top-20 is reported, not claimed.

Writes results/headbase_dev/otr23_control_heads.json (all models) and, per model,
results/headbase_dev/otr23_control_<slug>.json with head_scan.top20 = control20, so that
otr19_head_knockout.py --rank-from can ablate the control heads.

    python scripts/otr23_control_heads.py            # after the stage A jobs have finished
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "results" / "headbase_dev"
CONTROL_BASE = "Who did someone {lemma}?"
CONTROL_SOURCE = "Who {past} someone?"
FROZEN = {  # model: frozen dev OTR-09 file (FREEZE.md §4, FREEZE_70B.md §2)
    "google/gemma-4-31B-it": "otr09_google__gemma-4-31B-it_dev_20261118T164326.json",
    "Qwen/Qwen3.8-27B": "otr09_Qwen__Qwen3.8-27B_dev_20261118T162630.json",
    "microsoft/phi-4": "otr09_microsoft__phi-4_dev_20261119T093535.json",
    "allenai/Olmo-3.1-32B-Instruct": "otr09_allenai__Olmo-3.1-32B-Instruct_dev_20261119T095922.json",
    "ibm-granite/granite-4.2-30b": "otr09_ibm-granite__granite-4.2-30b_dev_20261119T140015.json",
    "meta-llama/Llama-3.3-70B-Instruct": "otr09_meta-llama__Llama-3.3-70B-Instruct_dev_20261127T121453.json",
    "Qwen/Qwen2.5-72B-Instruct": "otr09_Qwen__Qwen2.5-72B-Instruct_dev_20261127T121538.json",
}
K = 20


def slug(model: str) -> str:
    return model.replace("/", "__")


def main() -> int:
    summary, missing = {}, []
    for model, frozen_file in FROZEN.items():
        frozen = json.loads((ROOT / "results" / frozen_file).read_text())["head_scan"]["top20"][:K]
        scans = sorted(DIR.glob(f"otr09_{slug(model)}_dev_*.json"))
        scans = [f for f in scans if json.loads(f.read_text()).get("base_question") == CONTROL_BASE]
        if not scans:
            missing.append(model)
            continue
        if len(scans) > 1:
            print(f"{model}: {len(scans)} control scans, using the first (earliest): {scans[0].name}")
        scan = json.loads(scans[0].read_text())
        assert scan["source_question"] == CONTROL_SOURCE, scan["source_question"]
        scores = scan["head_scan"]["scores"]
        ranked = sorted((h for h in scores if scores[h] is not None), key=lambda h: -scores[h])
        control20 = [h for h in ranked if h not in set(frozen)][:K]
        overlap = sorted(set(ranked[:K]) & set(frozen), key=lambda h: (int(h.split(".")[0]), int(h.split(".")[1])))
        summary[model] = {
            "frozen_file": frozen_file, "control_scan_file": scans[0].name,
            "frozen_top20": frozen, "control_scan_top20": ranked[:K],
            "overlap_top20": overlap, "n_overlap_top20": len(overlap),
            "control20": control20,
            "control20_scan_scores": [scores[h] for h in control20],
            "frozen_heads_rank_in_control_scan": {h: (ranked.index(h) + 1 if h in ranked else None) for h in frozen},
        }
        (DIR / f"otr23_control_{slug(model)}.json").write_text(json.dumps({
            "experiment": "OTR-23 control heads", "model": model,
            "rule": "20 best heads of the ordinary-contrast scan not in the frozen top-20",
            "derived_from": scans[0].name,
            "head_scan": {"top20": control20}}, indent=1))
        print(f"{model}: overlap of top-20s {len(overlap)}/20; control20 = {','.join(control20)}")
    if missing:
        print("missing control scans for:", ", ".join(missing))
        return 1
    (DIR / "otr23_control_heads.json").write_text(json.dumps(
        {"experiment": "OTR-23 control heads", "control_base_question": CONTROL_BASE,
         "control_source_question": CONTROL_SOURCE, "k": K, "models": summary}, indent=1))
    print("wrote", DIR / "otr23_control_heads.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
