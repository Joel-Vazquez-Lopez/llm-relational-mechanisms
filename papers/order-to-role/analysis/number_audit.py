#!/usr/bin/env python
"""Trace every quantitative occurrence in the audited manuscript snapshot.

This is a snapshot-specific source map, not a search for coincidentally equal
numbers. A changed manuscript hash requires a fresh review of the source map.
No models, scoring changes or manuscript edits.
"""

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PAPER = REPO / "papers/order-to-role"
TAB = "papers/order-to-role/results/tables/"
CONF = "papers/order-to-role/results/confirmatory/"
EXPECTED = "1f92af936b3d8ad1609fc39324481ba7720e09fc49cd4ab95ebc09f3f5d9f0f3"
NAMES = ["Gemma", "Qwen3.8", "phi-4", "OLMo", "Granite", "Llama 70B", "Qwen2.5 72B"]
IDS = [
    "google/gemma-4-31B-it",
    "Qwen/Qwen3.8-27B",
    "microsoft/phi-4",
    "allenai/Olmo-3.1-32B-Instruct",
    "ibm-granite/granite-4.2-30b",
    "meta-llama/Llama-3.3-70B-Instruct",
    "Qwen/Qwen2.5-72B-Instruct",
]
WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "twenty": 20,
    "half": 0.5,
    "single": 1,
    "fifth": 5,
}
NUM = re.compile(
    r"(?<![A-Za-z0-9])[-+]?(?:\d+(?:,\d{3})*(?:\.\d+)?|\.\d+)(?:B)?|\b(?:one|two|three|four|five|six|seven|eight|twenty|half|single|fifth)\b",
    re.IGNORECASE,
)
MODEL = re.compile(r"Qwen3\.8|phi-4|Qwen2\.5(?:\s+72B)?|Llama(?:\s+70B)?", re.IGNORECASE)


def read(path):
    return json.loads((REPO / path).read_text())


def rows(name):
    return list(csv.DictReader((REPO / TAB / name).open()))


def units(source):
    regions = [
        (
            "Abstract",
            source.index("\\begin{abstract}") + len("\\begin{abstract}"),
            source.index("\\end{abstract}"),
        )
    ]
    for name in ["Introduction", "Results", "Discussion"]:
        start = source.index("\\section{" + name + "}") + len("\\section{" + name + "}")
        regions.append((name, start, source.find("\\section", start)))
    result = []
    for section, a, b in regions:
        block = source[a:b]

        def caption(m):
            c = re.search(r"\\caption\{(.+?)\}\n", m.group(), re.DOTALL)
            return "\n\n" + ("CAPTION: " + c.group(1) if c else "") + "\n\n"

        clean = re.sub(r"\\begin\{(figure\*?|table\*?)\}[\s\S]*?\\end\{\1\}", caption, block)
        for p in re.split(r"\n\s*\n", clean):
            original = p.strip()
            p = re.sub(r"\\(?:cite\w*|ref|label)\{[^}]*\}", "", p)
            p = re.sub(r"\\(?:subsection|paragraph)\{[^}]*\}", "", p).strip()
            # Preserve the reviewed paragraph IDs, including temporal "once".
            if not (NUM.search(p) or re.search(r"\bonce\b", p)):
                continue
            pos = source.find(original.removeprefix("CAPTION: ")[:50], a, b)
            if pos < 0:
                pos = a  # Paragraph excerpt is authoritative if a TeX heading precedes it.
            text = MODEL.sub("MODEL", p)
            text = re.sub(r"\\begin\{itemize\}\[[^]]*\]", "", text).replace("--", " ")
            result.append(
                {
                    "section": section,
                    "text": p,
                    "tokens": NUM.findall(text),
                    "line": source[:pos].count("\n") + 1,
                }
            )
    return result


def facts():
    F = {}

    def add(key, value, path, field, note="", status="VERIFIED"):
        F[key] = {"value": value, "source": path, "field": field, "note": note, "status": status}

    core = read(CONF + "test0_core.json")
    large = read(CONF + "test0_70b_core.json")
    merged = {**core["table"], **large["table"]}
    for short, model in zip(NAMES, IDS):
        doc = core if model in core["table"] else large
        path = CONF + ("test0_core.json" if doc is core else "test0_70b_core.json")
        for claim, record in merged[model].items():
            for k, value in record.items():
                if isinstance(value, (int, float)):
                    add(short + ":" + claim + ":" + k, value, path, f"table[{model}].{claim}.{k}")
                elif isinstance(value, list) and all(isinstance(v, (int, float)) for v in value):
                    for j, v in enumerate(value):
                        add(f"{short}:{claim}:{k}:{j}", v, path, f"table[{model}].{claim}.{k}[{j}]")
        add(
            short + ":depth",
            100 * doc["frozen"][model]["handover"] / doc["frozen"][model]["n_layers"],
            path,
            f"100 * frozen[{model}].handover / n_layers",
        )

    def stat(key, records, column, which="min", path="", condition=""):
        r = (min if which == "min" else max)(records, key=lambda x: float(x[column]))
        v = float(r[column])
        add(key, v, path, f"{which}({column}); row model={r.get('model', '')}, {condition}")

    add(
        "models",
        len(merged),
        CONF + "test0_core.json + test0_70b_core.json",
        "count(unique table model keys)",
    )
    add("coremodels", len(core["table"]), CONF + "test0_core.json", "count(table model keys)")
    add(
        "labs",
        len({m.split("/")[0] for m in merged}),
        CONF + "test0_core.json + test0_70b_core.json",
        "count(distinct model-ID provider prefixes)",
    )
    add(
        "languages",
        3,
        "docs/order_to_role/FREEZE.md + FREEZE_XL.md",
        "English, Spanish, Galician; language count",
        "The 70B block covers English only.",
        "DESIGN",
    )
    for key, value in [("one", 1), ("two", 2), ("three", 3), ("four", 4)]:
        add(
            key,
            value,
            "src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py",
            "design: one name state / two participants / three contrasts / four constructions",
            status="DESIGN",
        )
    add(
        "findings",
        4,
        "manuscript snapshot",
        "Introduction: count of contribution list items",
        status="DESIGN",
    )
    add(
        "sp-participants",
        3,
        "src/relational_lab/experiments/stranded_p_stimuli.py",
        "three participant roles in the ditransitive battery",
        status="DESIGN",
    )
    add(
        "supporting-results",
        3,
        "manuscript snapshot",
        "Discussion/Storage and retrieval: C8, fronting, question-family battery",
        status="DESIGN",
    )
    add(
        "two-analyses",
        2,
        "manuscript snapshot",
        "Results/heads: OTR-12 knockout and OTR-16 mediation",
        status="DESIGN",
    )
    add(
        "14B",
        14,
        "papers/order-to-role/analysis/build_results.py",
        "MODELS labels: phi-4 14B",
        status="DOCUMENTED",
    )
    add(
        "72B",
        72,
        "papers/order-to-role/analysis/build_results.py",
        "large-model labels: Qwen2.5 72B",
        status="DOCUMENTED",
    )
    add(
        "70B",
        70,
        "docs/order_to_role/FREEZE_70B.md",
        "70B-class addendum label",
        status="IDENTIFIER",
    )
    add(
        "1B",
        None,
        "MISSING",
        "Introduction citation aljaafari-etal-2026-emergence: approximate model-size ceiling",
        "No primary-paper model-size table was checked in this repository audit.",
        "MISSING",
    )
    add(
        "wiki",
        7923,
        "src/relational_lab/experiments/THIRD_PARTY_DATA.md:20",
        "released v0.2 item count = 8,145 extracted - 222 loader exclusions",
        "Documented release count; raw extraction kept counts are 6,000 active + 2,145 passive, not 7,923.",
        "DOCUMENTED",
    )
    c3neg = sum(r["C3"]["role_failing_wrong"] < 0 for r in merged.values())
    c3sig = sum(r["C3"]["role_failing_wrong_ci"][1] < 0 for r in merged.values())
    add(
        "negative",
        c3neg,
        CONF + "test0_core.json + test0_70b_core.json",
        "count(C3.role_failing_wrong < 0)",
        "The manuscript says five; six point estimates are negative. Five intervals are wholly negative.",
        "NEEDS_QUALIFIER",
    )
    add(
        "negative-sig",
        c3sig,
        CONF + "test0_core.json + test0_70b_core.json",
        "count(C3.role_failing_wrong_ci[1] < 0)",
    )
    add(
        "c7models",
        sum(bool(v["c7"]) for doc in [core, large] for v in doc["frozen"].values()),
        CONF + "test0_core.json + test0_70b_core.json",
        "count(frozen[*].c7 == true)",
    )
    add(
        "threshold",
        0.5,
        "docs/order_to_role/FREEZE.md",
        "C4 handover: residual repair >= .5",
        status="DESIGN",
    )
    add(
        "control-limit",
        0.10,
        "docs/order_to_role/FREEZE.md",
        "C5 other-failing/random-nudge control limit",
        status="DESIGN",
    )
    add("zero", 0, CONF + "test0_core.json", "split=test0 identifier", status="IDENTIFIER")
    add(
        "CI",
        95,
        "scripts/otr_freeze_score.py",
        "95% percentile intervals (2.5th,97.5th percentiles)",
        status="DESIGN",
    )
    head_source = "results/" + core["frozen"][IDS[0]]["rf"]
    prior = read(head_source)
    add(
        "heads",
        len(prior["head_scan"]["top20"]),
        head_source,
        "len(head_scan.top20); lists frozen separately by model",
    )
    otr17 = rows("otr17_summary_dev.csv")
    stat("role-share-min", otr17, "share_role_k1", path=TAB + "otr17_summary_dev.csv")
    stat("role-share-max", otr17, "share_role_k1", "max", TAB + "otr17_summary_dev.csv")
    ref = read("results/" + otr17[0]["file"])
    add("bootstrap", ref["n_boot"], "results/" + otr17[0]["file"], "n_boot")
    add(
        "direction",
        1,
        "results/" + otr17[0]["file"],
        "results[role_layer].summary.swap_role_k1: rank-one edit",
        status="DESIGN",
    )
    bycon = rows("otr17_by_construction_dev.csv")
    parts = []
    for m in NAMES:
        r = {x["edit"]: x for x in bycon if x["model"] == m and x["group"] == "Passives and clefts"}
        parts.append(
            {
                "model": m,
                "share": float(r["swap_role_k1"]["movement"]) / float(r["reference"]["movement"]),
            }
        )
    for which in ["min", "max"]:
        stat(
            "noncanonical-" + which,
            parts,
            "share",
            which,
            TAB + "otr17_by_construction_dev.csv",
            "group=Passives and clefts; swap_role_k1.movement / reference.movement",
        )
    order_count = sum(
        float(x["movement"]) > 0
        for x in bycon
        if x["group"] == "Plain actives" and x["edit"] == "swap_order"
    )
    add(
        "order-count",
        order_count,
        TAB + "otr17_by_construction_dev.csv",
        "count(group=Plain actives, edit=swap_order, movement>0)",
    )
    coords = rows("otr18_compass_dev.csv")
    g = [r for r in coords if r["model"] == "Gemma"]
    add(
        "depths",
        len({r["layer"] for r in g}),
        TAB + "otr18_compass_dev.csv",
        "count(unique layer), model=Gemma",
    )
    for which in ["min", "max"]:
        r = (min if which == "min" else max)(g, key=lambda x: float(x["rel_depth"]))
        add(
            "geometry-" + which,
            100 * float(r["rel_depth"]),
            TAB + "otr18_compass_dev.csv",
            which + "(100*rel_depth), model=Gemma",
        )
    for key, claim, col in [
        ("repair", "C5", "top"),
        ("random", "C5", "random"),
        ("c7", "C7", "share_agent_after_prefix"),
    ]:
        pool = [{"model": m, "value": r[claim][col]} for m, r in merged.items() if col in r[claim]]
        for which in ["min", "max"]:
            stat(
                key + "-" + which,
                pool,
                "value",
                which,
                CONF + "test0_core.json + test0_70b_core.json",
                claim + "." + col,
            )
    flips = [x for x in rows("test0_head_flips.csv") if x["set"] == "core"]
    for label, col in [("flip", "top20_flip_to_correct"), ("rflip", "random20_flip_to_correct")]:
        for which in ["min", "max"]:
            r = (min if which == "min" else max)(flips, key=lambda x: float(x[col]))
            add(
                label + "-" + which,
                100 * float(r[col]),
                TAB + "test0_head_flips.csv",
                which + "(100*" + col + "), set=core; model=" + r["model"],
                "Frozen transfer k=20, all_items vs random_same_layers; conditional switching among initially wrong eligible items.",
            )
    dev = rows("paper_dev_coefficients.csv")
    for m in ["Gemma", "phi-4", "Granite", "Llama 3.3 70B"]:
        r = next(r for r in dev if r["model"] == m and r["stimuli"] == "core")
        add(
            m + ":order",
            float(r["order"]),
            TAB + "paper_dev_coefficients.csv",
            f"model={m}, stimuli=core, order",
        )
    for lang in ["es", "core"]:
        path = CONF + "test0_" + lang + ".json"
        doc = read(path)
        for which in ["min", "max"]:
            r = (min if which == "min" else max)(
                doc["table"].items(), key=lambda x: x[1]["C2"]["role_minus_function"]
            )
            add(
                lang + "-role-minus-function-" + which,
                r[1]["C2"]["role_minus_function"],
                path,
                f"table[{r[0]}].C2.role_minus_function",
            )
    slots = [r for r in rows("c2_slot_audit_dev.csv") if r["stimuli"] == "core"]
    for col in ["contrast_first_nonsubj", "contrast_second_nonsubj", "contrast_second_subj"]:
        for which in ["min", "max"]:
            stat(
                col + "-" + which, slots, col, which, TAB + "c2_slot_audit_dev.csv", "stimuli=core"
            )
    beh = rows("dev_behaviour_ci.csv")
    for col in ["bx_failing", "bx_ordinary"]:
        for which in ["min", "max"]:
            stat(col + "-" + which, beh, col, which, TAB + "dev_behaviour_ci.csv")
    battery = rows("battery_dev.csv")
    for label, q in [
        ("fronted", "By whom was someone {past}?"),
        ("failing", "Who was someone {past} by?"),
        ("named", "Who was {patient} {past} by?"),
        ("placeholder", "Who {past} someone?"),
    ]:
        rr = [
            r
            for r in battery
            if r["question"] == q and (label != "placeholder" or r["model"] == "Qwen3.8")
        ]
        # CSV rounds to three decimals; use its named raw generation file for exact values.
        rr = [
            {
                "model": r["model"],
                "accuracy": read("results/" + r["file"])["generation_accuracy"],
                "file": r["file"],
            }
            for r in rr
        ]
        for which in ["min", "max"]:
            r = (min if which == "min" else max)(rr, key=lambda x: x["accuracy"])
            add(
                label + "-" + which,
                r["accuracy"],
                "results/" + r["file"],
                "generation_accuracy; question=" + q,
            )
    formats = rows("prompt_formats_dev.csv")
    add(
        "formats",
        len({r["format"] for r in formats}),
        TAB + "prompt_formats_dev.csv",
        "count(unique format)",
    )
    add("format-cells", len(formats), TAB + "prompt_formats_dev.csv", "row count")
    stat("format-working-min", formats, "working", path=TAB + "prompt_formats_dev.csv")
    sp = read(TAB + "sp_battery_predictions.json")
    add("sp-n", len(sp), TAB + "sp_battery_predictions.json", "count(P1..P5)")
    add(
        "sp-pass",
        sum(v["held"] for v in sp.values()),
        TAB + "sp_battery_predictions.json",
        "count(held=true)",
    )
    failed = [k for k, v in sp.items() if not v["held"]]
    add(
        "sp-failed",
        int(failed[0][1:]),
        TAB + "sp_battery_predictions.json",
        "failed prediction ID",
        "P3 failed; P5 passed. P3 is a >=.90 in >=6/7 criterion, not a strict active-sentence necessity claim.",
        "MISMATCH",
    )
    vals = [{"model": m, "value": v} for m, v in sp["P1"]["values"].items()]
    stat(
        "sp-stranded-min",
        vals,
        "value",
        path=TAB + "sp_battery_predictions.json",
        condition="P1.values",
    )
    vals = [{"model": m, "value": v[0]} for m, v in sp["P2"]["values"].items()]
    for which in ["min", "max"]:
        stat(
            "sp-pass-agent-" + which,
            vals,
            "value",
            which,
            TAB + "sp_battery_predictions.json",
            "P2.values[model][0]",
        )
    full = rows("fullsentence_test0.csv")
    for r in full:
        for k in ["fs1_one", "fs1_full", "sens_full"]:
            add(
                "fs:" + dict(zip(IDS, NAMES))[r["model"]] + ":" + k,
                float(r[k]),
                TAB + "fullsentence_test0.csv",
                "model=" + r["model"] + ", " + k,
            )
    add(
        "full-predictions",
        sum(r["prediction"] not in ["", "none", "None", "not preregistered"] for r in full),
        TAB + "fullsentence_test0.csv",
        "count(prediction not none); each fs1_matches_prediction=True",
    )
    old = rows("otr12_knockout_dev.csv")
    old = [r for r in old if r["question"] == "working"]
    strong = [r for r in old if r["model"] != "OLMo"]
    add(
        "knock-models",
        len(strong),
        TAB + "otr12_knockout_dev.csv",
        "count(question=working,model!=OLMo)",
    )
    for which in ["min", "max"]:
        r = (min if which == "min" else max)(strong, key=lambda x: float(x["top_removed"]))
        add(
            "knock-" + which,
            100 * float(r["top_removed"]),
            TAB + "otr12_knockout_dev.csv",
            which + "(100*top_removed), question=working; model=" + r["model"],
        )
    r = next(r for r in old if r["model"] == "OLMo")
    add(
        "knock-OLMo",
        100 * float(r["top_removed"]),
        TAB + "otr12_knockout_dev.csv",
        "100*top_removed, question=working,model=OLMo",
    )
    med = [r for r in rows("otr16_mediation_dev.csv") if r["model"] != "Qwen3.8"]
    add(
        "med-models",
        len(med),
        TAB + "otr16_mediation_dev.csv",
        "count(rows excluding Qwen3.8 low-coverage shares)",
    )
    for which in ["min", "max"]:
        stat(
            "med-" + which,
            med,
            "through_heads",
            which,
            TAB + "otr16_mediation_dev.csv",
            "excluding Qwen3.8",
        )
    blocks = ["core", "bx-transitive", "es", "gl", "70b_core", "70b_bx-transitive"]
    totalpass = totaln = 0
    for block in blocks:
        path = CONF + "test0_" + block + ".json"
        doc = read(path)
        vs = [
            r["verdict"]
            for m in doc["table"].values()
            for r in m.values()
            if r.get("verdict") in ["PASS", "FAIL"]
        ]
        add(block + "-pass", vs.count("PASS"), path, "count(table[*].*.verdict=PASS)")
        add(block + "-n", len(vs), path, "count(verdict in {PASS,FAIL})")
        totalpass += vs.count("PASS")
        totaln += len(vs)
    add(
        "total-pass",
        totalpass,
        CONF + "test0_*.json",
        "sum(PASS counts over six named frozen blocks)",
    )
    add("total-n", totaln, CONF + "test0_*.json", "sum(claim counts over six named frozen blocks)")
    add("failed-n", totaln - totalpass, CONF + "test0_*.json", "count(FAIL over six named blocks)")
    es = read(CONF + "test0_es.json")["table"][IDS[0]]["C3"]
    for key, field in [
        ("gemma-es-diff", "c2_minus_c3"),
        ("gemma-es-lo", "c2_minus_c3_ci"),
        ("gemma-es-hi", "c2_minus_c3_ci"),
    ]:
        idx = 0 if key.endswith("lo") else 1
        v = es[field][idx] if isinstance(es[field], list) else es[field]
        add(
            key,
            v,
            CONF + "test0_es.json",
            f"table[{IDS[0]}].C3.{field}" + (f"[{idx}]" if isinstance(es[field], list) else ""),
        )
    return F


# A reviewed source for each numeric occurrence, in reading order within each paragraph.
# Identifiers such as phi-4 and C5 are excluded before this mapping is applied.
MAP = {
    0: "one models 14B 72B direction negative heads heads failed-n models languages full-predictions wiki",
    1: "one two",
    2: "1B",
    3: "two",
    4: "three four one three models labs",
    5: "findings",
    6: "models direction",
    7: "formats models negative full-predictions full-predictions",
    8: "threshold two OLMo:depth Qwen3.8:depth models",
    9: "heads repair-min repair-max two random-max flip-min flip-max rflip-min rflip-max",
    10: "failed-n failed-n",
    11: "two",
    12: "bootstrap",
    13: "depths geometry-min geometry-max models",
    14: "one one four three",
    15: "three phi-4:C2:role qwen72-role models qwen72-function Granite:C2:function Gemma:order phi-4:order Granite:order llama70-order one",
    16: "es-role-minus-function-min es-role-minus-function-max core-role-minus-function-min core-role-minus-function-max coremodels",
    17: "contrast_first_nonsubj-min contrast_first_nonsubj-max contrast_second_nonsubj-min contrast_second_nonsubj-max contrast_second_subj-min contrast_second_subj-max coremodels",
    18: "CI",
    19: "direction two role-share-min role-share-max noncanonical-min noncanonical-max order-count models",
    20: "two models",
    21: "models one Granite:C1:failing phi-4:C1:failing bx_failing-min bx_failing-max bx_ordinary-min",
    22: "fronted-min fronted-max failing-min failing-max coremodels named-min placeholder-min formats format-working-min format-cells",
    23: "one sp-participants sp-stranded-min models sp-pass-agent-min sp-pass-agent-max sp-n sp-pass sp-failed",
    24: "fs:phi-4:fs1_one fs:phi-4:fs1_full fs:Qwen3.8:fs1_one fs:Qwen3.8:fs1_full fs:Gemma:fs1_one fs:Gemma:fs1_full fs:OLMo:fs1_one fs:OLMo:fs1_full fs:Granite:fs1_one fs:Granite:fs1_full full-predictions fs:OLMo:sens_full qwen72-fs-one qwen72-fs-full",
    25: "one",
    26: "models negative Qwen3.8:C3:role_failing_wrong phi-4:C3:role_failing_wrong OLMo:C3:role_failing_wrong llama70-wrong qwen72-wrong Gemma:C3:role_failing_wrong Granite:C3:role_failing_wrong",
    27: "c7-min c7-max c7models",
    28: "two threshold OLMo:depth Qwen3.8:depth models",
    29: "phi-4:C6:damage Granite:C6:damage models one",
    30: "heads repair-min repair-max two heads random-max flip-min flip-max rflip-min rflip-max coremodels",
    31: "two-analyses knock-min knock-max knock-models knock-OLMo heads med-min med-max med-models",
    32: "zero coremodels core-pass core-n bx-transitive-pass bx-transitive-n es-pass es-n gl-pass gl-n 70B 70b_core-pass 70b_core-n 70b_bx-transitive-pass 70b_bx-transitive-n total-pass total-n full-predictions",
    33: "phi-4:C5:top one two phi-4:C5:other_failing control-limit one gemma-es-diff gemma-es-lo gemma-es-hi",
    34: "two supporting-results sp-participants",
    35: "one direction order-count models",
    36: "two one",
    37: "two phi-4:C1:estimate two",
}


def resolve_aliases(F):
    aliases = {
        "qwen72-role": "Qwen2.5 72B:C2:role",
        "qwen72-function": "Qwen2.5 72B:C2:function",
        "llama70-order": "Llama 3.3 70B:order",
        "llama70-wrong": "Llama 70B:C3:role_failing_wrong",
        "qwen72-wrong": "Qwen2.5 72B:C3:role_failing_wrong",
        "qwen72-fs-one": "fs:Qwen2.5 72B:fs1_one",
        "qwen72-fs-full": "fs:Qwen2.5 72B:fs1_full",
    }
    for a, b in aliases.items():
        F[a] = F[b]


def numeric(token):
    if token.lower() in WORDS:
        return WORDS[token.lower()], None
    clean = token.rstrip("B").replace(",", "")
    return float(clean), len(clean.split(".")[1]) if "." in clean else 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manuscript", type=Path, required=True)
    p.add_argument("--out", type=Path, default=PAPER / "NUMBER_AUDIT.md")
    p.add_argument("--tables", type=Path, default=PAPER / "results/tables")
    args = p.parse_args()
    raw = args.manuscript.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED, (
        "Manuscript changed: update the reviewed source map before auditing this version."
    )
    source = raw.decode()
    U = units(source)
    assert len(U) == 38, len(U)
    F = facts()
    resolve_aliases(F)
    records = []
    for i, u in enumerate(U):
        keys = MAP[i].split()
        assert len(keys) == len(u["tokens"]), (i, keys, u["tokens"])
        for j, (token, key) in enumerate(zip(u["tokens"], keys), 1):
            fact = F[key]
            value, places = numeric(token)
            actual = fact["value"]
            status = fact["status"]
            note = fact["note"]
            if actual is not None and status not in ["MISMATCH", "MISSING", "NEEDS_QUALIFIER"]:
                equal = (
                    (value == actual)
                    if places is None
                    else abs(value - round(actual, places)) < 1e-10
                )
                # "at least .88/.91" and "at most .05" are rounded descriptive bounds.
                if not equal:
                    status = "MISMATCH"
                    note += " Stored value rounds to " + str(round(actual, places or 0)) + "."
            records.append(
                {
                    "id": f"{i + 1}.{j}",
                    "section": u["section"],
                    "line": u["line"],
                    "quoted_number": token,
                    "source_value": actual,
                    "status": status,
                    "source": fact["source"],
                    "field": fact["field"],
                    "note": note,
                    "paragraph": u["text"],
                }
            )
    # Explicitly map the two numerical tables embedded in Results, cell by cell.
    summary = next(
        m.group()
        for m in re.finditer(r"\\begin\{table\*\}[\s\S]*?\\end\{table\*\}", source)
        if "\\label{tab:summary}" in m.group()
    )
    dev = rows("paper_dev_coefficients.csv")
    core = read(CONF + "test0_core.json")
    large = read(CONF + "test0_70b_core.json")
    for line in summary.splitlines():
        if " & " not in line or line.startswith("Model"):
            continue
        cells = line.rstrip("\\").split(" & ")
        short = cells[0]
        model = IDS[NAMES.index(short)]
        doc = core if model in core["table"] else large
        r = doc["table"][model]
        fr = doc["frozen"][model]
        d = next(
            x
            for x in dev
            if x["model"] in [short, "Llama 3.3 70B" if short == "Llama 70B" else short]
            and x["stimuli"] == "core"
        )
        path = CONF + ("test0_core.json" if doc is core else "test0_70b_core.json")
        expected = (
            [
                (fr["role"], path, "frozen.role"),
                (fr["role"] / fr["n_layers"], path, "frozen.role / n_layers"),
            ]
            + [
                (float(d[k]), TAB + "paper_dev_coefficients.csv", k)
                for k in ["role", "role_lo", "role_hi"]
            ]
            + [
                (r["C2"]["role"], path, "C2.role"),
                (r["C2"]["function"], path, "C2.function"),
                (r["C4"]["frozen"], path, "C4.frozen"),
                (fr["n_layers"], path, "frozen.n_layers"),
                (r["C5"]["top"], path, "C5.top"),
                (r["C5"]["random"], path, "C5.random"),
            ]
        )
        tokens = NUM.findall(" ".join(cells[1:]))
        assert len(tokens) == len(expected)
        for j, (token, (actual, path, field)) in enumerate(zip(tokens, expected), 1):
            value, places = numeric(token)
            records.append(
                {
                    "id": f"T-summary-{short}-{j}",
                    "section": "Results table: summary",
                    "line": source[: source.index(line)].count("\n") + 1,
                    "quoted_number": token,
                    "source_value": actual,
                    "status": "VERIFIED"
                    if abs(value - round(actual, places)) < 1e-10
                    else "MISMATCH",
                    "source": path,
                    "field": f"model={model}; {field}",
                    "note": "",
                    "paragraph": line,
                }
            )
    behaviour = next(
        m.group()
        for m in re.finditer(r"\\begin\{table\}[\s\S]*?\\end\{table\}", source)
        if "\\label{tab:behaviour}" in m.group()
    )
    for line in behaviour.splitlines():
        if " & " not in line or line.startswith("Model"):
            continue
        cells = line.rstrip("\\").split(" & ")
        short = cells[0]
        model = IDS[NAMES.index(short)]
        for language, cell in zip(["core", "es", "gl"], cells[1:]):
            if cell.strip() == "--":
                continue
            tag = "70b_core" if language == "core" and short in NAMES[5:] else language
            path = CONF + "test0_" + tag + ".json"
            r = read(path)["table"][model]["C1"]
            tokens = NUM.findall(cell)
            for token, k in zip(tokens, ["failing", "working"]):
                value, places = numeric(token)
                records.append(
                    {
                        "id": f"T-behaviour-{short}-{language}-{k}",
                        "section": "Results table: behaviour",
                        "line": source[: source.index(line)].count("\n") + 1,
                        "quoted_number": token,
                        "source_value": r[k],
                        "status": "VERIFIED"
                        if abs(value - round(r[k], places)) < 1e-10
                        else "MISMATCH",
                        "source": path,
                        "field": f"table[{model}].C1.{k}",
                        "note": "",
                        "paragraph": line,
                    }
                )
    # Publish numeric provenance without copying manuscript paragraphs into the repository.
    for record in records:
        record.pop("paragraph", None)
    args.tables.mkdir(parents=True, exist_ok=True)
    with (args.tables / "number_audit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    issues = [r for r in records if r["status"] in ["MISSING", "MISMATCH", "NEEDS_QUALIFIER"]]
    out = [
        "# Manuscript number audit",
        "",
        f"Snapshot SHA-256: `{EXPECTED}`. Audited against main `05936bb` and the live Overleaf source on 7 December 2026. The read-only browser capture matched the local snapshot (69,567 characters; matching independent whole-text fingerprints). No manuscript text was changed.",
        "",
        "Scope: abstract, introduction, results and discussion, including figure captions and both numerical tables embedded in Results. Each occurrence has a reviewed source-field mapping; repeated numbers are recorded separately. Model version identifiers (for example phi-4 and Qwen3.8), citation keys, reference/label identifiers and LaTeX layout dimensions are excluded. Explicit parameter ranges and counts are included. Positional words first/second and temporal once are not treated as empirical quantities. DESIGN denotes a methodological count or threshold; DOCUMENTED denotes a stated release/model size rather than a new independent measurement.",
        "",
        "Re-run with `python papers/order-to-role/analysis/number_audit.py --manuscript /path/to/acl_latex.tex`. The script rejects a changed manuscript hash rather than silently reusing this map. The full machine-readable occurrence ledger is [number_audit.csv](results/tables/number_audit.csv).",
        "",
        f"Coverage: **{len(records)} numeric occurrences**; **{sum(r['status'] == 'MISSING' for r in records)} MISSING**, **{sum(r['status'] == 'MISMATCH' for r in records)} MISMATCH**, **{sum(r['status'] == 'NEEDS_QUALIFIER' for r in records)} NEEDS_QUALIFIER**. A matching rounded value verifies the reported number, not the strength of the surrounding scientific interpretation.",
        "",
        "## Missing, mismatching or qualified occurrences",
        "",
    ]
    for r in issues:
        out.append(
            f"- **{r['status']} {r['id']}**, {r['section']}, source line {r['line']}: `{r['quoted_number']}` vs source `{r['source_value']}`. {r['note']} Source: `{r['source']}` — `{r['field']}`."
        )
    out += [
        "",
        "## Additional interpretation and currency notes",
        "",
        "- The C3 point estimate is negative in six models; the interval is wholly below zero in five. The five-model reversal wording needs to state that confidence-interval criterion. Gemma is the additional negative point estimate.",
        "- The question-family battery failed P3, not P5. P3 predicted >=.90 on passive sentences in at least six of seven models; five met it. P5 concerns the hardest preposition frame and passed.",
        "- The older knockout paragraph describes OTR-12 development results, correctly matching that older table. It does not report the separately frozen OTR-19 test1 result. New OTR-19 TeX exports are provided separately; OTR-20 is also absent from this manuscript snapshot.",
        "- Outside the requested four sections, the Methods claim that test sets 1–3 remain unopened is stale: OTR-19 used test1 under FREEZE_KNOCKOUT.md. This audit does not edit that sentence.",
        "- The mediation statement that random heads carry “none” is an approximation: Granite through_random=.0278, with interval [.0112,.0434] in dev_otr16_ci.csv. Preserve the conditional by-effect denominator and the Qwen3.8 low-coverage exclusion.",
        "- C5 switching percentages use the frozen transfer k=20 all_items/random_same_layers comparison. They are conditional next-token switching rates, not generated-answer accuracies.",
        "- WIKI-ROLES 7,923 is the documented released count after loader exclusions, not the raw extraction kept total. The item file was not downloaded again in this audit.",
        "",
        "## Occurrence ledger",
        "",
        "| ID | Section / source line | Reported | Stored / derived | Status | Source and field |",
        "|:--|:--|:--|:--|:--|:--|",
    ]
    for r in records:
        value = "—" if r["source_value"] is None else f"{r['source_value']:.8g}"
        location = (r["source"] + " — " + r["field"]).replace("|", "\\|")
        out.append(
            f"| {r['id']} | {r['section']}:{r['line']} | {r['quoted_number']} | {value} | {r['status']} | `{location}` |"
        )
    args.out.write_text("\n".join(out) + "\n")
    print(len(records), "occurrences;", len(issues), "flagged occurrences")


if __name__ == "__main__":
    main()
