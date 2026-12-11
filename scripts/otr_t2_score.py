#!/usr/bin/env python3
"""Score only blocks D, R and S of docs/order_to_role/FREEZE_TEST2.md.

No models or stimuli are loaded. Run AFTER the frozen test2 jobs have finished:
    python scripts/otr_t2_score.py --results results --out test2_score.json

OTR-21 files are read from results/faithfulness_test2/ by default. Explicit
--otr17/--otr21/--otr03 file lists override discovery for their block. Duplicate
runs are rejected, rather than choosing an outcome. Missing and invalid inputs
are reported alongside every claimed and unclaimed cell (exit status 2).

Shares are ratios of item means, not means of item ratios. All intervals use
2,000 family resamples, seed 2026. Contrasts share resamples and matched items.
D uses the original OTR-17 multinomial bootstrap; R uses OTR-21's family draws;
S reuses the development slot regression with a paired second-minus-first CI.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N_BOOT, SEED = 2000, 2026
VERSION = "1.0.0"
FROZEN = {
    "google/gemma-4-31B-it": 28,
    "Qwen/Qwen3.8-27B": 29,
    "microsoft/phi-4": 15,
    "allenai/Olmo-3.1-32B-Instruct": 18,
    "ibm-granite/granite-4.2-30b": 37,
    "meta-llama/Llama-3.3-70B-Instruct": 34,
    "Qwen/Qwen2.5-72B-Instruct": 48,
}
CORE = tuple(FROZEN)[:5]
Q38, OLMO, Q72 = tuple(FROZEN)[1], tuple(FROZEN)[3], tuple(FROZEN)[6]
RETAIN = (tuple(FROZEN)[0], tuple(FROZEN)[2], tuple(FROZEN)[4], tuple(FROZEN)[5])
CONSTRUCTIONS = ("active", "passive", "object_cleft", "by_cleft")
CLAIMS = {
    "D1": tuple(FROZEN), "D2": tuple(FROZEN),
    "D3": tuple(m for m in FROZEN if m != Q38), "D4": tuple(FROZEN),
    "R1": RETAIN, "R2": RETAIN, "R3": (Q72,), "R4": (Q38, OLMO),
    "S1": CORE, "S2": CORE, "S3": CORE,
}


def draws(families, *, retention=False):
    n = len(families)
    if not n:
        raise ValueError("no eligible name-pair families")
    rng = np.random.default_rng(SEED)
    if retention:
        # Same RNG calls as otr21_faithfulness.summarise, without duplicating records.
        return np.array([np.bincount(rng.choice(n, n), minlength=n) for _ in range(N_BOOT)])
    return rng.multinomial(n, np.full(n, 1 / n), size=N_BOOT)


def statistic(estimate, boot):
    boot = np.asarray(boot, float)
    boot = boot[np.isfinite(boot)]
    return dict(estimate=float(estimate), ci95=np.percentile(boot, [2.5, 97.5]).tolist()
                if len(boot) else [float("nan"), float("nan")], n_boot_valid=len(boot))


def divide(num, den, eps=1e-9):
    num, den = np.asarray(num, float), np.asarray(den, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.abs(den) > eps, num / den, np.nan)


def aggregate(records, columns, families):
    pos = {f: i for i, f in enumerate(families)}
    sums = np.zeros((len(families), len(columns)))
    for r in records:
        sums[pos[r["family_id"]]] += [fn(r) for fn in columns]
    return sums


def verdict(ok, **details):
    return dict(status="PASS" if ok else "FAIL", **details)


def interval_rule(s, threshold, *, lower=True, inclusive=True):
    v = s["ci95"][0 if lower else 1]
    if not math.isfinite(v):
        return False
    return (v >= threshold if inclusive else v > threshold) if lower else v <= threshold


def direction_share(records, edit, families=None, weights=None):
    if not records:
        raise ValueError("no baseline-correct items in a required construction group")
    if families is None:
        families = sorted({r["family_id"] for r in records})
    if weights is None:
        weights = draws(families)
    sums = aggregate(records, [lambda r: r[edit] - r["ld"],
                               lambda r: r["reference"] - r["ld"]], families)
    total, boot = sums.sum(0), weights @ sums
    with np.errstate(divide="ignore", invalid="ignore"):
        dist = boot[:, 0] / boot[:, 1]
    # Match OTR-17's point-estimate guard on the mean reference movement.
    return statistic(divide(total[0] / len(records), total[1] / len(records)), dist), dist


def score_d(data):
    model = data["model"]
    layer = FROZEN[model]
    if data["role_layer"] != layer:
        raise ValueError(f"expected frozen role layer {layer}")
    items = data["results"][str(layer)]["items"]
    items = [r for r in items if r["ld"] > 0 and r["construction"] in CONSTRUCTIONS]
    active = [r for r in items if r["construction"] == "active"]
    marked = [r for r in items if r["construction"] != "active"]
    role, _ = direction_share(marked, "swap_role_k1")
    families = sorted({r["family_id"] for r in items})
    weights = draws(families)
    p, bp = direction_share(marked, "swap_role_k1", families, weights)
    a, ba = direction_share(active, "swap_role_k1", families, weights)
    difference = statistic(p["estimate"] - a["estimate"], bp - ba)
    order, _ = direction_share(active, "swap_order")
    # Absolute value BEFORE averaging directions: opposite signs must not cancel.
    keys = sorted(k for k in items[0] if re.fullmatch(r"swap_random_k1_\d+", k))
    if len(keys) != data["n_random"] or not keys:
        raise ValueError("missing rank-one random direction draws")
    random = {k: direction_share(items, k)[0]["estimate"] for k in keys}
    mean_abs = float(np.mean(np.abs(list(random.values()))))
    out = {
        "D1": verdict(interval_rule(role, .50), share=role),
        "D2": verdict(interval_rule(difference, 0, inclusive=False), difference=difference),
        "D3": verdict(interval_rule(order, 0, inclusive=False), share=order),
        "D4": verdict(math.isfinite(mean_abs) and mean_abs < .05,
                      mean_absolute_random_share=mean_abs, random_shares=random),
    }
    return out


def retention_stats(records, scope, question):
    def value(r, cond):
        def qval(q):
            v = r[q]
            if cond == "base":
                return v["baseline"]
            if cond == "random":
                xs = v[scope]["keep_random"]
                if not xs:
                    raise ValueError("empty random-head control")
                return sum(xs) / len(xs)
            return v[scope]["keep_top" if cond == "top" else cond]
        return qval("working") - qval("failing") if question == "gap" else qval(question)

    families = sorted({r["family_id"] for r in records})
    weights = draws(families, retention=True)
    sums = aggregate(records, [lambda r, c=c: value(r, c) for c in ("base", "none", "top", "random")], families)
    total, boot = sums.sum(0), weights @ sums
    den, bden = total[0] - total[1], boot[:, 0] - boot[:, 1]
    # OTR-21 defines F from means with an epsilon of 1e-6, not from sums.
    sizes = aggregate(records, [lambda r: 1.0], families)[:, 0]
    n, bn = sizes.sum(), weights @ sizes
    top = divide((total[2] - total[1]) / n, den / n, 1e-6)
    random = divide((total[3] - total[1]) / n, den / n, 1e-6)
    bt = divide((boot[:, 2] - boot[:, 1]) / bn, bden / bn, 1e-6)
    br = divide((boot[:, 3] - boot[:, 1]) / bn, bden / bn, 1e-6)
    removed = float(divide(den / n, total[0] / n, eps=0))
    return dict(top=statistic(top, bt), random=statistic(random, br),
                top_minus_random=statistic(top - random, bt - br),
                share_removed=removed, gate=math.isfinite(removed) and removed >= .50,
                mean_margin=dict(zip(("full", "none", "top", "random"), (total / n).tolist())),
                n_items=len(records), n_families=len(families))


def score_r(data):
    records = data["records"]
    working = retention_stats(records, "from_first", "working")
    gap = retention_stats(records, "from_first", "gap")
    head_layers = retention_stats(records, "head_layers", "working")

    def recovery(s, threshold):
        return s["gate"] and interval_rule(s["top"], threshold) and interval_rule(s["top_minus_random"], 0, inclusive=False)

    return {
        "R1": verdict(recovery(working, .70), **working),
        "R2": verdict(recovery(gap, .50), **gap),
        "R3": verdict(head_layers["gate"] and working["gate"] and
                      interval_rule(head_layers["top"], .70) and
                      interval_rule(working["top"], .40, lower=False),
                      head_layers=head_layers, from_first=working),
        "R4": verdict(math.isfinite(working["share_removed"]) and working["share_removed"] < .50,
                      share_removed=working["share_removed"], gate=working["gate"]),
    }


def score_s(data):
    sys.path.insert(0, str(ROOT / "papers" / "order-to-role" / "analysis"))
    from c2_slot_audit import analyse
    layer = FROZEN[data["model"]]
    if layer not in data["layers"]:
        raise ValueError(f"missing exact frozen role layer {layer}")
    if any(r["source_construction"] not in CONSTRUCTIONS for r in data["records"]):
        raise ValueError("block S requires core stimuli")
    res = analyse(data, layer, paired=True)

    def s(key):
        x = res[key]
        return dict(estimate=float(x["role"]), ci95=[float(x["role_lo"]), float(x["role_hi"])])

    first, second, difference = s("first_name"), s("second_name"), s("second_minus_first")
    return {
        "S1": verdict(interval_rule(second, .50), second_name=second),
        "S2": verdict(interval_rule(difference, 0, inclusive=False), second_minus_first=difference),
        "S3": verdict(interval_rule(first, .50, lower=False), first_name=first),
    }


def read_inputs(paths, block):
    found = {}
    for path in sorted(paths):
        path = Path(path)
        data = json.loads(path.read_text())
        model = data["model"]
        # OTR-03 at the frozen commit records its split in the filename only.
        filename_split = block == "S" and f"otr03_{model.replace('/', '__')}_test2_" in path.name
        if data.get("split", "test2" if filename_split else None) != "test2":
            raise ValueError(f"{path}: expected split test2")
        if model not in (CORE if block == "S" else FROZEN):
            raise ValueError(f"{path}: model not claimed in block {block}: {model}")
        if model in found:
            raise ValueError(f"duplicate block {block} run for {model}; supply explicit file lists")
        if block == "S" and (data.get("agent_question") is not None or data.get("stimuli", "otr") != "otr"):
            raise ValueError(f"{path}: block S requires the core working-question OTR-03 run")
        found[model] = (data, dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return found


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--retention-results", type=Path, help="default: RESULTS/faithfulness_test2")
    for name in ("otr17", "otr21", "otr03"):
        ap.add_argument(f"--{name}", nargs="+", type=Path, help="explicit input files (no automatic run selection)")
    ap.add_argument("--out", type=Path, default=Path("test2_score.json"))
    args = ap.parse_args(argv)
    retention = args.retention_results or args.results / "faithfulness_test2"
    paths = {
        "D": args.otr17 if args.otr17 is not None else args.results.glob("otr17_*_test2_2*.json"),
        "R": args.otr21 if args.otr21 is not None else retention.glob("otr21_*_test2_2*.json"),
        "S": args.otr03 if args.otr03 is not None else args.results.glob("otr03_*_test2_2*.json"),
    }
    report = dict(scorer_version=VERSION, freeze="docs/order_to_role/FREEZE_TEST2.md",
                  freeze_commit="67115e1", split="test2", n_boot=N_BOOT, seed=SEED,
                  models={}, errors=[])
    inputs = {}
    for block, files in paths.items():
        try:
            inputs[block] = read_inputs(files, block)
        except (ValueError, KeyError, OSError) as exc:
            inputs[block] = {}
            report["errors"].append(f"{block}: {exc}")
    incomplete = bool(report["errors"])
    for model in FROZEN:
        row = {}
        for block, score in (("D", score_d), ("R", score_r), ("S", score_s)):
            source, cells, error = None, {}, None
            if model in inputs[block]:
                data, source = inputs[block][model]
                try:
                    cells = score(data)
                except (ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
                    error = str(exc)
            for claim, claimed in CLAIMS.items():
                if not claim.startswith(block):
                    continue
                if model not in claimed:
                    row[claim] = dict(status="not claimed")
                elif error:
                    row[claim] = dict(status="INVALID", error=error, source=source)
                    incomplete = True
                elif claim not in cells:
                    row[claim] = dict(status="MISSING")
                    incomplete = True
                else:
                    row[claim] = dict(**cells[claim], source=source)
                print(f"{model} {claim}: {row[claim]['status']}")
        report["models"][model] = row
    counts = {}
    for row in report["models"].values():
        for cell in row.values():
            counts[cell["status"]] = counts.get(cell["status"], 0) + 1
    report["counts"] = counts
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(clean_json(report), indent=2, allow_nan=False) + "\n")
    print(f"Wrote {args.out}: {counts}")
    return 2 if incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())
