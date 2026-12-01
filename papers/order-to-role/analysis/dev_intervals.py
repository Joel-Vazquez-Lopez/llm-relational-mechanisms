"""Family-bootstrap intervals for the development (exploratory) analyses of Order-to-Role.

Adds what the archived dev tables lack, from the same archived result files and with the frozen
scorer's resampling conventions (name-pair families, 2,000 resamples, seed 2026, percentile 95%):

  dev_behaviour_ci.csv   generation accuracy, ordinary vs failing question (core paired; BX)
  dev_role_code_ci.csv   OTR-03 role / function / order at the frozen role layer (core and BX), and
                         a bootstrap interval for the role-peak layer itself
  dev_otr16_ci.csv       OTR-16 "by" -> heads -> answer mediation (all OTR-16 dev files present),
                         drawn as figures/fig6_otr16_mediation.svg

Not covered, because the archived files keep only means: OTR-09 head repair and the handover layer
(no per-item values), OTR-13 "by" damage. OTR-14 already stores intervals.

  python papers/order-to-role/analysis/dev_intervals.py --results results --out papers/order-to-role/results/tables
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "scripts"))
import build_results as B  # noqa: E402
import otr_freeze_score as S  # noqa: E402

N_BOOT, SEED = 2000, 2026


def family_of_item(item_id: str) -> str:
    return "|".join(sorted(item_id.split(":")[0].split(">")))


def boot_counts(fams, rng, n=N_BOOT):
    """Multinomial family counts: row b = how often each family is drawn in resample b."""
    k = len(fams)
    return rng.multinomial(k, np.full(k, 1 / k), size=n)


def pct(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (np.nan, np.nan)


def mean_ci(values_by_family: dict, rng):
    """Mean over items, resampling families. values_by_family: family -> list of item values."""
    fams = sorted(values_by_family)
    S_ = np.array([sum(values_by_family[f]) for f in fams], float)
    N_ = np.array([len(values_by_family[f]) for f in fams], float)
    c = boot_counts(fams, rng)
    return float(S_.sum() / N_.sum()), pct((c @ S_) / (c @ N_))


def rows_of(res, name):
    return json.load(open(os.path.join(res, name)))["rows"]


# ----------------------------------------------------------------------------- behaviour
def behaviour(res):
    out = []
    for label, slug, *_ in B.MODELS:
        rng = np.random.default_rng(SEED)
        r = {"model": B.SHORT[slug]}
        fail = B.pick(res, f"otrgen_{slug}_dev_q-who-was-someone-past-by_2026112*")
        work = B.pick(res, f"otrgen_{slug}_dev_q-who-was-the-ing-done-by_2026112*")
        if fail and work:
            F = {x["item_id"]: x for x in rows_of(res, fail)}
            W = {x["item_id"]: x for x in rows_of(res, work)}
            ids = sorted(set(F) & set(W))
            fams = sorted({family_of_item(i) for i in ids})
            pos = {f: j for j, f in enumerate(fams)}
            sw, sf, n = np.zeros(len(fams)), np.zeros(len(fams)), np.zeros(len(fams))
            for i in ids:
                j = pos[family_of_item(i)]
                sw[j] += bool(W[i]["correct"])
                sf[j] += bool(F[i]["correct"])
                n[j] += 1
            c = boot_counts(fams, rng)
            bw, bf = (c @ sw) / (c @ n), (c @ sf) / (c @ n)
            r.update(core_working=sw.sum() / n.sum(), core_working_lo=pct(bw)[0], core_working_hi=pct(bw)[1],
                     core_failing=sf.sum() / n.sum(), core_failing_lo=pct(bf)[0], core_failing_hi=pct(bf)[1],
                     core_diff=(sw.sum() - sf.sum()) / n.sum(), core_diff_lo=pct(bw - bf)[0],
                     core_diff_hi=pct(bw - bf)[1], core_n=len(ids), core_families=len(fams))
        bo = B.pick(res, f"otrgen_{slug}_dev_bx-transitive_2*")
        bf_ = B.pick(res, f"otrgen_{slug}_dev_bx-transitive_q-who-was-someone-pp-by_2*")
        if bo and bf_:
            for key, name in (("bx_ordinary", bo), ("bx_failing", bf_)):
                vals = {}
                for x in rows_of(res, name):
                    vals.setdefault(family_of_item(x["item_id"].split(":", 1)[1] if x["item_id"].startswith("bx")
                                                   else x["item_id"]), []).append(float(bool(x["correct"])))
                m, (lo, hi) = mean_ci(vals, rng)
                r.update({key: m, f"{key}_lo": lo, f"{key}_hi": hi, f"{key}_n": sum(map(len, vals.values()))})
        out.append(r)
    return out


# ----------------------------------------------------------------------------- role code
def otr03_profile_at(d, layer):
    L = d["layers"]
    j = int(np.argmin([abs(x - layer) for x in L]))
    p = d["profile"]
    row = {"layer": L[j]}
    for k in ("role", "function", "order"):
        row[k] = p[k]["coef"][j]
        row[f"{k}_lo"], row[f"{k}_hi"] = p[k]["ci95"][j]
    return row


def role_peak_ci(d, rng, n_boot=500):
    """Bootstrap the argmax layer of the role coefficient (families resampled jointly across layers)."""
    recs = [r for r in d["records"] if r.get("base_correct") is not False]
    nuis = ("source_slot",) if len({r["role_asked"] for r in recs}) > 1 else ()
    codes = S.CODES + nuis
    i_role = 1 + S.CODES.index("role")
    per_layer = []
    fam_all = set()
    for li in range(len(d["layers"])):
        g = S._otr03_groups(recs, li, codes)
        fams, XtX, Xty = S._otr03_family_moments(g)
        per_layer.append((fams, XtX, Xty))
        fam_all |= set(fams)
    fam_all = sorted(fam_all)
    pos = {f: i for i, f in enumerate(fam_all)}
    point = []
    for fams, XtX, Xty in per_layer:
        point.append(S._solve_weighted(XtX, Xty, np.ones(len(fams)))[i_role])
    counts = boot_counts(fam_all, rng, n_boot)
    peaks = []
    for c in counts:
        coefs = [S._solve_weighted(XtX, Xty, c[[pos[f] for f in fams]].astype(float))[i_role]
                 for fams, XtX, Xty in per_layer]
        peaks.append(d["layers"][int(np.nanargmax(coefs))])
    return d["layers"][int(np.nanargmax(point))], pct(peaks), point


def role_code(res):
    out = []
    for label, slug, nL, role, by, ho in B.MODELS:
        rng = np.random.default_rng(SEED)
        d = B.load(res, B.FREEZE_FILES[slug]["otr03"])
        r = {"model": B.SHORT[slug], "n_layers": nL, "frozen_role_layer": role}
        r.update({f"core_{k}": v for k, v in otr03_profile_at(d, role).items()})
        peak, (lo, hi), point = role_peak_ci(d, rng)
        stored = d["profile"]["role"]["coef"]
        assert np.allclose(point, stored, atol=1e-6, equal_nan=True), f"refit != stored profile for {slug}"
        r.update(core_role_peak=peak, core_role_peak_lo=lo, core_role_peak_hi=hi)
        bx = B.pick(res, f"otr03_{slug}_dev_bx-transitive_2*", keep=lambda f: "_aq_" not in f)
        if bx:
            r.update({f"bx_{k}": v for k, v in otr03_profile_at(B.load(res, bx), role).items()})
        out.append(r)
    return out


# ----------------------------------------------------------------------------- OTR-16
def otr16(res):
    out = []
    for f in sorted(glob.glob(os.path.join(res, "otr16_*_dev_2*.json"))):
        d = json.load(open(f))
        rng = np.random.default_rng(SEED)
        recs = d["items"]
        shared = [x for x in recs if x["in_shares"]]
        r = {"model": d["model"], "n_layers": d["n_layers"], "by_layer": d["by_layer"], "n_items": len(recs),
             "n_in_shares": len(shared), "n_families_in_shares": len({x["family_id"] for x in shared})}
        for key, pool in (("by_repair", recs), ("mediated", shared), ("blocked", shared),
                          ("mediated_random", shared)):
            vals = {}
            for x in pool:
                if x[key] is not None:
                    vals.setdefault(x["family_id"], []).append(x[key])
            if vals:
                m, (lo, hi) = mean_ci(vals, rng)
                r.update({key: m, f"{key}_lo": lo, f"{key}_hi": hi,
                          f"{key}_median": float(np.median([v for vs in vals.values() for v in vs]))})
        eff = np.array([x["ld_by"] - x["ld_failing"] for x in recs])
        r["median_by_effect_logits"] = float(np.median(eff))
        r["file"] = os.path.basename(f)
        out.append(r)
    return out


def fig_otr16(rows, path):
    import matplotlib.pyplot as plt
    short = {"google/gemma-4-31B-it": "Gemma", "microsoft/phi-4": "phi-4", "allenai/Olmo-3.1-32B-Instruct": "OLMo",
             "Qwen/Qwen3.8-27B": "Qwen3.8", "ibm-granite/granite-4.2-30b": "Granite",
             "meta-llama/Llama-3.3-70B-Instruct": "Llama 70B", "Qwen/Qwen2.5-72B-Instruct": "Qwen2.5 72B"}
    rows = sorted(rows, key=lambda r: -(r.get("mediated") or 0) if r["n_in_shares"] >= 0.5 * r["n_items"] else 9)
    fig, ax = plt.subplots(figsize=(8.5, 0.75 * len(rows) + 1.2))
    bars = [("mediated", "heads alone get the “by” patch (mediated)", B.TEAL),
            ("blocked", "“by” patched, heads held (share lost)", B.INK),
            ("mediated_random", "20 random heads, same layers", B.LIGHT)]
    labels = []
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        weak = r["n_in_shares"] < 0.5 * r["n_items"]
        for k, (key, lab, col) in enumerate(bars):
            v = r.get(key)
            if v is None:
                continue
            yy = y + 0.25 - 0.25 * k
            ax.barh(yy, v, height=0.22, color=col, alpha=0.35 if weak else 1, label=lab if i == 0 else None)
            ax.plot([r[f"{key}_lo"], r[f"{key}_hi"]], [yy, yy], color=B.MUTED, lw=1.2)
        labels.append((y, f"{short.get(r['model'], r['model'])}\n“by” L{r['by_layer']}, {r['n_in_shares']}/{r['n_items']} items",
                       weak))
    ax.set_yticks([y for y, _, _ in labels], [t for _, t, _ in labels], fontsize=9.5)
    for tick, (_, _, weak) in zip(ax.get_yticklabels(), labels):
        tick.set_color(B.MUTED if weak else B.INK)
    ax.tick_params(length=0)
    ax.set_xlim(-0.1, 1.0)
    ax.axvline(0, color="#C9C4BA", lw=1)
    ax.grid(axis="x", color=B.GRID)
    ax.set_axisbelow(True)
    ax.set_xlabel("Share of the “by” repair (per item, 95% family-bootstrap interval)\n"
                  "Faded: the “by” patch moves fewer than half of the items, so the shares rest on a selected subset")
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=9)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="papers/order-to-role/results/tables")
    ap.add_argument("--figures", default="papers/order-to-role/results/figures")
    a = ap.parse_args()
    o16 = otr16(a.results)
    fig_otr16(o16, os.path.join(a.figures, "fig6_otr16_mediation.svg"))
    for name, rows in (("dev_behaviour_ci.csv", behaviour(a.results)), ("dev_role_code_ci.csv", role_code(a.results)),
                       ("dev_otr16_ci.csv", o16)):
        rows = [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()} for r in rows]
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(a.out, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print("wrote", name, len(rows), "rows")


if __name__ == "__main__":
    main()
