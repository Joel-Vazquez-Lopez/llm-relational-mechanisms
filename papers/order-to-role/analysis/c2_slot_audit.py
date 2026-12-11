"""Where does the C2 role effect come from? (development audit or a requested held-out OTR-03 split)

The transplanted state is the hidden state at the LAST sub-token of a source name, so it can only
reflect the text up to and including that name. This script breaks the pooled C2 role coefficient
down by the eight source conditions (4 constructions x 2 name slots) at each model's frozen role layer.

  1. Condition effects: for every base sentence and recipient slot, the change in the recipient's margin
     is centred on its group mean (as in the C2 fit), signed toward the canonical answer (+ for agent
     questions, - for patient questions), and averaged per source condition. Pairs of conditions that share
     mention position and subjecthood but differ in role give four role contrasts.
  2. Slot-specific role coefficients: within first-mentioned and within second-mentioned donors, order
     is constant and subjecthood and role are still fully crossed, so the within-group regression on
     [function, role] estimates role with subjecthood held fixed.
  3. Same-prefix contrast: active vs passive first-name donors share every token up to the patched one,
     so their difference must be zero.

Uncertainty: 2,000 bootstrap resamples over name-pair families, seed 2026 (as in the freeze).
Defaults to development data. --split test2 reads only the requested OTR-03 split, as frozen in
FREEZE_TEST2.md, and writes separate tables and figures without replacing development outputs.

  python papers/order-to-role/analysis/c2_slot_audit.py --results results --out papers/order-to-role/results
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

N_BOOT, SEED = 2000, 2026
CONSTR = ["active", "passive", "object_cleft", "by_cleft"]
# What precedes the patched (last) sub-token of the donor name, with Leon as agent and Mira as patient.
PREFIX = {
    ("active", "first_name"): ("Leon", "nothing: verb not yet read"),
    ("passive", "first_name"): ("Mira", "nothing: verb not yet read"),
    ("object_cleft", "first_name"): ("It was Mira", "focus only, no verb"),
    ("by_cleft", "first_name"): ("It was by Leon", "'by' before the name"),
    ("active", "second_name"): ("Leon praised Mira", "active verb read"),
    ("passive", "second_name"): ("Mira was praised by Leon", "passive verb and 'by' read"),
    ("object_cleft", "second_name"): ("It was Mira that Leon", "cleft frame, verb not yet read"),
    ("by_cleft", "second_name"): ("It was by Leon that Mira", "'by'-phrase read, verb not yet read"),
}


PAIRS = [  # (label, agent donor, patient donor): same mention position and subjecthood, opposite role
    ("first name, subject (same prefix)", ("active", "first_name"), ("passive", "first_name")),
    ("first name, non-subject", ("by_cleft", "first_name"), ("object_cleft", "first_name")),
    ("second name, non-subject", ("passive", "second_name"), ("active", "second_name")),
    ("second name, subject", ("object_cleft", "second_name"), ("by_cleft", "second_name")),
]


def labels(c, j):
    """(subject, agent) of the donor in construction c, slot j, with Leon = agent named first in active."""
    tab = {("active", "first_name"): (1, 1), ("active", "second_name"): (0, 0),
           ("passive", "first_name"): (1, 0), ("passive", "second_name"): (0, 1),
           ("object_cleft", "first_name"): (0, 0), ("object_cleft", "second_name"): (1, 1),
           ("by_cleft", "first_name"): (0, 1), ("by_cleft", "second_name"): (1, 0)}
    return tab[(c, j)]


def analyse(d, layer, paired=False):
    L = d["layers"]
    li = int(np.argmin([abs(x - layer) for x in L]))
    recs = [r for r in d["records"] if r.get("base_correct") is not False]
    groups = {}
    for r in recs:
        groups.setdefault((r["base_id"], r["k"]), []).append(r)
    fams = sorted({r["family_id"] for r in recs})
    fi = {f: i for i, f in enumerate(fams)}
    conds = [(c, j) for j in ("first_name", "second_name") for c in CONSTR]
    ci = {c: i for i, c in enumerate(conds)}
    # per-family sums of centred y per condition
    S = np.zeros((len(fams), len(conds)))
    N = np.zeros((len(fams), len(conds)))
    # per-family regression moments within each slot: X = [function, role] centred within group
    mom = {j: (np.zeros((len(fams), 2, 2)), np.zeros((len(fams), 2))) for j in ("first_name", "second_name")}
    for g in groups.values():
        y = np.array([r["y"][li] for r in g], float)
        yc = y - y.mean()
        f = fi[g[0]["family_id"]]
        sign = 1.0 if g[0]["role_asked"] == "agent" else -1.0  # toward the canonical answer (agent)
        for r, v in zip(g, yc):
            c = ci[(r["source_construction"], r["j"])]
            S[f, c] += sign * v
            N[f, c] += 1
        for j in ("first_name", "second_name"):
            sub = [(r, v) for r, v in zip(g, y) if r["j"] == j]
            if len(sub) < 2:
                continue
            X = np.array([[r["x"]["function"], r["x"]["role"]] for r, _ in sub], float)
            yy = np.array([v for _, v in sub])
            X = X - X.mean(0)
            yy = yy - yy.mean()
            mom[j][0][f] += X.T @ X
            mom[j][1][f] += X.T @ yy
    rng = np.random.default_rng(SEED)
    W = rng.multinomial(len(fams), np.full(len(fams), 1 / len(fams)), size=N_BOOT).astype(float)
    out = {"layer": L[li], "families": len(fams)}
    cond_rows = []
    for c in conds:
        k = ci[c]
        est = S[:, k].sum() / N[:, k].sum()
        bs = (W @ S[:, k]) / (W @ N[:, k])
        cond_rows.append((c, est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
    out["conditions"] = cond_rows
    role_boots = {}
    for j in ("first_name", "second_name"):
        XtX, Xty = mom[j]
        est = np.linalg.solve(XtX.sum(0), Xty.sum(0))
        bs = np.array([np.linalg.solve(np.tensordot(w, XtX, 1), np.tensordot(w, Xty, 1)) for w in W])
        role_boots[j] = bs[:, 1]
        out[j] = dict(function=est[0], role=est[1], role_lo=np.percentile(bs[:, 1], 2.5),
                      role_hi=np.percentile(bs[:, 1], 97.5), function_lo=np.percentile(bs[:, 0], 2.5),
                      function_hi=np.percentile(bs[:, 0], 97.5))
    if paired:
        diff = role_boots["second_name"] - role_boots["first_name"]
        out["second_minus_first"] = dict(
            role=out["second_name"]["role"] - out["first_name"]["role"],
            role_lo=np.percentile(diff, 2.5), role_hi=np.percentile(diff, 97.5))
    # four role contrasts with mention position and subjecthood held fixed (agent donor minus patient donor)
    def mean(k, w=None):
        return (S[:, k].sum() / N[:, k].sum()) if w is None else (w @ S[:, k]) / (w @ N[:, k])
    out["contrasts"] = []
    for name, ag, pa in PAIRS:
        a, p = ci[ag], ci[pa]
        est = mean(a) - mean(p)
        bs = np.array([mean(a, w) - mean(p, w) for w in W])
        out["contrasts"].append((name, est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
    out["same_prefix_diff"] = out["contrasts"][0][1]
    return out


def fig(results, path):
    import build_results as B
    plt = B.plt
    fig, ax = plt.subplots(figsize=(9, 3.8))
    names = [p[0] for p in PAIRS]
    cols = [B.LIGHT, B.MUTED, B.TEAL, B.INK]
    n = len(results)
    width = 0.8 / len(names)
    for m, (label, res) in enumerate(results):
        for i, (name, e, lo, hi) in enumerate(res["contrasts"]):
            x = m + (i - 1.5) * width
            ax.bar(x, e, width * 0.92, color=cols[i], label=name if m == 0 else None)
            ax.plot([x, x], [lo, hi], color=B.INK, lw=0.9)
    ax.axhline(0, color="#C9C4BA", lw=0.8)
    ax.set_xticks(range(n), [f"{l.rsplit(' ', 1)[0]}\nL{r['layer']}" for l, r in results])
    ax.set_ylabel("Agent donor minus patient donor (logits)")
    ax.tick_params(length=0)
    ax.grid(axis="y", color=B.GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    import build_results as B
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="papers/order-to-role/results")
    ap.add_argument("--split", choices=("dev", "test0", "test1", "test2", "test3"), default="dev")
    a = ap.parse_args()
    rows, figdata = [], []
    for stim in ("core", "bx-transitive"):
        for label, slug, nL, role, by, ho in B.MODELS:
            if stim == "core":
                f = (B.FREEZE_FILES[slug]["otr03"] if a.split == "dev" else
                     B.pick(a.results, f"otr03_{slug}_{a.split}_2*.json"))
            else:
                f = B.pick(a.results, f"otr03_{slug}_{a.split}_bx-transitive_2*", keep=lambda x: "_aq_" not in x)
            if not f:
                continue
            data = B.load(a.results, f)
            # Frozen OTR-03 files identify the split in the filename, not in a JSON field.
            if a.split != "dev" and (data.get("split", a.split) != a.split or role not in data["layers"]):
                raise ValueError(f"{f}: expected {a.split} at frozen layer {role}")
            res = analyse(data, role, paired=a.split != "dev")
            if stim == "core":
                figdata.append((label, res))
            base = dict(stimuli=stim, model=B.SHORT[slug], layer=res["layer"], families=res["families"],
                        same_prefix_active_minus_passive=round(res["same_prefix_diff"], 4))
            for j in ("first_name", "second_name"):
                for k in ("role", "role_lo", "role_hi", "function", "function_lo", "function_hi"):
                    base[f"{j.split('_')[0]}_{k}"] = round(float(res[j][k]), 4)
            if a.split != "dev":
                for k, v in res["second_minus_first"].items():
                    base[f"second_minus_first_{k}"] = float(v)
            for (c, j), e, lo, hi in res["conditions"]:
                base[f"cond_{c}_{j.split('_')[0]}"] = round(float(e), 4)
            for (name, e, lo, hi), tag in zip(res["contrasts"], ("first_subj", "first_nonsubj", "second_nonsubj", "second_subj")):
                base[f"contrast_{tag}"] = round(float(e), 4)
                base[f"contrast_{tag}_lo"] = round(float(lo), 4)
                base[f"contrast_{tag}_hi"] = round(float(hi), 4)
            rows.append(base)
    if not rows:
        raise SystemExit(f"no OTR-03 {a.split} files found")
    for subdir in ("tables", "figures"):
        Path(a.out, subdir).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(a.out, "tables", f"c2_slot_audit_{a.split}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    suffix = "" if a.split == "dev" else f"_{a.split}"
    fig(figdata, os.path.join(a.out, "figures", f"fig9_c2_slot_audit{suffix}.svg"))
    for r in rows:
        print(f"{r['stimuli']:13s} {r['model']:12s} L{r['layer']:<3} first role {r['first_role']:+.2f} "
              f"[{r['first_role_lo']:+.2f},{r['first_role_hi']:+.2f}]  second role {r['second_role']:+.2f} "
              f"[{r['second_role_lo']:+.2f},{r['second_role_hi']:+.2f}]  same-prefix {r['same_prefix_active_minus_passive']:+.4f}")


if __name__ == "__main__":
    main()
