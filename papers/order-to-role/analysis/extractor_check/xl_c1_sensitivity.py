"""Worst-case sensitivity of XL-C1 to the answer extractor: every non-'direct' reply is set to
the value that most hurts the claim (correct when the question is the failing passive one, wrong
when it is the working active one), then XL-C1 is rescored with the frozen scorer's own function."""
import copy, sys, json, numpy as np
sys.path.insert(0, sys.argv[1] + "/scripts")
import otr_freeze_score as S
orig = S.load
def worst(p):
    d = copy.deepcopy(orig(p))
    if "rows" in d and "otrgen_" in p:
        for r in d["rows"]:
            if r.get("kind") != "direct":
                r["correct"] = (r["voice"] != "active")
    return d
res = sys.argv[1] + "/results"
out = {}
for mode in ("frozen", "worst"):
    S.load = orig if mode == "frozen" else worst
    for lang in ("es", "gl"):
        for m, fz in S.FROZEN.items():
            r, _ = S.c1_xl(res, m, fz, "test0", np.random.default_rng(S.SEED), lang)
            out.setdefault((lang, m.split("/")[1]), {})[mode] = r
for (lang, m), v in out.items():
    f, w = v["frozen"], v["worst"]
    print(f"{lang} {m:28s} frozen {f['estimate']:.3f} [{f['ci'][0]:.3f}, {f['ci'][1]:.3f}] {f['verdict']:5s} | worst case {w['estimate']:.3f} [{w['ci'][0]:.3f}, {w['ci'][1]:.3f}] {w['verdict']}")
