"""Frozen test2 rules on synthetic records only: no sealed inputs or model runs."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("otr_t2_score", ROOT / "scripts/otr_t2_score.py")
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)
GEMMA = next(iter(sc.FROZEN))


def directions(marked=.75, active=0., order=1., random=(.01, -.01)):
    items = []
    for f in range(10):
        for c in sc.CONSTRUCTIONS:
            role = active if c == "active" else marked
            r = dict(item_id=f"{f}:{c}", family_id=f"f{f}", construction=c, ld=2., reference=-2.,
                     swap_role_k1=2 - 4 * role, swap_order=2 - 4 * order)
            r.update({f"swap_random_k1_{i}": 2 - 4 * x for i, x in enumerate(random)})
            # A large rank-eight control is irrelevant to D4.
            r["swap_random_k8"] = -100.
            items.append(r)
    return dict(model=GEMMA, split="test2", role_layer=28, n_random=len(random), results={"28": dict(items=items)})


def retention(top=8., random=1., none=0., base=10., head_top=None):
    records = []
    for f in range(10):
        r = dict(item_id=f"f{f}", family_id=f"f{f}")
        for q in ("working", "failing", "normal", "patient"):
            scale = .2 if q == "failing" else 1.
            r[q] = dict(baseline=base * scale)
            for scope in ("head_layers", "from_first"):
                t = head_top if scope == "head_layers" and head_top is not None else top
                r[q][scope] = dict(none=none * scale, keep_top=t * scale, keep_random=[random * scale] * 5)
        records.append(r)
    return dict(model=GEMMA, split="test2", records=records)


def slot_data(first=.1, second=1.2):
    # Full 2x2 function/role crossing within each slot, repeated in independent families.
    import sys
    sys.path.insert(0, str(ROOT / "papers/order-to-role/analysis"))
    from c2_slot_audit import labels
    records = []
    for f in range(10):
        for j, coef in (("first_name", first), ("second_name", second)):
            for c in sc.CONSTRUCTIONS:
                function, role = labels(c, j)
                records.append(dict(base_id=f"b{f}", k="first_name", family_id=f"f{f}",
                                    source_construction=c, j=j, role_asked="agent", base_correct=True,
                                    x=dict(function=function, role=role), y=[f + coef * role + .25 * function]))
    # Real frozen OTR-03 has no split metadata; its filename identifies the split.
    return dict(model=GEMMA, stimuli="otr", agent_question=None, layers=[28], records=records)


def test_d_rules_and_reference_ratio():
    d = directions(marked=.50)
    # Baseline-incorrect prompts must not enter the development-style direction analysis.
    bad = dict(d["results"]["28"]["items"][0], ld=-1, swap_role_k1=-1000)
    d["results"]["28"]["items"].append(bad)
    out = sc.score_d(d)
    assert all(v["status"] == "PASS" for v in out.values())
    assert out["D1"]["share"]["estimate"] == pytest.approx(.5)
    assert out["D2"]["difference"]["ci95"] == pytest.approx([.5, .5])
    assert out["D4"]["mean_absolute_random_share"] == pytest.approx(.01)
    assert sc.score_d(directions(marked=.49))["D1"]["status"] == "FAIL"
    assert sc.score_d(directions(marked=0))["D2"]["status"] == "FAIL"
    assert sc.score_d(directions(order=0))["D3"]["status"] == "FAIL"
    # abs(mean) would wrongly pass; mean(abs) must fail, including equality at .05.
    assert sc.score_d(directions(random=(.10, -.10)))["D4"]["status"] == "FAIL"
    assert sc.score_d(directions(random=(.05, -.05)))["D4"]["status"] == "FAIL"


def test_direction_ratio_is_ratio_of_means_not_mean_of_ratios():
    r = [dict(family_id="a", ld=2, reference=0, edit=0),
         dict(family_id="b", ld=2, reference=-4, edit=2)]
    result, _ = sc.direction_share(r, "edit")
    assert result["estimate"] == pytest.approx(.25)  # mean of the two ratios would be .50


def test_d2_uses_paired_family_draws():
    d = directions()
    # Shared family variation cancels exactly in the paired construction contrast.
    for r in d["results"]["28"]["items"]:
        f = int(r["family_id"][1:])
        nuisance = (-.8 if f < 5 else .8)
        role = nuisance + (.05 if r["construction"] != "active" else 0.)
        r["swap_role_k1"] = 2 - 4 * role
    out = sc.score_d(d)
    assert out["D2"]["status"] == "PASS"
    assert out["D2"]["difference"]["ci95"] == pytest.approx([.05, .05])


def test_r_thresholds_gates_and_scope_rule():
    out = sc.score_r(retention(top=7.))
    assert out["R1"]["status"] == "PASS"  # inclusive .70 boundary
    assert out["R2"]["status"] == "PASS"
    assert sc.score_r(retention(top=6.9))["R1"]["status"] == "FAIL"
    assert sc.score_r(retention(top=5.))["R2"]["status"] == "PASS"  # inclusive .50
    assert sc.score_r(retention(top=4.9))["R2"]["status"] == "FAIL"
    assert sc.score_r(retention(top=8., random=8.))["R1"]["status"] == "FAIL"
    gated = sc.score_r(retention(none=6., top=10.))
    assert gated["R1"]["status"] == gated["R2"]["status"] == "FAIL"
    assert gated["R4"]["status"] == "PASS"
    assert sc.score_r(retention(none=5.))["R4"]["status"] == "FAIL"  # strict .50
    scope = sc.score_r(retention(top=4., head_top=7.))["R3"]
    assert scope["status"] == "PASS"  # inclusive .40 and .70
    assert sc.score_r(retention(top=4.1, head_top=7.))["R3"]["status"] == "FAIL"
    assert sc.score_r(retention(top=4., head_top=6.9))["R3"]["status"] == "FAIL"


def test_r3_obeys_global_interpretability_gate():
    d = retention(top=4., head_top=7.)
    for r in d["records"]:
        for q in ("working", "failing"):
            b = r[q]["baseline"]
            r[q]["head_layers"] = dict(none=.6 * b, keep_top=.9 * b, keep_random=[.6 * b])
    result = sc.score_r(d)["R3"]
    assert result["head_layers"]["top"]["estimate"] == pytest.approx(.75)
    assert not result["head_layers"]["gate"] and result["status"] == "FAIL"


def test_r_paired_contrast_and_per_item_gap():
    d = retention()
    for i, r in enumerate(d["records"]):
        nuisance = -3 if i < 5 else 3
        for q in ("working", "failing"):
            scale = .2 if q == "failing" else 1.
            for scope in ("from_first", "head_layers"):
                r[q][scope]["keep_top"] = (7 + nuisance) * scale
                r[q][scope]["keep_random"] = [(6 + nuisance) * scale]
    for q in ("working", "gap"):
        out = sc.retention_stats(d["records"], "from_first", q)
        assert out["top_minus_random"]["ci95"] == pytest.approx([.1, .1])
        assert out["top"]["ci95"][0] < out["random"]["ci95"][1]


def test_s_rules_and_paired_regression():
    result = sc.score_s(slot_data(first=0., second=.5))
    assert all(x["status"] == "PASS" for x in result.values())
    assert result["S2"]["second_minus_first"]["ci95"] == pytest.approx([.5, .5])
    equal = sc.score_s(slot_data(first=.5, second=.5))
    assert equal["S3"]["status"] == "PASS"  # inclusive upper bound
    assert equal["S2"]["status"] == "FAIL"  # strictly above zero
    assert sc.score_s(slot_data(second=.4))["S1"]["status"] == "FAIL"
    assert sc.score_s(slot_data(first=.6))["S3"]["status"] == "FAIL"


def test_exact_layers_and_no_finite_interval():
    d = directions()
    d["role_layer"] = 27
    with pytest.raises(ValueError, match="frozen role layer"):
        sc.score_d(d)
    d = slot_data()
    d["layers"] = [27]
    with pytest.raises(ValueError, match="exact frozen"):
        sc.score_s(d)
    assert not sc.interval_rule(sc.statistic(np.nan, [np.nan] * sc.N_BOOT), 0)
    result = sc.score_r(retention(none=10.))
    assert result["R1"]["status"] == "FAIL"


def test_frozen_claim_sets():
    assert sum(map(len, sc.CLAIMS.values())) == 53
    assert sc.Q38 not in sc.CLAIMS["D3"]
    assert sc.CLAIMS["R1"] == sc.CLAIMS["R2"] == sc.RETAIN
    assert sc.CLAIMS["R3"] == (sc.Q72,)
    assert sc.CLAIMS["R4"] == (sc.Q38, sc.OLMO)
    assert sc.CLAIMS["S1"] == sc.CLAIMS["S2"] == sc.CLAIMS["S3"] == sc.CORE


def test_input_validation_and_original_otr03_metadata(tmp_path):
    p = tmp_path / f"otr03_{GEMMA.replace('/', '__')}_test2_20260101.json"
    p.write_text(json.dumps(slot_data()))
    assert GEMMA in sc.read_inputs([p], "S")
    with pytest.raises(ValueError, match="duplicate"):
        sc.read_inputs([p, p], "S")
    d = slot_data()
    d["split"] = "dev"
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="expected split test2"):
        sc.read_inputs([p], "S")
    d["split"] = "test2"
    d["stimuli"] = "bx-transitive"
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="core working-question"):
        sc.read_inputs([p], "S")


def test_cli_reports_all_missing_and_unclaimed_cells_without_data(tmp_path):
    # An empty synthetic directory, never the repository's real results/.
    out = tmp_path / "score.json"
    assert sc.main(["--results", str(tmp_path), "--out", str(out)]) == 2
    report = json.loads(out.read_text())
    assert report["counts"] == {"MISSING": 53, "not claimed": 24}
    assert report["models"][sc.Q38]["D3"]["status"] == "not claimed"


def test_full_report_on_synthetic_files_only(tmp_path):
    paths = {"D": [], "R": [], "S": []}
    for model, layer in sc.FROZEN.items():
        slug = model.replace("/", "__")
        d = directions()
        d.update(model=model, role_layer=layer)
        d["results"] = {str(layer): d["results"]["28"]}
        r = (retention(none=6., top=9.) if model in (sc.Q38, sc.OLMO) else
             retention(top=3.5, head_top=8.) if model == sc.Q72 else retention())
        r["model"] = model
        data = {"D": d, "R": r}
        if model in sc.CORE:
            s = slot_data()
            s.update(model=model, layers=[layer])
            data["S"] = s
        for block, contents in data.items():
            experiment = {"D": "otr17", "R": "otr21", "S": "otr03"}[block]
            p = tmp_path / f"{experiment}_{slug}_test2_20260101.json"
            p.write_text(json.dumps(contents))
            paths[block].append(str(p))
    out = tmp_path / "verdicts.json"
    assert sc.main(["--otr17", *paths["D"], "--otr21", *paths["R"],
                    "--otr03", *paths["S"], "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["counts"] == {"PASS": 53, "not claimed": 24}
    assert not report["errors"]
    assert report["models"][GEMMA]["D1"]["source"]["sha256"]


def test_bootstraps_match_original_procedures():
    spec17 = importlib.util.spec_from_file_location("otr17_original", ROOT / "scripts/otr17_role_direction.py")
    m17 = importlib.util.module_from_spec(spec17)
    spec17.loader.exec_module(m17)
    spec21 = importlib.util.spec_from_file_location("otr21_original", ROOT / "scripts/otr21_faithfulness.py")
    m21 = importlib.util.module_from_spec(spec21)
    spec21.loader.exec_module(m21)
    d = directions()["results"]["28"]["items"]
    delta, reference, flips = {}, {}, {}
    for i, r in enumerate(d):
        r["swap_role_k1"] -= (i % 7) / 10
        r["reference"] -= (i % 3) / 10
        f = r["family_id"]
        delta.setdefault(f, []).append(r["swap_role_k1"] - r["ld"])
        reference.setdefault(f, []).append(r["reference"] - r["ld"])
        flips.setdefault(f, []).append(float(r["swap_role_k1"] < 0))
    old = m17.boot_summary(delta, reference, flips)
    new, _ = sc.direction_share(d, "swap_role_k1")
    assert new["estimate"] == pytest.approx(old["share_of_reference"])
    assert new["ci95"] == pytest.approx(old["share_ci95"])
    r = retention()["records"]
    for i, item in enumerate(r):
        item["working"]["from_first"]["keep_top"] += i / 10
    old = m21.summarise(r)
    for question in ("working", "gap"):
        new = sc.retention_stats(r, "from_first", question)
        for condition in ("top", "random"):
            assert new[condition]["estimate"] == pytest.approx(old["from_first"][question][condition]["faithfulness"])
            assert new[condition]["ci95"] == pytest.approx(old["from_first"][question][condition]["ci"])


def test_slot_cli_with_synthetic_otr03_file(monkeypatch, tmp_path):
    import csv
    import sys
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    sys.path.insert(0, str(ROOT / "papers/order-to-role/analysis"))
    import c2_slot_audit
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    # Exercise the held-out CLI on a synthetic test1 label, without importing a stimulus generator.
    filename = inputs / f"otr03_{GEMMA.replace('/', '__')}_test1_20260101.json"
    filename.write_text(json.dumps(slot_data()))
    output = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", ["c2_slot_audit.py", "--split", "test1", "--results", str(inputs), "--out", str(output)])
    c2_slot_audit.main()
    with (output / "tables/c2_slot_audit_test1.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1
    assert float(rows[0]["second_minus_first_role"]) == pytest.approx(1.1)
    assert (output / "figures/fig9_c2_slot_audit_test1.svg").is_file()
    assert not (output / "tables/c2_slot_audit_dev.csv").exists()
