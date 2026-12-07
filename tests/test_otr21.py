"""OTR-21 head faithfulness: tiny-model smoke run and summary identities."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_smoke(monkeypatch, tmp_path):
    pytest.importorskip("transformers")
    from test_logit_lens import _tiny
    _tiny(monkeypatch)
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps({"head_scan": {"top20": ["1.0", "1.2", "2.1"]}}))
    _load("o21", "otr21_faithfulness.py").main([
        "--model", "tiny", "--dtype", "float32", "--n-per", "5", "--instruction", "", "--rank-from", str(prior),
        "--k", "3", "--n-random", "2", "--n-boot", "50", "--out-dir", str(tmp_path)])
    r = json.loads(next(tmp_path.glob("otr21_*.json")).read_text())
    assert r["status"] == "EXPLORATORY" and r["n_eval"] > 0 and r["n_ref"] > 0
    assert r["scopes"]["head_layers"] == [1, 2] and r["scopes"]["from_first"][0] == 1
    rec = r["records"][0]
    assert set(rec) >= {"working", "normal", "patient", "failing"}
    assert len(rec["working"]["head_layers"]["keep_random"]) == 2
    for scope, sets in r["random_keep_sets"].items():
        for ks in sets:
            assert len(ks) == 3 and not set(ks) & set(r["frozen_heads"])
            assert {int(k.split(".")[0]) for k in ks} <= set(r["scopes"][scope])
    assert set(r["summary"]["head_layers"]) == {"working", "normal", "patient", "gap"}


def test_summary_identities():
    m = _load("o21", "otr21_faithfulness.py")
    recs = []
    for f in range(8):
        for _ in range(2):
            rec = {"family_id": f"f{f}"}
            for q in ("working", "normal", "patient", "failing"):
                base = 4.0 if q != "failing" else 1.0
                s = {"none": 0.0, "keep_top": 3.0 if q != "failing" else 0.5, "keep_random": [0.0, 1.0]}
                rec[q] = {"baseline": base, "head_layers": dict(s), "from_first": dict(s)}
            recs.append(rec)
    out = m.summarise(recs, n_boot=20)
    w = out["head_layers"]["working"]
    assert w["top"]["faithfulness"] == pytest.approx(0.75)
    assert w["random"]["faithfulness"] == pytest.approx(0.125)
    # gap: base 4-1=3, none 0, keep_top 3-0.5=2.5
    assert out["from_first"]["gap"]["top"]["faithfulness"] == pytest.approx(2.5 / 3)
    assert m.faith(1.0, 1.0, 0.5) != m.faith(1.0, 1.0, 0.5)  # nan when the full model equals "none"
