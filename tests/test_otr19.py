"""OTR-19 head knockout: tiny-model smoke run and scorer identities."""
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


def test_smoke_and_score(monkeypatch, tmp_path):
    pytest.importorskip("transformers")
    from test_logit_lens import _tiny
    _tiny(monkeypatch)
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps({"head_scan": {"top20": ["1.0", "1.2", "2.1"]}}))
    _load("o19", "otr19_head_knockout.py").main([
        "--model", "tiny", "--dtype", "float32", "--n-per", "5", "--instruction", "", "--rank-from", str(prior),
        "--k", "3", "--n-random", "2", "--out-dir", str(tmp_path)])
    r = json.loads(next(tmp_path.glob("otr19_*.json")).read_text())
    assert r["status"] == "EXPLORATORY" and r["n_eval"] > 0 and r["n_ref"] > 0
    assert set(r["records"][0]) >= {"working", "normal", "patient"}
    assert len(r["records"][0]["working"]["random"]) == 2
    # random sets never contain a frozen head and stay in the frozen heads' layers
    for rs in r["random_head_sets"]:
        assert not set(rs) & set(r["frozen_heads"])
        assert {k.split(".")[0] for k in rs} <= {"1", "2"}
    out = _load("o19s", "otr19_score.py").score_run(r)
    assert out["K3"] == "not claimed" and out["K1"] in ("PASS", "FAIL")


def test_score_identities():
    s = _load("o19s", "otr19_score.py")
    recs = []
    for f in range(10):
        for i in range(3):
            rec = {"family_id": f"f{f}"}
            for q in ("working", "normal", "patient"):
                # top ablation removes the margin, random ablation keeps it
                rec[q] = {"baseline": 2.0, "top": -1.0, "random": [2.0, 2.0]}
            recs.append(rec)
    out = s.score_run({"model": "x/phi-4", "split": "test1", "records": recs})
    w = out["working"]
    assert w["acc_base"] == 1.0 and w["acc_top"] == 0.0 and w["acc_random"] == 1.0
    assert w["margin_effect"] == pytest.approx(3.0) and w["acc_effect"] == pytest.approx(1.0)
    assert out["K1"] == "PASS" and out["K3"] == "PASS" and out["K4"] == "FAIL" and out["K5"] == "PASS" and out["K0_check"] == "ok"
    assert s.score_run({"model": "x/gemma-4-31B-it", "split": "test1", "records": recs})["K3"] == "not claimed"
