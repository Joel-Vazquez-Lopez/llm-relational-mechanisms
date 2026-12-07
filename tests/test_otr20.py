"""OTR-20 head attention: tiny-model smoke run."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_smoke(monkeypatch, tmp_path):
    pytest.importorskip("transformers")
    from test_logit_lens import _tiny
    _tiny(monkeypatch)
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps({"head_scan": {"top20": ["1.0", "2.3"]}}))
    spec = importlib.util.spec_from_file_location("o20", ROOT / "scripts" / "otr20_head_attention.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.main(["--model", "tiny", "--dtype", "float32", "--n-per", "3", "--instruction", "", "--rank-from", str(prior),
            "--k", "2", "--n-random", "2", "--out-dir", str(tmp_path)])
    r = json.loads(next(tmp_path.glob("otr20_*.json")).read_text())
    s = r["summary"]["working"]
    assert r["n_items"] > 0 and 0 <= s["top_attn_agent"] <= 1 and 0 <= s["top_attn_patient"] <= 1
    rec = r["records"][0]["patient"]
    assert rec["agent_margin"] == pytest.approx(-rec["margin"])
    assert len(rec["top"]) == 2 and len(rec["random"]) == 2
