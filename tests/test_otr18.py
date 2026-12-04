"""OTR-18 role geometry: coordinates and edit records on synthetic states, tiny-model smoke run."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("o18", ROOT / "scripts" / "otr18_role_geometry.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _planted(seed=1, D=40):
    rng = np.random.default_rng(seed)
    names = [f"N{i}" for i in range(6)]
    ident = {n: rng.standard_normal(D) for n in names}
    v_role, v_order, v_func = (rng.standard_normal(D) for _ in range(3))
    X, rows, lem = [], [], []
    for rep in range(30):
        for role in (0, 1):
            for order in (0, 1):
                for func in (0, 1):
                    n = names[rng.integers(len(names))]
                    X.append(ident[n] + 2 * role * v_role + 3 * order * v_order + func * v_func
                             + 0.3 * rng.standard_normal(D))
                    rows.append((role, order, func, n))
                    lem.append(f"v{rep % 4}")
    return np.array(X), rows, lem, names


def test_coordinates_separate_role_and_are_centred():
    m = _mod()
    X, rows, lem, names = _planted()
    g = m.geometry(X, rows, lem, names)
    assert np.isclose(np.linalg.norm(g["r"]), 1) and abs(g["o_perp"] @ g["r"]) < 1e-9
    pr = np.array([m.coords(h, g)["p_role"] for h in X])
    role = np.array([r[0] for r in rows])
    assert (pr[role == 1] > 0).mean() > 0.95 and (pr[role == 0] < 0).mean() > 0.95
    assert abs(0.5 * (pr[role == 1].mean() + pr[role == 0].mean())) < 1e-6  # midpoint at zero on fit states


def test_edit_record_matches_otr17_swap():
    m = _mod()
    X, rows, lem, names = _planted()
    g = m.geometry(X, rows, lem, names)
    h1, h2, p1, p2 = X[0], X[1], X[2], X[3]
    rec = m.edit_record(h1, h2, p1, p2, g)
    P = g["r"][None, :]
    a, b = m.O17.swap_in_subspace(h1, h2, P)
    assert np.isclose(np.linalg.norm(a - h1), rec["first_name"]["swap_role_k1_norm"])
    assert np.isclose(np.linalg.norm(b - h2), rec["second_name"]["swap_role_k1_norm"])
    assert np.isclose(rec["first_name"]["swap_role_k1_dcoord"], -rec["second_name"]["swap_role_k1_dcoord"])
    assert np.isclose(rec["first_name"]["reference_norm"], np.linalg.norm(p1 - h1))


def test_smoke(monkeypatch, tmp_path):
    pytest.importorskip("transformers")
    from test_logit_lens import _tiny
    _tiny(monkeypatch)
    _mod().main(["--model", "tiny", "--dtype", "float32", "--layer", "1", "--max-sentences", "48",
                 "--batch-size", "8", "--out-dir", str(tmp_path)])
    r = json.loads(next(tmp_path.glob("otr18_*.json")).read_text())
    assert r["layer"] == 1 and r["points"] and r["edits"]
    assert {p["set"] for p in r["points"]} == {"fit", "eval"}
    assert all(np.isfinite(p[k]) for p in r["points"] for k in ("p_role", "p_order", "p_func", "p_order_perp"))
    e = r["edits"][0]
    assert set(e) >= {"first_name", "second_name", "construction"}
    assert e["first_name"]["reference_norm"] >= 0


def test_same_fitting_families_as_otr17(monkeypatch, tmp_path):
    """OTR-18 must fit on the same families as OTR-17 for the same seed and materials."""
    pytest.importorskip("transformers")
    from test_logit_lens import _tiny
    _tiny(monkeypatch)
    o17 = _mod().O17
    o17.main(["--model", "tiny", "--dtype", "float32", "--layers", "1", "--max-sentences", "48", "--k", "1",
              "--n-random", "1", "--batch-size", "8", "--out-dir", str(tmp_path / "a")])
    _mod().main(["--model", "tiny", "--dtype", "float32", "--layer", "1", "--max-sentences", "48",
                 "--batch-size", "8", "--out-dir", str(tmp_path / "b")])
    a = json.loads(next((tmp_path / "a").glob("otr17_*.json")).read_text())
    b = json.loads(next((tmp_path / "b").glob("otr18_*.json")).read_text())
    assert sorted(a["fit_families"]) == b["fit_families"]
    assert np.isclose(a["results"]["1"]["readout_role_direction"]["accuracy_role_ne_order"],
                      b["readout_check"]["accuracy_role_ne_order"])


def test_submit_script_uses_frozen_role_layers():
    import re
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import otr_freeze_score as S
    rows = re.findall(r'^\s*"([^|"]+)\|[^|]*\|([0-9]+)\|', (ROOT / "scripts/slurm/otr18_dev_submit.sh").read_text(), re.M)
    assert len(rows) == 7
    for model, layer in rows:
        assert int(layer) == S.ALL_FROZEN[model]["role"], model



def test_state_buffer_not_sized_from_config():
    """Gemma 4 nests hidden_size in a text config; the buffer must be sized from the captured states."""
    src = (ROOT / "scripts" / "otr18_role_geometry.py").read_text()
    assert "config.hidden_size" not in src and "grab[li].shape[-1]" in src


def test_multilayer_matches_single_layer(monkeypatch, tmp_path):
    """--layers writes one block per layer; each block equals the single-layer run at that layer."""
    pytest.importorskip("transformers")
    from test_logit_lens import _tiny
    _tiny(monkeypatch)
    common = ["--model", "tiny", "--dtype", "float32", "--max-sentences", "48", "--batch-size", "8"]
    _mod().main(common + ["--layers", "0,1,2", "--out-dir", str(tmp_path / "ml")])
    _mod().main(common + ["--layer", "1", "--out-dir", str(tmp_path / "one")])
    ml = json.loads(next((tmp_path / "ml").glob("otr18ml_*.json")).read_text())
    one = json.loads(next((tmp_path / "one").glob("otr18_*.json")).read_text())
    assert ml["layers"] == [0, 1, 2] and set(ml["by_layer"]) == {"0", "1", "2"}
    b = ml["by_layer"]["1"]
    assert b["readout_check"] == one["readout_check"] and b["cosines"] == pytest.approx(one["cosines"])
    assert [p["p_role"] for p in b["points"]] == pytest.approx([p["p_role"] for p in one["points"]], abs=1e-5)


def test_multilayer_submit_uses_otr17_layers():
    import re
    pat = r'^\s*"([^|"]+)\|[^|]*\|([0-9,]+)\|'
    a = re.findall(pat, (ROOT / "scripts/slurm/otr18ml_dev_submit.sh").read_text(), re.M)
    b = re.findall(pat, (ROOT / "scripts/slurm/otr17_dev_submit.sh").read_text(), re.M)
    assert a == b and len(a) == 7
