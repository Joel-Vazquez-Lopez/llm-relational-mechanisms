"""OTR-17 role direction: subspace edits, direction fit on synthetic states, tiny-model smoke run."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("o17", ROOT / "scripts" / "otr17_role_direction.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_swap_and_remove_identities():
    m = _mod()
    rng = np.random.default_rng(0)
    h1, h2 = rng.standard_normal(10), rng.standard_normal(10)
    P = m.orthonormal(rng.standard_normal((3, 10)))
    assert np.allclose(P @ P.T, np.eye(3))
    a, b = m.swap_in_subspace(h1, h2, P)
    assert np.allclose(a @ P.T, h2 @ P.T) and np.allclose(b @ P.T, h1 @ P.T)  # components exchanged
    Q = m.orthonormal(np.vstack([P, rng.standard_normal((7, 10))]))[3:]  # complement
    assert np.allclose(a @ Q.T, h1 @ Q.T) and np.allclose(b @ Q.T, h2 @ Q.T)  # the rest untouched
    a2, b2 = m.swap_in_subspace(a, b, P)
    assert np.allclose(a2, h1) and np.allclose(b2, h2)  # swapping twice = identity
    full = m.orthonormal(np.eye(10))
    a3, b3 = m.swap_in_subspace(h1, h2, full)
    assert np.allclose(a3, h2) and np.allclose(b3, h1)  # full space = exchanging the states
    mc = np.array([0.5, -1.0, 2.0])
    assert np.allclose(m.remove_in_subspace(h1, P, mc) @ P.T, mc)


def test_fit_recovers_planted_role_direction():
    """States = name identity + planted role/order/function directions + noise: r recovers role, not order."""
    m = _mod()
    rng = np.random.default_rng(1)
    D, names = 40, [f"N{i}" for i in range(6)]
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
    X = np.array(X)
    d = m.fit_directions(X, rows, lem, names, k_max=4)
    cos = lambda a, b: a @ b / np.linalg.norm(a) / np.linalg.norm(b)  # noqa: E731
    assert cos(d["r"], v_role) > 0.98 and cos(d["o"], v_order) > 0.98 and cos(d["f"], v_func) > 0.98
    assert np.allclose(d["role_basis"][0], d["r"] / np.linalg.norm(d["r"]))
    assert np.allclose(d["role_basis"] @ d["role_basis"].T, np.eye(len(d["role_basis"])), atol=1e-8)
    ro = m.readout(X, rows, d["r"], X, rows)
    assert ro["accuracy"] > 0.95 and ro["accuracy_role_ne_order"] > 0.95


def test_boot_summary_share():
    m = _mod()
    dd = {"a": [-1.0, -1.0], "b": [-2.0]}
    rr = {"a": [-2.0, -2.0], "b": [-4.0]}
    ff = {"a": [1.0, 0.0], "b": [1.0]}
    s = m.boot_summary(dd, rr, ff, n=200)
    assert s["share_of_reference"] == pytest.approx(0.5) and s["flip_rate"] == pytest.approx(2 / 3)
    assert s["share_ci95"][0] == pytest.approx(0.5) and s["n"] == 3 and s["n_families"] == 2


def _run(monkeypatch, tmp_path, layers, extra=()):
    pytest.importorskip("transformers")
    from test_logit_lens import _tiny
    _tiny(monkeypatch)
    _mod().main(["--model", "tiny", "--dtype", "float32", "--layers", layers, "--max-sentences", "48",
                 "--k", "1,2", "--n-random", "2", "--batch-size", "8", "--out-dir", str(tmp_path), *extra])
    return json.loads(next(tmp_path.glob("otr17_*.json")).read_text())


def test_smoke(monkeypatch, tmp_path):
    r = _run(monkeypatch, tmp_path, "1,0")
    assert r["role_layer"] == 1 and set(r["results"]) == {"1", "0"}
    res = r["results"]["1"]
    assert res["n_eval_prompts"] > 0 and res["role_basis_rank"] >= 1
    edits = {"reference", "swap_role_k1", "swap_role_k2", "swap_order", "swap_function", "swap_random_k1_0",
             "swap_random_k1_1", "swap_random_k2", "remove_role_k1", "remove_order", "remove_random_k1_0"}
    assert set(res["items"][0]) >= edits | {"ld", "item_id"}
    assert all(np.isfinite(x[e]) for x in res["items"] for e in edits)


def test_edits_at_last_layer_cannot_reach_answer(monkeypatch, tmp_path):
    """names are not the answer position: editing them at the last layer leaves the answer unchanged"""
    r = _run(monkeypatch, tmp_path, "2")
    for x in r["results"]["2"]["items"]:
        for e in ("reference", "swap_role_k1", "remove_role_k1", "swap_random_k2"):
            assert abs(x[e] - x["ld"]) < 1e-4


def test_partners_are_role_swapped():
    m = _mod()
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from relational_lab.experiments import order_role_stimuli as ors
    it = next(i for i in ors.generate_items(seed=2026) if i.construction == "object_cleft")
    q = ors.build_item(it.patient, it.agent, it.lemma, it.verb, m.PARTNER[it.construction], "agent", "active")
    assert [n.name for n in q.names] == [n.name for n in it.names]
    assert [n.is_agent for n in q.names] == [not n.is_agent for n in it.names]
    assert [(n.is_first, n.is_subject) for n in q.names] == [(n.is_first, n.is_subject) for n in it.names]


def test_submit_script_uses_frozen_role_layers():
    import re
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    import otr_freeze_score as S
    rows = re.findall(r'^\s*"([^|"]+)\|[^|]*\|([0-9,]+)\|', (ROOT / "scripts/slurm/otr17_dev_submit.sh").read_text(), re.M)
    assert len(rows) == 7
    for model, layers in rows:
        assert int(layers.split(",")[0]) == S.ALL_FROZEN[model]["role"], model
