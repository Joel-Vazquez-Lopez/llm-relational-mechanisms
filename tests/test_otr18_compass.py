"""OTR-18 compass: agent-minus-patient separation on hand-built points, and a run on the real dev outputs."""
import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "papers" / "order-to-role" / "analysis" / "fig_otr18_compass.py"


def _mod():
    spec = importlib.util.spec_from_file_location("compass", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _pt(c, slot, role, pr, po, s="eval"):
    return {"construction": c, "slot": slot, "role": role, "set": s, "p_role": pr, "p_order_perp": po}


def test_separation_signs_and_units():
    m = _mod()
    pts = []
    # active: agent first, same role coordinate; passive: agent second, far on role axis
    for k in (-1.0, 1.0):
        pts += [_pt("active", "first_name", 1, k, 10 + k), _pt("active", "second_name", 0, k, -10 + k)]
        pts += [_pt("passive", "first_name", 0, k, 10 + k), _pt("passive", "second_name", 1, 20 + k, -10 + k)]
        pts += [_pt("object_cleft", "first_name", 0, k, 10 + k), _pt("object_cleft", "second_name", 1, 20 + k, -10 + k)]
        pts += [_pt("by_cleft", "first_name", 1, 20 + k, 10 + k), _pt("by_cleft", "second_name", 0, k, -10 + k)]
    pts.append(_pt("active", "first_name", 1, 999.0, 999.0, s="fit"))  # fit states must be ignored
    d = {"model": "x/gemma-4-31B-it", "layers": [3], "n_layers": 10, "by_layer": {"3": {"points": pts}}}
    rows = {r["construction"]: r for r in m.compass_rows(d)}
    assert rows["active"]["role_sep_sd"] == pytest.approx(0.0)
    assert rows["active"]["order_sep_sd"] == pytest.approx(20.0)   # within-cell SD is 1
    assert rows["passive"]["role_sep_sd"] == pytest.approx(20.0)
    assert rows["passive"]["order_sep_sd"] == pytest.approx(-20.0)
    assert rows["by_cleft"]["role_sep_sd"] > 0 and rows["by_cleft"]["order_sep_sd"] > 0
    assert rows["active"]["model"] == "Gemma" and rows["active"]["rel_depth"] == pytest.approx(0.3)


@pytest.mark.skipif(not list((ROOT / "results").glob("otr18ml_*_dev_*.json")), reason="no OTR-18 multilayer outputs")
def test_runs_on_dev_outputs(tmp_path):
    subprocess.run([sys.executable, str(SCRIPT), "--results", str(ROOT / "results"), "--out", str(tmp_path)], check=True)
    rows = list(csv.DictReader(open(tmp_path / "tables" / "otr18_compass_dev.csv")))
    assert {r["model"] for r in rows} >= {"Gemma", "Llama 70B"}
    act = [r for r in rows if r["construction"] == "active"]
    assert all(float(r["order_sep_sd"]) > 0 for r in act)   # agent comes first in actives
    assert (tmp_path / "figures" / "fig13_otr18_compass_all.pdf").exists()
