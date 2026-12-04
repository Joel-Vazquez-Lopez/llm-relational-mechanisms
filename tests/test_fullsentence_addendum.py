"""Full-sentence addendum analysis: statement-form matching and paired FS1 on synthetic generation files."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location(
        "fsa", ROOT / "papers" / "order-to-role" / "analysis" / "fullsentence_addendum.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_statement_form():
    m = _mod()
    iid = "Daniel>Frank:watch:active:agent:active"
    assert m.statement_form("Frank was watched by Daniel.", iid)
    assert m.statement_form("Frank was someone watched by Daniel.", iid)
    assert m.statement_form("Frank was the one who was watched by Daniel.", iid)
    assert not m.statement_form("Daniel watched Frank.", iid)
    assert not m.statement_form("Frank", iid)
    assert not m.statement_form("Daniel was watched by Frank.", iid)


def _write(d, model, split, tpl, instr, rows, stamp):
    slug = model.replace("/", "__")
    q = "who-was-someone-past-by" if "someone" in tpl else "who-was-the-ing-done-by"
    D = {"model": model, "question_template": tpl, "question_role": "agent", "instruction": instr, "rows": rows}
    (d / f"otrgen_{slug}_{split}_q-{q}_{stamp}.json").write_text(json.dumps(D))


def test_paired_fs1(tmp_path):
    m = _mod()
    model = "google/gemma-4-31B-it"
    pairs = [("Anna", "Tom"), ("Lisa", "Mark"), ("Rose", "Paul"), ("Kate", "John")]
    one, full, work = [], [], []
    for a, p in pairs:
        for c in ("active", "passive"):
            iid = f"{a}>{p}:watch:{c}:agent:active"
            one.append({"item_id": iid, "construction": c, "correct": False, "output": p})
            full.append({"item_id": iid, "construction": c, "correct": True, "output": f"{p} was watched by {a}."})
            work.append({"item_id": iid, "construction": c, "correct": True, "output": a})
    fs_dir, one_dir = tmp_path / "fs", tmp_path / "one"
    fs_dir.mkdir()
    one_dir.mkdir()
    _write(one_dir, model, "test0", m.FAIL_T, m.ONE_INSTR, one, "20261126T000000")
    _write(fs_dir, model, "test0", m.FAIL_T, m.FS_INSTR, full, "20261205T000000")
    _write(fs_dir, model, "test0", m.WORK_T, m.FS_INSTR, work, "20261205T000001")
    table, unmatched = m.analyse(str(fs_dir), str(one_dir), "test0")
    (r,) = table
    assert r["fs1_one"] == 0 and r["fs1_full"] == 1 and r["fs1_diff"] == 1
    assert r["fs1_verdict"] == "PASS" and r["fs1_matches_prediction"] and r["fs1_families"] == 4
    assert r["fs2_statement_share"] == 1 and r["fs3_working_full"] == 1 and unmatched[model] == []


def test_submit_script_refuses_without_committed_freeze():
    text = (ROOT / "scripts/slurm/otr_fullsentence_test0_submit.sh").read_text()
    assert "git diff --quiet HEAD -- \"$FREEZE\"" in text and "--out-dir \"$OUT\"" in text
    assert "--n 512" in text and "Answer with a full sentence." in text
    assert text.count("|1|") + text.count("|2|") == 7
