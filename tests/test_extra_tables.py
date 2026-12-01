"""Order-to-Role extra dev tables: WIKI verb split indexing and the battery/OTR-15 readers on toy files."""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "papers" / "order-to-role" / "analysis"


def _mod():
    pytest = __import__("pytest")
    pytest.importorskip("matplotlib")  # build_results draws figures
    sys.path.insert(0, str(ANALYSIS))
    spec = importlib.util.spec_from_file_location("xt", ANALYSIS / "extra_tables.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _rec(aid, lemma, agent, patient):
    s = f"{patient} was {lemma}ed by {agent}."
    return {"article_id": aid, "lemma": lemma, "agent": agent, "patient": patient, "sentence": s, "kind": "passive",
            "past": lemma + "ed", "pp": lemma + "ed", "ing": lemma + "ing"}


def test_wiki_verb_split_uses_load_records_index(tmp_path):
    m = _mod()
    recs = [_rec("10", "succeed", "Ann Bell", "Carl Dunn"),
            _rec("10", "replace", "Ed Ford", "Gus Hall J."),  # truncated name: dropped by load_records
            _rec("11", "defeat", "Ida Jones", "Kim Lee")]
    wf = tmp_path / "wiki.jsonl"
    wf.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    lem = m.wiki_lemmas(str(wf))
    assert lem == {("10", 0): "succeed", ("11", 1): "defeat"}  # idx counts kept records only

    res = tmp_path / "res"
    res.mkdir()
    items = lambda vals: [{"item_id": f"wiki:{a}:{i}:wiki_passive:real", "family_id": f"wiki:{a}:{i}", "repair": v}
                          for (a, i), v in zip([("10", 0), ("11", 1)], vals)]
    frozen = m.B.FREEZE_FILES["microsoft__phi-4"]["otr09"]
    run = {"transfer": {"from": f"results/{frozen}",
                        "by_k": {"20": {"all_items": {"items": items([0.9, 0.5])},
                                        "random_same_layers": {"items": items([0.1, 0.0])}}}},
           "circuit_eval": {"by_k": {"20": {"top": {"items": items([0.0, 0.0])}}}}}  # re-ranked heads: ignored
    name = m.WIKI_RUNS["microsoft__phi-4"]
    (res / name).write_text(json.dumps(run))
    used = []
    rows = {r["verbs"]: r for r in m.wiki_verb_split(str(res), str(wf), used)}
    assert used == [name]
    assert rows["weak"]["top20_repair"] == 0.9 and rows["weak"]["n_items"] == 1
    assert rows["prototypical"]["top_minus_random"] == 0.5
    assert rows["all"]["n_items"] == 2

    run["transfer"]["from"] = "results/otr09_other.json"
    (res / name).write_text(json.dumps(run))
    with __import__("pytest").raises(SystemExit):
        m.wiki_verb_split(str(res), str(wf), [])


def test_battery_and_formats_read_toy_files(tmp_path):
    m = _mod()
    row = lambda a, p, ok, **kw: {"item_id": f"{a}>{p}:watch:active:agent:active", "correct": ok, **kw}
    (tmp_path / "otrgen_microsoft__phi-4_dev_q-who-was-someone-past-by_20261126T000000.json").write_text(
        json.dumps({"named_rate": 1.0, "rows": [row("Ann", "Bob", True), row("Cy", "Di", False)]}))
    fmt_rows = [row("Ann", "Bob", ok, format=f, question_kind=q)
                for f in m.FORMATS for q, ok in (("failing", False), ("working", True))]
    (tmp_path / "otr15_microsoft__phi-4_dev_20261126T000000.json").write_text(json.dumps({"rows": fmt_rows}))
    used = []
    b = m.battery(str(tmp_path), used)
    assert len(b) == 1 and b[0]["accuracy"] == 0.5 and b[0]["model"] == "phi-4"
    p = m.prompt_formats(str(tmp_path), used)
    assert [r["format"] for r in p] == m.FORMATS
    assert all(r["working_minus_failing"] == 1.0 for r in p)
