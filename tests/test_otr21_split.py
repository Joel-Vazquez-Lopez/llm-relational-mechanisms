"""CPU-only regression against OTR-21 at freeze commit 67115e1. No model or sealed data.

fixtures/otr21_v1_0_0.py is the exact historical script from that commit. Only
the forward function is replaced in both ASTs, after checking it is unchanged;
selection, random heads, reference means, records, bootstrap and JSON are real.
Clock values are fixed because elapsed time is intrinsically nondeterministic.
"""
import ast
import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "tests/fixtures/otr21_v1_0_0.py"
NEW = ROOT / "scripts/otr21_faithfulness.py"


def load_stubbed(path, monkeypatch):
    tree = ast.parse(path.read_text())
    forward = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "forward")
    stub = ast.parse('''
def forward(it, correct, keep=None, scope=None, capture=False):
    import numpy as np
    base = it.scale + len(it.question) / 100
    if scope is not None:
        base = base * .1 + sum(float(v.sum()) for v in means_q.values()) / 100
        base += sum(l + h for l, h in keep) / 20
    return base, {li: np.array([it.scale, li], float) for li in all_layers} if capture else {}
''').body[0]
    forward.body = stub.body
    ast.fix_missing_locations(tree)
    module = types.ModuleType("otr21_regression")
    # The historical fixture runs as if it still lived at scripts/otr21_faithfulness.py.
    module.__file__ = str(NEW)
    exec(compile(tree, str(path), "exec"), module.__dict__)
    module.time = types.SimpleNamespace(time=lambda: 100., strftime=lambda _: "20260101T000000")
    module.ask = lambda it, tmpl, _: types.SimpleNamespace(**dict(vars(it), question=tmpl))
    return module


def pairs(seed, failing, working, instruction, cons, n_per, split):
    # Synthetic item records only. Deliberately refuse every sealed split.
    assert split == "dev"
    out = []
    for c in cons:
        for i in range(n_per):
            item = types.SimpleNamespace(item_id=f"{c}:{i}", family_id=f"f{i % 10:02}",
                                         construction=c, agent="A", patient="B", scale=1 + i / 10)
            out.append((item, None, None))
    return out


@pytest.mark.parametrize("n_per", [None, 10])
def test_dev_complete_json_is_byte_identical(monkeypatch, tmp_path, n_per):
    old_tree, new_tree = ast.parse(OLD.read_text()), ast.parse(NEW.read_text())
    forward = lambda t: next(n for n in ast.walk(t) if isinstance(n, ast.FunctionDef) and n.name == "forward")
    assert ast.dump(forward(old_tree)) == ast.dump(forward(new_tree))
    o9 = types.ModuleType("otr09_answer_patching")
    o9.make_pairs = pairs
    o9.attn_modules = lambda _: {i: (None, 4, 1) for i in (0, 1, 2, 3)}
    hf = types.ModuleType("relational_lab.instrumentation.hf_scoring")
    hf.load_tokenizer = lambda _: None
    hf.load_for_run = lambda *a, **k: (None, "cpu")
    patch = types.ModuleType("relational_lab.instrumentation.patching")
    patch.decoder_layers = lambda _: [None] * 4
    patch.answer_token = lambda tok, name, lead: name
    patch._encode_one = lambda *a: None
    torch = types.ModuleType("torch")
    torch.bfloat16 = None
    for name, module in (("torch", torch), ("otr09_answer_patching", o9),
                         (hf.__name__, hf), (patch.__name__, patch)):
        monkeypatch.setitem(sys.modules, name, module)
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps({"head_scan": {"top20": ["1.0", "1.2", "2.1"]}}))
    common = ["--model", "synthetic", "--rank-from", str(prior), "--k", "3",
              "--n-random", "2", "--n-boot", "12"]
    if n_per is not None:
        common += ["--n-per", str(n_per)]
    outputs = []
    for i, (path, flags) in enumerate(((OLD, []), (NEW, []), (NEW, ["--split", "dev"]))):
        out = tmp_path / str(i)
        load_stubbed(path, monkeypatch).main(common + flags + ["--out-dir", str(out)])
        outputs.append(next(out.glob("otr21_*.json")).read_bytes())
    assert outputs[0] == outputs[1] == outputs[2]


def test_test_split_uses_development_reference_folds_only():
    spec = importlib.util.spec_from_file_location("otr21_selection", NEW)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []

    def fake_pairs(seed, failing, working, instruction, cons, n_per, split):
        calls.append((seed, n_per, split))
        return [(types.SimpleNamespace(item_id=f"{split}:{i}", family_id=f"{split}:{i:02}",
                                       agent="A", patient="B"), None, None) for i in range(n_per)]

    # A test1 label exercises the test branch; all items are synthetic, no generator is imported.
    args = types.SimpleNamespace(seed=2026, n_per=32, split="test1", instruction="")
    ref, ev = module.select_items(fake_pairs, lambda t, n, l: n, None, args, ["active"], False)
    assert calls == [(2026, 64, "dev"), (2026, 32, "test1")]
    assert [int(r.item_id.split(":")[1]) % 5 for r in ref] == [i % 5 for i in range(64) if i % 5 < 3]
    assert len(ev) == 32 and all(r.item_id.startswith("test1:") for r in ev)
    assert not {r.family_id for r in ref} & {r.family_id for r in ev}


def test_frozen_original_fixture():
    # git show 67115e1:scripts/otr21_faithfulness.py, unmodified historical oracle.
    assert hashlib.sha256(OLD.read_bytes()).hexdigest() == ORIGINAL_SHA256


ORIGINAL_SHA256 = "e06cdc48a9426e21af3dd866671a6380aaf5a392aa20a7c66bea1f9387e3dea2"
