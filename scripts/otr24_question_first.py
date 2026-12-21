#!/usr/bin/env python
"""OTR-24: does the decision move when the question comes BEFORE the sentence? (exploratory, dev only)

In the standard prompt ("Sentence: ...\\nQuestion: ...\\nAnswer:") the name tokens cannot attend to the
question (causal masking), so whatever the question changes must happen at or after the question tokens,
and OTR-07/09 place the decision at the answer position. With the question first, the sentence is read
knowing what is asked. If the failing question fails because the participant is selected only at the
answer position from codes built without the question, then putting the question first should (a) raise
accuracy on the failing question and/or (b) move the residual handover earlier and change the heads.

This is OTR-09 unchanged (v1.1.0: baseline accuracy, residual patching layer curve, head scan, circuit
test) with one switch, --order:
    sentence-first   the standard prompt (a same-day rerun, for a like-for-like comparison)
    question-first   "Question: ...\\nSentence: ...\\n<instruction>\\nAnswer:"
Only the core OTR stimuli and --split dev are allowed. The output JSON gets "prompt_order".

    python scripts/otr24_question_first.py --order question-first --model microsoft/phi-4 \\
        --chat-template --instruction "Reply with one name only." --out-dir results/qfirst_dev/question-first
"""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import otr09_answer_patching as o9  # noqa: E402

OTR24_VERSION = "1.0.0"


def question_first(it):
    lines = it.prompt.split("\n")
    i_s = [i for i, ln in enumerate(lines) if ln.startswith("Sentence: ")]
    i_q = [i for i, ln in enumerate(lines) if ln.startswith("Question: ")]
    assert len(i_s) == 1 and len(i_q) == 1 and i_q[0] == i_s[0] + 1, it.prompt
    lines[i_s[0]], lines[i_q[0]] = lines[i_q[0]], lines[i_s[0]]
    return dataclasses.replace(it, prompt="\n".join(lines))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--order" not in argv:
        raise SystemExit("--order sentence-first|question-first is required")
    i = argv.index("--order")
    order = argv[i + 1]
    del argv[i:i + 2]
    if order not in ("sentence-first", "question-first"):
        raise SystemExit("--order must be sentence-first or question-first")
    for flag, ok in (("--split", "dev"), ("--stimuli", "otr")):
        if flag in argv and argv[argv.index(flag) + 1] != ok:
            raise SystemExit(f"OTR-24 runs only with {flag} {ok}")
    out_dir = Path(argv[argv.index("--out-dir") + 1]) if "--out-dir" in argv else ROOT / "results"
    before = set(out_dir.glob("otr09_*.json")) if out_dir.exists() else set()

    if order == "question-first":
        original = o9.make_pairs

        def make_pairs(*a, **k):
            return [tuple(question_first(it) for it in t) for t in original(*a, **k)]
        o9.make_pairs = make_pairs

    o9.main(argv)
    for f in sorted(set(out_dir.glob("otr09_*.json")) - before):
        d = json.loads(f.read_text())
        d.update({"experiment": "OTR-24 (OTR-09 with prompt order)", "otr24_version": OTR24_VERSION,
                  "prompt_order": order})
        f.write_text(json.dumps(d))
        print("prompt_order", order, "->", f)


if __name__ == "__main__":
    main()
