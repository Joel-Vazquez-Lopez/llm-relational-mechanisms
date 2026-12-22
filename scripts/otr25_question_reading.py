#!/usr/bin/env python
"""OTR-25: do models MISREAD the failing question, or read it right and still pick the wrong name?
(exploratory, development data only; answers course review R3, major point 1)

For each of four questions about the same sentences, three greedy generations per item:
  answer     the standard prompt + "Reply with one name only."  (as in the generation checks)
  rephrase   "Rewrite the question in your own words, without answering it."  The rewritten question
             is classified by rule as asking for the agent, the patient, or unclear (`classify`).
  choice     "Which person is this question asking for?  A. the one who <past> the other
             B. the one who was <past> by the other"  (option order alternates by item)
Questions (all with the same sentence):
  failing   "Who was someone {past} by?"   (agent)
  working   "Who was the {ing} done by?"   (agent)
  agent     "Who {past} someone?"          (agent; control for the reading probes)
  patient   "Who did someone {lemma}?"     (patient; control)
Readout, per model and question: share of rephrasings and choices that read the question as asking for
the agent / the patient; and, for the failing question, answer accuracy given a correct vs a wrong
reading (same item). If wrong answers go with wrong readings, the failure is (at least partly) in
interpreting the question; if they occur with correct readings, it is in selecting the participant.

    python scripts/otr25_question_reading.py --model microsoft/phi-4 --chat-template --out-dir results/qread_dev
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import otr_generate_check as gc  # noqa: E402

OTR25_VERSION = "1.0.0"
QUESTIONS = {
    "failing": ("Who was someone {past} by?", "agent"),
    "working": ("Who was the {ing} done by?", "agent"),
    "agent": ("Who {past} someone?", "agent"),
    "patient": ("Who did someone {lemma}?", "patient"),
}
ANSWER_INSTR = "Reply with one name only."
REPHRASE_INSTR = ("Rewrite the question in your own words, without answering it. "
                  "Reply with the rewritten question only.")


def choice_block(past: str, swap: bool) -> tuple[str, dict]:
    opts = [("agent", f"the one who {past} the other"), ("patient", f"the one who was {past} by the other")]
    if swap:
        opts = opts[::-1]
    text = ("Which person is this question asking for?\n"
            f"A. {opts[0][1]}\nB. {opts[1][1]}\nReply with A or B only.")
    return text, {"A": opts[0][0], "B": opts[1][0]}


def classify(text: str, lemma: str, past: str) -> str:
    """Role a rewritten question asks for: agent / patient / unclear. Rules, in order:
    a passive by-phrase (by whom, ... by?) -> agent; 'who was/got/is ... <past>' -> patient;
    'who(m) did/does X <lemma>' -> patient; 'who <past>' / 'who did the <lemma>ing' / 'who performed' -> agent."""
    t = " " + re.sub(r"\s+", " ", text.lower().strip().strip('"')) + " "
    t = t.split("?")[0] + " ?" if "?" in t else t
    V, P = re.escape(lemma.lower()), re.escape(past.lower())
    if re.search(r"\bby whom\b|\bby\s*\?|\bby (?:which|what) (?:person|one)\b", t):
        return "agent"
    if re.search(rf"\b(?:one|person|individual|someone|somebody) (?:who|that) {P}\b", t):
        return "agent"  # "who was the one who admired someone"
    if re.search(rf"\b(?:one|person|individual) (?:who|that|whom) (?:\w+ ){{1,2}}{P}\b", t):
        return "patient"  # "who was the person that someone admired"
    if re.search(rf"\b(?:was|were|got|gets|is|being|been)\b(?:\s+\w+){{0,3}}\s+{P}\b", t):
        return "patient"
    if re.search(rf"\bwhom\b", t) or re.search(rf"\bwho (?:did|does|do)\b(?:\s+\w+){{1,3}}\s+{V}\b", t):
        return "patient"
    if re.search(rf"\bwho (?:is the one (?:that|who) |was the one (?:that|who) )?{P}\b", t) \
            or re.search(r"\bwho (?:did|was doing|performed|carried out) the \w+ing\b", t) \
            or re.search(rf"\bwho (?:did|does) the {V}\w*\b", t):
        return "agent"
    return "unclear"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--n", type=int, default=256, help="items per question (balanced sample, as otr_generate_check)")
    p.add_argument("--chat-template", action="store_true")
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--template-kwarg", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device-map", default=None)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--split", default="dev")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results" / "qread_dev")
    args = p.parse_args(argv)
    if args.split != "dev":
        p.error("OTR-25 runs on dev only")
    from relational_lab.instrumentation import chat as _chat
    chat_kwargs = _chat.configure(no_thinking=args.no_thinking, template_kwargs=args.template_kwarg)
    import torch
    from relational_lab.instrumentation.hf_scoring import _prompt_ids, load_for_run, load_tokenizer

    tok = load_tokenizer(args.model)
    model, dev = load_for_run(args.model, dtype=getattr(torch, args.dtype), device_map=args.device_map)

    def generate(prompt: str, max_new: int) -> str:
        ids = _prompt_ids(tok, prompt, args.chat_template)
        x = torch.tensor([ids], device=dev)
        with torch.no_grad():
            out = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
        return tok.decode(out[0, len(ids):], skip_special_tokens=True)

    t0 = time.time()
    rows, summary = [], {}
    for qname, (template, role) in QUESTIONS.items():
        pairs = gc.prepared_prompts("otr", args.seed, args.n, template, role, ANSWER_INSTR, split=args.split)
        for idx, (it, answer_prompt) in enumerate(pairs):
            head = it.prompt.rsplit("\n", 1)[0]  # "Sentence: ...\nQuestion: ..."
            ans = gc.make_row(it, answer_prompt, generate(answer_prompt, 24))
            reph = generate(f"{head}\n{REPHRASE_INSTR}\nRewritten question:", 32).strip().split("\n")[0]
            ctext, cmap = choice_block(it.verb, swap=bool(idx % 2))
            ch_out = generate(f"{head}\n{ctext}\nAnswer:", 4)
            m = re.search(r"\b([AB])\b", ch_out.strip().upper())
            rows.append({"question": qname, "role_asked": role, "item_id": it.item_id, "family_id": it.family_id,
                         "construction": it.construction, "lemma": it.lemma, "sentence": it.sentence,
                         "question_text": it.question, "answer_output": ans["output"], "extracted": ans["extracted"],
                         "answer_correct": ans["correct"], "rephrase": reph,
                         "rephrase_reading": classify(reph, it.lemma, it.verb),
                         "choice_output": ch_out, "choice_swapped": bool(idx % 2),
                         "choice_reading": cmap.get(m.group(1)) if m else "unclear"})
        q = [r for r in rows if r["question"] == qname]
        s = {"n": len(q), "answer_accuracy": sum(r["answer_correct"] for r in q) / len(q)}
        for probe in ("rephrase", "choice"):
            for reading in ("agent", "patient", "unclear"):
                s[f"{probe}_{reading}"] = sum(r[f"{probe}_reading"] == reading for r in q) / len(q)
            right = [r for r in q if r[f"{probe}_reading"] == role]
            wrong = [r for r in q if r[f"{probe}_reading"] not in (role, "unclear")]
            s[f"{probe}_acc_if_read_right"] = (sum(r["answer_correct"] for r in right) / len(right)) if right else None
            s[f"{probe}_acc_if_misread"] = (sum(r["answer_correct"] for r in wrong) / len(wrong)) if wrong else None
            errs = [r for r in q if not r["answer_correct"]]
            s[f"{probe}_errors_with_misreading"] = (sum(r[f"{probe}_reading"] not in (role, "unclear")
                                                        for r in errs) / len(errs)) if errs else None
        summary[qname] = s
        print(qname, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()}))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"otr25_{args.model.replace('/', '__')}_{args.split}_{time.strftime('%Y%m%dT%H%M%S')}.json"
    out.write_text(json.dumps({"experiment": "OTR-25 question reading", "otr25_version": OTR25_VERSION,
                               "status": "exploratory (dev)", "model": args.model, "split": args.split,
                               "chat_template": args.chat_template, "chat_template_kwargs": chat_kwargs,
                               "questions": QUESTIONS, "answer_instruction": ANSWER_INSTR,
                               "rephrase_instruction": REPHRASE_INSTR, "summary": summary,
                               "seconds": round(time.time() - t0, 1), "rows": rows}, indent=1))
    print("Wrote", out)


if __name__ == "__main__":
    main()
