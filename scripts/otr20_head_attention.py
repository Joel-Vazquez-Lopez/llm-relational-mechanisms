#!/usr/bin/env python
"""OTR-20: where do the frozen answer-position heads look? (exploratory, development data)

The frozen top-20 heads repair the failing question when patched (C5) and lower the margin when
ablated (OTR-19), for agent and patient questions alike. If they fetch a name from the sentence,
their attention from the answer position should fall on the name that the model then prefers.

For each item (core OTR stimuli, four constructions) and question
    working   "Who was the {ing} done by?"     correct: agent
    failing   "Who was someone {past} by?"     correct: agent
    patient   "Who did someone {lemma}?"       correct: patient
we record the margin m = logit(correct) - logit(other) at the answer position and, for each frozen
head and for 20 random heads from the same layers (5 draws), the attention weight from the answer
position to the agent's tokens and to the patient's tokens (summed over subtokens). Attention is read
with the eager implementation (output_attentions=True); nothing is patched.

Summaries per question: mean attention to agent and to patient over the frozen heads, and the share of
items whose frozen heads attend more to the name the model prefers (sign of A - P equals sign of the
agent-minus-patient margin). The failing question is split by whether the model prefers the agent.

    python scripts/otr20_head_attention.py --model google/gemma-4-31B-it --chat-template \\
        --rank-from results/otr09_google__gemma-4-31B-it_dev_20261118T164326.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import otr09_answer_patching as o9  # noqa: E402

from relational_lab.experiments.question_templates import fill as fill_template  # noqa: E402
from relational_lab.experiments.splits import SPLITS  # noqa: E402
from relational_lab.experiments.splits import status as split_status  # noqa: E402

OTR20_VERSION = "1.0.0"
QUESTIONS = {
    "working": ("Who was the {ing} done by?", "agent"),
    "failing": ("Who was someone {past} by?", "agent"),
    "patient": ("Who did someone {lemma}?", "patient"),
}


def ask(it, template, instruction):
    q = fill_template(template, it.verb, it.lemma)
    prompt = it.prompt.replace(f"\nQuestion: {it.question}\n", f"\nQuestion: {q}\n")
    assert prompt.count(q) == 1, prompt
    if instruction and f"\n{instruction}\nAnswer:" not in prompt:
        prompt = prompt.replace("\nAnswer:", f"\n{instruction}\nAnswer:")
    return dataclasses.replace(it, question=q, prompt=prompt)


def name_positions(it, offsets, role):
    """Token positions overlapping the prompt span of the agent's or the patient's name in the sentence."""
    nm = next(n for n in it.names if n.is_agent == (role == "agent"))
    a, b = nm.prompt_char_start, nm.prompt_char_end
    return [i for i, (s, e) in enumerate(offsets) if e > s and s < b and e > a]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--rank-from", type=Path, required=True, help="frozen dev OTR-09 file; its head_scan.top20 are the heads")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--n-random", type=int, default=5)
    p.add_argument("--instruction", default="Reply with one name only.")
    p.add_argument("--constructions", default="active,object_cleft,passive,by_cleft")
    p.add_argument("--n-per", type=int, default=32)
    p.add_argument("--chat-template", action="store_true")
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--assistant-prefix", default="")
    p.add_argument("--template-kwarg", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device-map", default=None)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--split", default="dev", choices=["dev"], help="development data only (exploratory)")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = p.parse_args(argv)
    assert args.split in SPLITS

    from relational_lab.instrumentation import chat as _chat
    chat_kwargs = _chat.configure(no_thinking=args.no_thinking, template_kwargs=args.template_kwarg,
                                  assistant_prefix=args.assistant_prefix)
    import torch

    from relational_lab.instrumentation.hf_scoring import load_for_run, load_tokenizer
    from relational_lab.instrumentation.patching import _encode_one, answer_token, decoder_layers

    prior = json.loads(args.rank_from.read_text())
    frozen = prior["head_scan"]["top20"][:args.k]
    heads = [tuple(int(x) for x in key.split(".")) for key in frozen]

    tok = load_tokenizer(args.model)
    model, device = load_for_run(args.model, dtype=getattr(torch, args.dtype), device_map=args.device_map)
    model.set_attn_implementation("eager")
    layers = decoder_layers(model)
    L = len(layers)
    attn = o9.attn_modules(layers)
    missing = [f"{li}.{h}" for li, h in heads if li not in attn or h >= attn[li][1]]
    if missing:
        raise SystemExit(f"frozen heads not found in this model: {missing}")
    head_layers = sorted({li for li, _ in heads})
    pool = [(li, h) for li in head_layers for h in range(attn[li][1]) if (li, h) not in set(heads)]
    rng = random.Random(args.seed)
    rand_sets = [rng.sample(pool, len(heads)) for _ in range(args.n_random)]
    lead = not args.chat_template
    cons = [c.strip() for c in args.constructions.split(",")]
    trip = o9.make_pairs(args.seed, "Who was someone {past} by?", "Who was the {ing} done by?", args.instruction,
                         cons, args.n_per, split=args.split)
    items = [b for b, _, _ in trip if answer_token(tok, b.agent, lead) != answer_token(tok, b.patient, lead)]
    attn_layers = sorted(attn)

    def run(it, role):
        ids, offs = _encode_one(tok, it.prompt, args.chat_template)
        with torch.no_grad():
            out = model(input_ids=torch.tensor([ids], device=device), output_attentions=True)
        lg = out.logits[0, -1].float()
        right, wrong = (it.agent, it.patient) if role == "agent" else (it.patient, it.agent)
        m = float(lg[answer_token(tok, right, lead)] - lg[answer_token(tok, wrong, lead)])
        att = out.attentions
        if len(att) == L:
            by_layer = {li: att[li] for li in head_layers}
        elif len(att) == len(attn_layers):
            by_layer = {li: att[attn_layers.index(li)] for li in head_layers}
        else:
            raise SystemExit(f"cannot map {len(att)} attention tensors to {L} layers")
        pa, pp = name_positions(it, offs, "agent"), name_positions(it, offs, "patient")
        if not pa or not pp:
            raise SystemExit(f"name tokens not found in {it.item_id}")

        def mass(hset):
            return [[float(by_layer[li][0, h, -1, pa].sum()), float(by_layer[li][0, h, -1, pp].sum())] for li, h in hset]
        return m, mass(heads), [mass(rs) for rs in rand_sets]

    records = []
    t0 = time.time()
    for n, b in enumerate(items):
        rec = {"item_id": b.item_id, "family_id": b.family_id, "construction": b.construction}
        for q, (tmpl, role) in QUESTIONS.items():
            m, top, rnd = run(ask(b, tmpl, args.instruction), role)
            # agent-minus-patient margin, whatever the question asks for
            rec[q] = {"margin": m, "agent_margin": m if role == "agent" else -m, "top": top, "random": rnd}
        records.append(rec)
        if n and n % 20 == 0:
            print(f"  {n}/{len(items)} items, {time.time() - t0:.0f}s", flush=True)

    def summarise(recs, q):
        if not recs:
            return None
        A = [sum(a for a, _ in r[q]["top"]) / len(r[q]["top"]) for r in recs]
        P = [sum(p for _, p in r[q]["top"]) / len(r[q]["top"]) for r in recs]
        RA = [sum(sum(a for a, _ in rs) / len(rs) for rs in r[q]["random"]) / len(r[q]["random"]) for r in recs]
        RP = [sum(sum(p for _, p in rs) / len(rs) for rs in r[q]["random"]) / len(r[q]["random"]) for r in recs]
        agree = [((a - pp) > 0) == (r[q]["agent_margin"] > 0) for a, pp, r in zip(A, P, recs)]
        mean = lambda xs: sum(xs) / len(xs)
        return {"n": len(recs), "top_attn_agent": mean(A), "top_attn_patient": mean(P),
                "random_attn_agent": mean(RA), "random_attn_patient": mean(RP),
                "share_top_attends_to_preferred_name": mean(agree),
                "share_model_prefers_agent": mean([r[q]["agent_margin"] > 0 for r in recs])}

    summary = {q: summarise(records, q) for q in QUESTIONS}
    summary["failing_prefers_agent"] = summarise([r for r in records if r["failing"]["agent_margin"] > 0], "failing")
    summary["failing_prefers_patient"] = summarise([r for r in records if r["failing"]["agent_margin"] <= 0], "failing")
    per_head = {}
    for j, key in enumerate(frozen):
        per_head[key] = {q: [sum(r[q]["top"][j][0] for r in records) / len(records),
                             sum(r[q]["top"][j][1] for r in records) / len(records)] for q in QUESTIONS}
    report = {
        "experiment": "OTR-20 head attention", "version": OTR20_VERSION, "status": split_status(args.split),
        "split": args.split, "model": args.model, "rank_from": args.rank_from.name, "frozen_heads": frozen,
        "random_head_sets": [[f"{li}.{h}" for li, h in rs] for rs in rand_sets],
        "questions": {q: t for q, (t, _) in QUESTIONS.items()}, "instruction": args.instruction,
        "chat_template": args.chat_template, "chat_template_kwargs": chat_kwargs, "n_items": len(records),
        "summary": summary, "per_head_mean_attention_agent_patient": per_head, "records": records,
        "seconds": round(time.time() - t0, 1),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"otr20_{args.model.replace('/', '__')}_{args.split}_{time.strftime('%Y%m%dT%H%M%S')}.json"
    out.write_text(json.dumps(report))
    print(f"Wrote {out}")
    for q, s in summary.items():
        if s:
            print(f"[{q}] n={s['n']} top heads: agent {s['top_attn_agent']:.3f} / patient {s['top_attn_patient']:.3f} | "
                  f"random: agent {s['random_attn_agent']:.3f} / patient {s['random_attn_patient']:.3f} | "
                  f"attend to preferred name {s['share_top_attends_to_preferred_name']:.2f}")


if __name__ == "__main__":
    main()
