#!/usr/bin/env python
"""OTR-19: are the frozen answer-position heads needed? Mean-ablation knockout with item-level records.

C5 showed that patching the frozen top-20 heads at the answer position repairs the failing question
(sufficiency). OTR-19 asks the converse on questions the model normally answers correctly: if those
heads' outputs at the answer position are replaced by their mean, does the model's preference for the
correct name drop, and by more than when 20 random heads from the same layers are replaced?

For each item (a sentence from the OTR four-construction set) and each question
    working   "Who was the {ing} done by?"   correct name: the agent
    normal    "Who {past} someone?"          correct name: the agent
    patient   "Who did someone {lemma}?"     correct name: the patient   (reported, not claimed)
we compute the margin m = logit(correct) - logit(other) at the answer position (first answer token) in
    baseline   no intervention
    top        the frozen top-k heads mean-ablated at the answer position
    random_j   k random heads from the layers of the frozen heads mean-ablated, j = 1..n_random
The mean of each head's output is taken over reference runs of the same question on development items:
on --split dev, the items of family folds 0-2 (evaluation on folds 3-4, as OTR-12); on a test split, the
development items (evaluation on all items of the test split). Every item's values are stored, so the
scorer (otr19_score.py) can bootstrap over name-pair families.

    python scripts/otr19_head_knockout.py --model google/gemma-4-31B-it --chat-template \\
        --rank-from results/otr09_google__gemma-4-31B-it_dev_20261118T164326.json --split test1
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

OTR19_VERSION = "1.0.0"
QUESTIONS = {  # name: (template, correct role)
    "working": ("Who was the {ing} done by?", "agent"),
    "normal": ("Who {past} someone?", "agent"),
    "patient": ("Who did someone {lemma}?", "patient"),
}


def ask(it, template, instruction):
    """The same sentence with another question (as OTR-12)."""
    q = fill_template(template, it.verb, it.lemma)
    prompt = it.prompt.replace(f"\nQuestion: {it.question}\n", f"\nQuestion: {q}\n")
    assert prompt.count(q) == 1, prompt
    if instruction and f"\n{instruction}\nAnswer:" not in prompt:
        prompt = prompt.replace("\nAnswer:", f"\n{instruction}\nAnswer:")
    return dataclasses.replace(it, question=q, prompt=prompt)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--rank-from", type=Path, required=True, help="frozen dev OTR-09 file; its head_scan.top20 are the heads")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--n-random", type=int, default=5)
    p.add_argument("--base-question", default="Who was someone {past} by?")
    p.add_argument("--source-question", default="Who was the {ing} done by?")
    p.add_argument("--instruction", default="Reply with one name only.")
    p.add_argument("--constructions", default="active,object_cleft,passive,by_cleft")
    p.add_argument("--n-per", type=int, default=32, help="items per construction (evaluation)")
    p.add_argument("--n-ref-per", type=int, default=32, help="development items per construction for the head means")
    p.add_argument("--chat-template", action="store_true")
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--assistant-prefix", default="")
    p.add_argument("--template-kwarg", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device-map", default=None,
                   help="'auto': split the model over all visible GPUs (70B-class models on 2 x H100)")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--split", default="dev", choices=SPLITS, help="test1..test3 only after FREEZE_KNOCKOUT.md")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = p.parse_args(argv)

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
    layers = decoder_layers(model)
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

    def items_for(split, n_per):
        trip = o9.make_pairs(args.seed, args.base_question, args.source_question, args.instruction, cons, n_per,
                             split=split)
        return [b for b, _, _ in trip if answer_token(tok, b.agent, lead) != answer_token(tok, b.patient, lead)]

    if args.split == "dev":
        dev = items_for("dev", args.n_per)
        fams = sorted({b.family_id for b in dev})
        fold = {b.item_id: fams.index(b.family_id) % 5 for b in dev}
        ref = [b for b in dev if fold[b.item_id] < 3]
        ev = [b for b in dev if fold[b.item_id] >= 3]
    else:
        ref = items_for("dev", args.n_ref_per)
        ev = items_for(args.split, args.n_per)

    def forward(it, correct, head_set=None, capture=False):
        caps, hs = {}, []
        if capture:
            for li in head_layers:
                hs.append(attn[li][0].register_forward_pre_hook(
                    lambda m, a, li=li: caps.__setitem__(li, a[0][0, -1].detach().float().cpu().clone())))
        for li, hv in (head_set or {}).items():
            o, _nh, hd = attn[li]

            def phook(_m, a, hv=hv, hd=hd):
                x = a[0].clone()
                for h, v in hv.items():
                    x[0, -1, h * hd:(h + 1) * hd] = v.to(x.device, x.dtype)
                return (x,) + tuple(a[1:])
            hs.append(o.register_forward_pre_hook(phook))
        try:
            ids = torch.tensor([_encode_one(tok, it.prompt, args.chat_template)[0]], device=device)
            with torch.no_grad():
                lg = model(input_ids=ids).logits[0, -1].float()
        finally:
            for h in hs:
                h.remove()
        right, wrong = (it.agent, it.patient) if correct == "agent" else (it.patient, it.agent)
        return float(lg[answer_token(tok, right, lead)] - lg[answer_token(tok, wrong, lead)]), caps

    t0 = time.time()
    # ---- head means per question over the reference (development) items ----
    sums = {q: {} for q in QUESTIONS}
    for b in ref:
        for q, (tmpl, role) in QUESTIONS.items():
            _, caps = forward(ask(b, tmpl, args.instruction), role, capture=True)
            for li, v in caps.items():
                sums[q][li] = sums[q][li] + v if li in sums[q] else v
    means = {q: {li: v / len(ref) for li, v in s.items()} for q, s in sums.items()}

    def ablation(hset, q):
        out = {}
        for li, h in hset:
            hd = attn[li][2]
            out.setdefault(li, {})[h] = means[q][li][h * hd:(h + 1) * hd]
        return out

    ref_seconds = time.time() - t0
    records = []
    t1 = time.time()
    for n, b in enumerate(ev):
        rec = {"item_id": b.item_id, "family_id": b.family_id, "construction": b.construction,
               "agent": b.agent, "patient": b.patient}
        for q, (tmpl, role) in QUESTIONS.items():
            it = ask(b, tmpl, args.instruction)
            rec[q] = {"baseline": forward(it, role)[0],
                      "top": forward(it, role, head_set=ablation(heads, q))[0],
                      "random": [forward(it, role, head_set=ablation(rs, q))[0] for rs in rand_sets]}
        records.append(rec)
        if n and n % 20 == 0:
            print(f"  {n}/{len(ev)} items, {time.time() - t1:.0f}s", flush=True)

    def summary(q):
        base = [r[q]["baseline"] for r in records]
        top = [r[q]["top"] for r in records]
        rnd = [sum(r[q]["random"]) / len(r[q]["random"]) for r in records]
        acc = lambda xs: sum(x > 0 for x in xs) / len(xs)
        rnd_acc = sum(sum(x > 0 for x in r[q]["random"]) / len(r[q]["random"]) for r in records) / len(records)
        mb = sum(base) / len(base)
        return {"mean_margin": {"baseline": mb, "top": sum(top) / len(top), "random": sum(rnd) / len(rnd)},
                "margin_kept_top": (sum(top) / len(top)) / mb if abs(mb) > 1e-6 else None,
                "margin_kept_random": (sum(rnd) / len(rnd)) / mb if abs(mb) > 1e-6 else None,
                "correct_share": {"baseline": acc(base), "top": acc(top), "random": rnd_acc}, "n": len(records)}

    report = {
        "experiment": "OTR-19 head knockout", "version": OTR19_VERSION, "status": split_status(args.split),
        "split": args.split, "model": args.model, "rank_from": args.rank_from.name, "frozen_heads": frozen,
        "random_head_sets": [[f"{li}.{h}" for li, h in rs] for rs in rand_sets], "k": len(heads),
        "questions": {q: t for q, (t, _) in QUESTIONS.items()}, "instruction": args.instruction,
        "chat_template": args.chat_template, "chat_template_kwargs": chat_kwargs, "constructions": cons,
        "n_ref": len(ref), "n_eval": len(ev), "n_families": len({r["family_id"] for r in records}),
        "summary": {q: summary(q) for q in QUESTIONS}, "records": records,
        "ref_seconds": round(ref_seconds, 1), "eval_seconds": round(time.time() - t1, 1),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"otr19_{args.model.replace('/', '__')}_{args.split}_{time.strftime('%Y%m%dT%H%M%S')}.json"
    out.write_text(json.dumps(report))
    print(f"Wrote {out}")
    for q in QUESTIONS:
        s = report["summary"][q]
        print(f"[{q}] correct share base {s['correct_share']['baseline']:.2f} | top {s['correct_share']['top']:.2f} | "
              f"random {s['correct_share']['random']:.2f} ; margin kept top {s['margin_kept_top']} random "
              f"{s['margin_kept_random']}")


if __name__ == "__main__":
    main()
