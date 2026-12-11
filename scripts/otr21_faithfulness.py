#!/usr/bin/env python
"""OTR-21: how much of the answer-position read-out do the frozen heads carry on their own? (exploratory)

OTR-19 removed the frozen top-20 heads (necessity). OTR-21 asks the converse, in the style of circuit
faithfulness: keep ONLY the frozen heads and mean-ablate every other head in a scope, at the answer
position, and measure how much of the full model's behaviour survives:

    faithfulness = (M(keep top) - M(none)) / (M(full) - M(none))

where M is the mean logit margin for the correct name, and "none" mean-ablates every head in the scope.
As a control, the same is done keeping k random heads from the scope instead of the frozen ones.
Two scopes are run in one pass:
    head_layers   all heads in the layers that contain a frozen head
    from_first    all heads from the first frozen-head layer to the last layer
Questions: working (agent), normal (agent), patient (patient), and failing ("Who was someone V-ed by?",
agent), so that the gap working - failing can also be measured under each condition.
Head means come from reference runs of the same question on development items (as OTR-19). Development
data: the items of family folds 0-2 give the means, folds 3-4 are evaluated. With --split testN,
the means still use development folds 0-2 (64 items per construction before folding), while evaluation
uses the requested split (32 items per construction by default). See FREEZE_TEST2.md for test2.

    python scripts/otr21_faithfulness.py --model google/gemma-4-31B-it --chat-template \\
        --rank-from results/otr09_google__gemma-4-31B-it_dev_20261118T164326.json
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

OTR21_VERSION = "1.0.0"
QUESTIONS = {  # name: (template, correct role)
    "working": ("Who was the {ing} done by?", "agent"),
    "normal": ("Who {past} someone?", "agent"),
    "patient": ("Who did someone {lemma}?", "patient"),
    "failing": ("Who was someone {past} by?", "agent"),
}
SCOPES = ("head_layers", "from_first")
N_BOOT, SEED_BOOT = 2000, 2026


def ask(it, template, instruction):
    """The same sentence with another question (as OTR-12/19)."""
    from relational_lab.experiments.question_templates import fill as fill_template
    q = fill_template(template, it.verb, it.lemma)
    prompt = it.prompt.replace(f"\nQuestion: {it.question}\n", f"\nQuestion: {q}\n")
    assert prompt.count(q) == 1, prompt
    if instruction and f"\n{instruction}\nAnswer:" not in prompt:
        prompt = prompt.replace("\nAnswer:", f"\n{instruction}\nAnswer:")
    return dataclasses.replace(it, question=q, prompt=prompt)


def faith(base, none, keep):
    d = base - none
    return (keep - none) / d if abs(d) > 1e-6 else float("nan")


def summarise(records, n_boot=N_BOOT, seed=SEED_BOOT):
    """Faithfulness of the frozen heads and of the random sets, per scope and question, plus the gap
    working - failing; 95% intervals from a bootstrap over name-pair families."""
    import numpy as np
    fams = sorted({r["family_id"] for r in records})
    by_fam = defaultdict(list)
    for r in records:
        by_fam[r["family_id"]].append(r)
    rng = np.random.default_rng(seed)
    draws = [rng.choice(len(fams), len(fams)) for _ in range(n_boot)]

    def value(recs, scope, q, cond):
        def m(r):
            if q == "gap":
                return {c: _val(r["working"], scope, c) - _val(r["failing"], scope, c) for c in ("base", "none", cond)}
            return {c: _val(r[q], scope, c) for c in ("base", "none", cond)}
        ms = [m(r) for r in recs]
        mean = {c: sum(x[c] for x in ms) / len(ms) for c in ms[0]}
        return faith(mean["base"], mean["none"], mean[cond]), mean

    out = {}
    for scope in SCOPES:
        out[scope] = {}
        for q in list(QUESTIONS) + ["gap"]:
            if q == "failing":
                continue  # the failing margin is small and often negative: reported through the gap
            row = {}
            for cond in ("top", "random"):
                est, mean = value(records, scope, q, cond)
                boots = []
                for d in draws:
                    recs = [r for i in d for r in by_fam[fams[i]]]
                    boots.append(value(recs, scope, q, cond)[0])
                b = np.array(boots, float)
                b = b[~np.isnan(b)]
                row[cond] = {"faithfulness": est, "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
                             if len(b) else [float("nan")] * 2, "mean_margin": mean}
            out[scope][q] = row
    return out


def _val(rq, scope, cond):
    if cond == "base":
        return rq["baseline"]
    if cond == "random":
        xs = rq[scope]["keep_random"]
        return sum(xs) / len(xs)
    return rq[scope]["keep_top" if cond == "top" else cond]


def select_items(make_pairs, answer_token, tok, args, cons, lead):
    """Keep the original dev folds and sampling unchanged; never estimate means on test items."""
    ref_n_per = args.n_per if args.split == "dev" else 64
    trip = make_pairs(args.seed, QUESTIONS["failing"][0], QUESTIONS["working"][0], args.instruction, cons,
                      ref_n_per, split="dev")
    dev = [b for b, _, _ in trip if answer_token(tok, b.agent, lead) != answer_token(tok, b.patient, lead)]
    fams = sorted({b.family_id for b in dev})
    fold = {b.item_id: fams.index(b.family_id) % 5 for b in dev}
    ref = [b for b in dev if fold[b.item_id] < 3]
    if args.split == "dev":
        ev = [b for b in dev if fold[b.item_id] >= 3]
    else:
        trip = make_pairs(args.seed, QUESTIONS["failing"][0], QUESTIONS["working"][0], args.instruction,
                          cons, args.n_per, split=args.split)
        ev = [b for b, _, _ in trip if answer_token(tok, b.agent, lead) != answer_token(tok, b.patient, lead)]
    return ref, ev


def main(argv=None):
    from relational_lab.experiments.splits import SPLITS
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--rank-from", type=Path, required=True, help="frozen dev OTR-09 file; its head_scan.top20 are the heads")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--n-random", type=int, default=5)
    p.add_argument("--instruction", default="Reply with one name only.")
    p.add_argument("--constructions", default="active,object_cleft,passive,by_cleft")
    p.add_argument("--split", choices=SPLITS, default="dev")
    p.add_argument("--n-per", type=int, default=None,
                   help="items per construction: dev defaults to 64 before folding; test splits to 32")
    p.add_argument("--chat-template", action="store_true")
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--assistant-prefix", default="")
    p.add_argument("--template-kwarg", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device-map", default=None, help="'auto' for 70B-class models on 2 x H100")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--n-boot", type=int, default=N_BOOT)
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = p.parse_args(argv)
    if args.n_per is None:
        args.n_per = 64 if args.split == "dev" else 32

    import otr09_answer_patching as o9
    from relational_lab.experiments.splits import status as split_status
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
    scope_layers = {"head_layers": head_layers,
                    "from_first": sorted(li for li in attn if li >= head_layers[0])}
    all_layers = sorted(set(scope_layers["head_layers"]) | set(scope_layers["from_first"]))
    top = set(heads)
    rng = random.Random(args.seed)
    rand_keep = {}
    for scope, ls in scope_layers.items():
        pool = [(li, h) for li in ls for h in range(attn[li][1]) if (li, h) not in top]
        rand_keep[scope] = [set(rng.sample(pool, len(heads))) for _ in range(args.n_random)]
    lead = not args.chat_template
    cons = [c.strip() for c in args.constructions.split(",")]

    ref, ev = select_items(o9.make_pairs, answer_token, tok, args, cons, lead)

    def forward(it, correct, keep=None, scope=None, capture=False):
        """keep: set of (layer, head) left intact; every other head in the scope's layers is replaced by
        its mean at the answer position. keep=None and scope=None: no intervention."""
        caps, hs = {}, []
        if capture:
            for li in all_layers:
                hs.append(attn[li][0].register_forward_pre_hook(
                    lambda m, a, li=li: caps.__setitem__(li, a[0][0, -1].detach().float().cpu().clone())))
        if scope is not None:
            for li in scope_layers[scope]:
                o, _nh, hd = attn[li]
                kept = sorted(h for (l2, h) in keep if l2 == li)

                def phook(_m, a, li=li, hd=hd, kept=kept):
                    x = a[0].clone()
                    orig = x[0, -1].clone()
                    x[0, -1] = means_q[li].to(x.device, x.dtype)
                    for h in kept:
                        x[0, -1, h * hd:(h + 1) * hd] = orig[h * hd:(h + 1) * hd]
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
    sums = {q: {} for q in QUESTIONS}
    for b in ref:
        for q, (tmpl, role) in QUESTIONS.items():
            _, caps = forward(ask(b, tmpl, args.instruction), role, capture=True)
            for li, v in caps.items():
                sums[q][li] = sums[q][li] + v if li in sums[q] else v
    means = {q: {li: v / len(ref) for li, v in s.items()} for q, s in sums.items()}
    ref_seconds = time.time() - t0

    records = []
    t1 = time.time()
    for n, b in enumerate(ev):
        rec = {"item_id": b.item_id, "family_id": b.family_id, "construction": b.construction,
               "agent": b.agent, "patient": b.patient}
        for q, (tmpl, role) in QUESTIONS.items():
            it = ask(b, tmpl, args.instruction)
            means_q = means[q]  # read by phook through the closure
            r = {"baseline": forward(it, role)[0]}
            for scope in SCOPES:
                r[scope] = {"none": forward(it, role, keep=set(), scope=scope)[0],
                            "keep_top": forward(it, role, keep=top, scope=scope)[0],
                            "keep_random": [forward(it, role, keep=ks, scope=scope)[0] for ks in rand_keep[scope]]}
            rec[q] = r
        records.append(rec)
        if n and n % 20 == 0:
            print(f"  {n}/{len(ev)} items, {time.time() - t1:.0f}s", flush=True)

    report = {
        "experiment": "OTR-21 head faithfulness", "version": OTR21_VERSION, "status": split_status(args.split),
        "split": args.split, "model": args.model, "rank_from": args.rank_from.name, "frozen_heads": frozen, "k": len(heads),
        "scopes": {s: ls for s, ls in scope_layers.items()},
        "scope_n_heads": {s: sum(attn[li][1] for li in ls) for s, ls in scope_layers.items()},
        "random_keep_sets": {s: [sorted(f"{li}.{h}" for li, h in ks) for ks in v] for s, v in rand_keep.items()},
        "questions": {q: t for q, (t, _) in QUESTIONS.items()}, "instruction": args.instruction,
        "chat_template": args.chat_template, "chat_template_kwargs": chat_kwargs, "constructions": cons,
        "n_ref": len(ref), "n_eval": len(ev), "n_families": len({r["family_id"] for r in records}),
        "summary": summarise(records, n_boot=args.n_boot), "records": records,
        "ref_seconds": round(ref_seconds, 1), "eval_seconds": round(time.time() - t1, 1),
    }
    if args.split != "dev":
        report.update(seed=args.seed, n_per=args.n_per, n_boot=args.n_boot, seed_boot=SEED_BOOT,
                      reference_split="dev", reference_n_per=64, reference_folds=[0, 1, 2])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"otr21_{args.model.replace('/', '__')}_{args.split}_{time.strftime('%Y%m%dT%H%M%S')}.json"
    out.write_text(json.dumps(report))
    print(f"Wrote {out}")
    for scope in SCOPES:
        for q, row in report["summary"][scope].items():
            print(f"[{scope} | {q}] faithfulness top {row['top']['faithfulness']:.2f} {row['top']['ci']} | "
                  f"random {row['random']['faithfulness']:.2f}")


if __name__ == "__main__":
    main()
