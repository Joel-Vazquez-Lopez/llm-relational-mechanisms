#!/usr/bin/env python
"""OTR-18: where do name states sit along the OTR-17 role and order directions? (exploratory, dev)

OTR-17 showed that swapping a rank-1 role direction between the two names moves the answer in passives
and clefts but barely in plain actives. This script records the geometry behind that: it re-captures
the name states at ONE layer (the frozen role layer), refits the OTR-17 directions on exactly the same
fitting families, and saves, for every name state,

  coordinates   p_role  = (h - m) . r_hat      r_hat = unit role coefficient, m = fit-state midpoint on r
                p_order = (h - m_o) . o_hat    o_hat = unit order coefficient
                p_func  = (h - m_f) . f_hat
                p_order_perp = coordinate on the part of o_hat orthogonal to r_hat (for 2-D plots)
  labels        role, order (first?), function (subject?), construction, slot, name, family, fit/eval

and, for every evaluation sentence (both names, both edits used in OTR-17),

  swap_role_k1  coordinate change at each name (= other name's coordinate minus its own) and the
                full-space edit norm (rank 1, so |change|)
  swap_order    the same along o_hat
  reference     full-space norm of the OTR-17 reference edit (replace the state by the same name's state
                in the role-swapped partner sentence) and that edit's own change along r_hat and o_hat

The directions are fitted with role/order labels, so separation of evaluation states along r_hat shows
generalisation to held-out name pairs, not independent evidence of a mechanism. r_hat and o_hat are not
orthogonal in general; their cosine is reported. Test sets 1-3 are never touched.

    python scripts/otr18_role_geometry.py --model google/gemma-4-31B-it --chat-template --layer 28
    python scripts/otr18_role_geometry.py --model google/gemma-4-31B-it --chat-template --layers 9,18,28,36,45
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from relational_lab.experiments.splits import SPLITS, in_split  # noqa: E402

OTR18_VERSION = "1.1.0"


def _otr17():
    spec = importlib.util.spec_from_file_location("otr17", ROOT / "scripts" / "otr17_role_direction.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


O17 = _otr17()
PARTNER, SLOTS = O17.PARTNER, O17.SLOTS


def unit(v):
    return v / np.linalg.norm(v)


def geometry(X_fit, rows_fit, lem_fit, names, k_max=1):
    """Fit OTR-17 directions on the fit states; return unit axes, midpoints and cosines."""
    d = O17.fit_directions(X_fit, rows_fit, lem_fit, names, k_max=k_max)
    r, o, f = unit(d["r"]), unit(d["o"]), unit(d["f"])
    role = np.array([x[0] for x in rows_fit])
    order = np.array([x[1] for x in rows_fit])
    func = np.array([x[2] for x in rows_fit])

    def mid(u, lab):
        p = X_fit @ u
        return 0.5 * (p[lab == 1].mean() + p[lab == 0].mean())

    o_perp = o - (o @ r) * r
    o_perp = o_perp / np.linalg.norm(o_perp)
    return {"r": r, "o": o, "f": f, "o_perp": o_perp,
            "m_r": mid(r, role), "m_o": mid(o, order), "m_f": mid(f, func), "m_op": mid(o_perp, order),
            "cos_role_order": float(r @ o), "cos_role_function": float(r @ f), "cos_order_function": float(o @ f)}


def coords(h, g):
    return {"p_role": float(h @ g["r"] - g["m_r"]), "p_order": float(h @ g["o"] - g["m_o"]),
            "p_func": float(h @ g["f"] - g["m_f"]), "p_order_perp": float(h @ g["o_perp"] - g["m_op"])}


def edit_record(h1, h2, p1, p2, g):
    """Coordinate changes and full-space norms for the two OTR-17 rank-1 swaps and the reference edit.
    h1, h2: the two names' states; p1, p2: the same names' states in the role-swapped partner sentence."""
    out = {}
    for j, (h, other, partner) in enumerate(((h1, h2, p1), (h2, h1, p2))):
        dr = float((other - h) @ g["r"])
        do = float((other - h) @ g["o"])
        ref = partner - h
        out[SLOTS[j]] = {"swap_role_k1_dcoord": dr, "swap_role_k1_norm": abs(dr),
                         "swap_order_dcoord": do, "swap_order_norm": abs(do),
                         "reference_norm": float(np.linalg.norm(ref)),
                         "reference_dcoord_role": float(ref @ g["r"]), "reference_dcoord_order": float(ref @ g["o"]),
                         "state_norm": float(np.linalg.norm(h))}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    g_ = p.add_mutually_exclusive_group(required=True)
    g_.add_argument("--layer", type=int, help="one layer (the frozen role layer); writes otr18_*.json")
    g_.add_argument("--layers", help="comma-separated layers (progression across depth); writes otr18ml_*.json")
    p.add_argument("--instruction", default="Reply with one name only.")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--chat-template", action="store_true")
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--assistant-prefix", default="")
    p.add_argument("--template-kwarg", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device-map", default=None)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--split", default="dev", choices=SPLITS)
    p.add_argument("--max-sentences", type=int, default=0, help="debug: cap the number of sentences")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = p.parse_args(argv)
    if args.split not in ("dev", "test0"):
        raise SystemExit("OTR-18 runs on dev (or test0 only after a freeze); test sets 1-3 stay unopened")

    from relational_lab.instrumentation import chat as _chat
    _chat.configure(no_thinking=args.no_thinking, template_kwargs=args.template_kwarg,
                    assistant_prefix=args.assistant_prefix)
    import torch
    import transformers

    from relational_lab.experiments import order_role_stimuli as ors
    from relational_lab.instrumentation.hf_scoring import load_for_run, load_tokenizer
    from relational_lab.instrumentation.patching import _hidden, decoder_layers, encode_batch, token_index

    tok = load_tokenizer(args.model)
    model, _device = load_for_run(args.model, dtype=getattr(torch, args.dtype), device_map=args.device_map)
    blocks = decoder_layers(model)
    layers = [args.layer] if args.layers is None else [int(x) for x in args.layers.split(",") if x.strip()]
    if not layers or min(layers) < 0 or max(layers) >= len(blocks) or len(set(layers)) != len(layers):
        raise SystemExit(f"layers must be distinct values in 0..{len(blocks) - 1}")
    emb_dev = model.get_input_embeddings().weight.device

    # ---- materials and fit/eval split: identical to OTR-17
    items = [i for i in ors.generate_items(seed=args.seed) if in_split(i, args.split)
             and i.construction in ors.MAIN_CONSTRUCTIONS and i.question_voice == "active"]
    skey = lambda i: (i.agent, i.patient, i.lemma, i.construction)  # noqa: E731
    by_key = defaultdict(dict)
    for it in items:
        by_key[skey(it)][it.role_asked] = it
    keys = sorted(by_key)
    if args.max_sentences:
        rng0 = random.Random(args.seed)
        fams0 = sorted({by_key[k]["agent"].family_id for k in keys})
        rng0.shuffle(fams0)
        keep_f = set()
        for f in fams0:
            keep_f.add(f)
            if sum(by_key[k]["agent"].family_id in keep_f for k in keys) >= args.max_sentences:
                break
        keys = [k for k in keys if by_key[k]["agent"].family_id in keep_f]
    partner, cap_item = {}, {k: by_key[k]["agent"] for k in keys}
    for k in keys:
        a, pt, lem, c = k
        it = by_key[k]["agent"]
        pk = (pt, a, lem, PARTNER[c])
        if pk not in cap_item:
            cap_item[pk] = ors.build_item(pt, a, lem, it.verb, PARTNER[c], "agent", "active",
                                          family_id=it.family_id, split=it.split, test_set=it.test_set)
        partner[k] = pk
    cap_keys = keys + sorted(set(cap_item) - set(keys))
    fams = sorted({by_key[k]["agent"].family_id for k in keys})
    rng = random.Random(f"{args.seed}:otr17")  # same seed string as OTR-17, so the same fitting families
    shuffled = fams[:]
    rng.shuffle(shuffled)
    fit_fams = set(shuffled[: len(shuffled) // 2])
    is_fit = {k: by_key[k]["agent"].family_id in fit_fams for k in keys}

    def with_instr(it):
        return it.prompt if not args.instruction else it.prompt.replace("\nAnswer:", f"\n{args.instruction}\nAnswer:")

    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    # ---- capture name states at the requested layer(s), one forward pass per batch
    states = {}  # layer -> [n_keys, 2, D], allocated from the first batch (Gemma 4 nests hidden_size)
    t0 = time.time()
    for s in range(0, len(cap_keys), args.batch_size):
        bk = cap_keys[s:s + args.batch_size]
        its = [cap_item[k] for k in bk]
        ids, mask, _lens, offs = encode_batch(tok, [with_instr(i) for i in its], pad, args.chat_template)
        pos = [[token_index(offs[r], *its[r].span(sl)) for sl in SLOTS] for r in range(len(its))]
        grab, hds = {}, []
        for li in layers:
            def hook(_m, _i, out, li=li):
                h = _hidden(out)
                rows = torch.arange(len(pos), device=h.device)
                grab[li] = torch.stack([h[rows, torch.tensor([q[j] for q in pos], device=h.device)]
                                        for j in range(2)], 1).float().cpu().numpy()
            hds.append(blocks[li].register_forward_hook(hook))
        try:
            with torch.no_grad():
                model(input_ids=ids.to(emb_dev), attention_mask=mask.to(emb_dev))
        finally:
            for hd in hds:
                hd.remove()
        for li in layers:
            if li not in states:
                states[li] = np.zeros((len(cap_keys), 2, grab[li].shape[-1]), np.float32)
            states[li][s:s + len(bk)] = grab[li]
    t_capture = time.time() - t0
    kidx = {k: i for i, k in enumerate(cap_keys)}

    def labels(k, j):
        t = by_key[k]["agent"].names[j]
        return (int(t.is_agent), int(t.is_first), int(t.is_subject), t.name)

    fit_keys = [k for k in keys if is_fit[k]]
    ev_keys = [k for k in keys if not is_fit[k]]

    def at_layer(st):
        Xf = np.concatenate([st[[kidx[k] for k in fit_keys], j] for j in range(2)])
        rf = [labels(k, j) for j in range(2) for k in fit_keys]
        lf = [k[2] for j in range(2) for k in fit_keys]
        g = geometry(Xf, rf, lf, list(ors.NAMES))
        Xe = np.concatenate([st[[kidx[k] for k in ev_keys], j] for j in range(2)])
        re_ = [labels(k, j) for j in range(2) for k in ev_keys]
        check = O17.readout(Xe, re_, g["r"], Xf, rf)  # must reproduce OTR-17's readout at this layer
        point_rows, edit_rows = [], []
        for k in keys:
            it = by_key[k]["agent"]
            for j in range(2):
                role, order, func, name = labels(k, j)
                point_rows.append({"family_id": it.family_id, "construction": k[3], "lemma": k[2], "slot": SLOTS[j],
                                   "name": name, "role": role, "order": order, "function": func,
                                   "set": "fit" if is_fit[k] else "eval", **coords(st[kidx[k], j], g)})
            if not is_fit[k]:
                h1, h2 = st[kidx[k], 0], st[kidx[k], 1]
                p1, p2 = st[kidx[partner[k]], 0], st[kidx[partner[k]], 1]
                edit_rows.append({"family_id": it.family_id, "construction": k[3], "lemma": k[2],
                                  **edit_record(h1, h2, p1, p2, g)})
        return {"cosines": {c: g[c] for c in ("cos_role_order", "cos_role_function", "cos_order_function")},
                "readout_check": check, "points": point_rows, "edits": edit_rows}

    by_layer = {li: at_layer(states[li]) for li in layers}

    try:
        sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except OSError:
        sha = None
    meta = {"experiment": "OTR-18 role geometry", "otr18_version": OTR18_VERSION, "status": "exploratory",
            "model": args.model, "dtype": args.dtype, "split": args.split, "seed": args.seed,
            "chat_template": args.chat_template, "instruction": args.instruction,
            "n_sentences": len(keys), "n_fit_families": len(fit_fams), "n_eval_families": len(fams) - len(fit_fams),
            "fit_families": sorted(fit_fams), "n_layers": len(blocks),
            "coordinate_definition": "p_x = h . x_hat - midpoint of the fit states' class means along x_hat; "
                                     "p_order_perp uses the part of o_hat orthogonal to r_hat; axes refitted per layer",
            "capture_seconds": round(t_capture, 1), "script_sha256": sha,
            "versions": {"python": platform.python_version(), "torch": torch.__version__,
                         "transformers": transformers.__version__}}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    slug = args.model.replace("/", "__")
    if args.layers is None:  # single-layer format, unchanged from 1.0.x
        out = {**meta, "layer": args.layer, **by_layer[args.layer]}
        path = args.out_dir / f"otr18_{slug}_{args.split}_{stamp}.json"
    else:
        out = {**meta, "layers": layers, "by_layer": {str(li): v for li, v in by_layer.items()}}
        path = args.out_dir / f"otr18ml_{slug}_{args.split}_{stamp}.json"
    path.write_text(json.dumps(out))
    ro = ", ".join(f"L{li} {by_layer[li]['readout_check']['accuracy_role_ne_order']:.3f}" for li in layers)
    print(f"wrote {path}  (capture {t_capture:.0f}s; readout role!=order: {ro})")


if __name__ == "__main__":
    main()
