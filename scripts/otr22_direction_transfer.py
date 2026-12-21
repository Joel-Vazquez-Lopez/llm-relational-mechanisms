#!/usr/bin/env python
"""OTR-22: does the OTR-17 role direction transfer across construction families?

Identical to scripts/otr17_role_direction.py (v1.0.0) except: directions are fitted only on states from
--fit-constructions and evaluated only on prompts from --eval-constructions (families stay disjoint as in
OTR-17). Fitting on {active, passive} or on {object_cleft, by_cleft} keeps role separable from order
(function is collinear with order within each pair, so only the role direction is interpreted).
1.1.0 adds equal-magnitude controls eqnorm_random_k1_<d>: each name is moved by the same distance as in
swap_role_k1 (per item, the norm of the role-swap displacement), but along a random unit direction.
Preregistration: docs/order_to_role/FREEZE_TEST3.md.

Original OTR-17 description follows.

OTR-17: is the role code on the names a linear direction that the answer uses? (exploratory, dev)

OTR-03 showed that a name's whole residual state carries its thematic role (role > order, function) and
OTR-08/10 that role can be read off linearly. Neither shows HOW it is stored: one direction, a small
subspace, or something spread out or tied to the name's identity. OTR-11 steered states after the names
(no effect); this experiment edits the name states themselves.

Design (core materials, four main constructions, ordinary questions, both question roles):

  capture   residual state at both name tokens (last sub-token), at each layer in --layers. A name's state
            does not depend on the question, which comes later, so each sentence is captured once.
  fit       on half the name-pair families (seeded): per layer, OLS of the state on
            [1, role, order, function, name identity], where role/order/function are the name's labels
            (+-1/2). Across the four constructions the three labels form a full 2x2x2 design, so the role
            coefficient vector r is separated from order (o) and function (f). Role subspaces of rank k:
            top-k right singular vectors of the per-verb role contrasts (residuals after name, order and
            function), with r prepended, orthonormalised.
  readout   on the other half: sign of (state - fitted midpoint) . r against the name's role, overall and
            in the four cells where role and order disagree.
  edit      at ONE layer, at both name positions of the held-out prompts:
              swap_P    exchange the two names' components in subspace P, keep everything else:
                        h1 += P P^T (h2 - h1),  h2 += P P^T (h1 - h2)
              remove_P  set both names' components in P to the fit mean
              reference replace both name states by the same names' states in the role-swapped partner
                        sentence (active <-> passive, object cleft <-> by-cleft, same name order: the same
                        person has the same position and grammatical function but the other role)
            P = role (k = 1, 2, 4, 8), order, function, random (k = 1, several draws; k = 8, one draw).
  outcome   ld = logit(answer) - logit(distractor) at the answer position (first answer token, bare-name
            prompt). delta = ld_edit - ld_unedited (negative = toward the other name); flip = the edit makes
            the model prefer the other name; share = mean delta / mean reference delta. Family bootstrap
            (2,000 resamples, seed 2026) over held-out families. Only prompts answered correctly unedited.

Predictions if role is stored as a direction the answer reads: swap_role(k=1) moves the answer toward the
other name and recovers a large share of the reference; remove_role pushes toward chance; order, function
and random swaps do much less. If role is spread out or bound to identity, swap_role(k=1) does little and
the share grows only slowly with k.

    python scripts/otr17_role_direction.py --model google/gemma-4-31B-it --chat-template \\
        --instruction "Reply with one name only." --layers 28,12,21,36,45
"""

from __future__ import annotations

import argparse
import hashlib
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
from relational_lab.experiments.splits import status as split_status  # noqa: E402

OTR17_VERSION = "1.0.0"
OTR22_VERSION = "1.1.0"
PARTNER = {"active": "passive", "passive": "active", "object_cleft": "by_cleft", "by_cleft": "object_cleft"}
SLOTS = ("first_name", "second_name")
N_BOOT, BOOT_SEED = 2000, 2026


# ----------------------------------------------------------------------------- linear algebra (numpy, testable)
def orthonormal(vectors, tol=1e-8):
    """Gram-Schmidt on the rows of ``vectors`` (in order); drops near-dependent rows. Returns [k, D]."""
    out = []
    for v in np.asarray(vectors, float):
        w = v - sum((v @ u) * u for u in out) if out else v.copy()
        n = np.linalg.norm(w)
        if n > tol * max(1.0, np.linalg.norm(v)):
            out.append(w / n)
    return np.array(out)


def swap_in_subspace(h1, h2, P):
    """Exchange the components of h1 and h2 in span(P) (P: [k, D] orthonormal rows); the rest is kept."""
    d = (h2 - h1) @ P.T @ P
    return h1 + d, h2 - d


def remove_in_subspace(h, P, mean_coords):
    """Set h's coordinates in span(P) to ``mean_coords`` ([k])."""
    return h - (h @ P.T - mean_coords) @ P


def design(rows, names):
    """Rows (role, order, function, name) -> design matrix [1, role, order, function, name dummies]."""
    idx = {n: i for i, n in enumerate(names[1:])}
    Z = np.zeros((len(rows), 4 + len(idx)))
    for i, (role, order, func, name) in enumerate(rows):
        Z[i, :4] = (1.0, role - 0.5, order - 0.5, func - 0.5)
        if name in idx:
            Z[i, 4 + idx[name]] = 1.0
    return Z


def fit_directions(X, rows, lemmas, names, k_max=8):
    """X: [n, D] name states; rows: (role, order, function, name) per state; lemmas: verb per state.
    Returns r, o, f (raw coefficient vectors), the role subspace basis [<=k_max, D], residuals' fitted
    midpoint along r, and the mean coordinates of the fit states in each basis."""
    Z = design(rows, names)
    B, *_ = np.linalg.lstsq(Z, X, rcond=None)
    r, o, f = B[1], B[2], B[3]
    # residual after name, order and function (not role), then per-verb role contrasts
    Zno = Z.copy()
    Zno[:, 1] = 0
    R = X - Zno @ B
    role = np.array([x[0] for x in rows])
    contrasts = []
    for lem in sorted(set(lemmas)):
        m = np.array([l == lem for l in lemmas])
        if (m & (role == 1)).any() and (m & (role == 0)).any():
            contrasts.append(R[m & (role == 1)].mean(0) - R[m & (role == 0)].mean(0))
    C = np.array(contrasts)
    _, _, Vt = np.linalg.svd(C, full_matrices=False)
    basis = orthonormal(np.vstack([r[None, :], Vt]))[:k_max]
    return dict(r=r, o=o, f=f, role_basis=basis)


def readout(X, rows, r, X_fit, rows_fit):
    """Sign of projection on r (midpoint from the fit states) against the role label."""
    u = r / np.linalg.norm(r)
    pf = X_fit @ u
    rf = np.array([x[0] for x in rows_fit])
    mid = 0.5 * (pf[rf == 1].mean() + pf[rf == 0].mean())
    p = X @ u - mid
    role = np.array([x[0] for x in rows])
    order = np.array([x[1] for x in rows])
    ok = (p > 0) == (role == 1)
    disagree = role != order
    return {"accuracy": float(ok.mean()), "accuracy_role_ne_order": float(ok[disagree].mean()),
            "n": int(len(ok)), "n_role_ne_order": int(disagree.sum())}


def boot_summary(by_family_delta, by_family_ref, by_family_flip, seed=BOOT_SEED, n=N_BOOT):
    """Family bootstrap of mean delta, share (= mean delta / mean reference delta) and flip rate."""
    fams = sorted(by_family_delta)
    sd = np.array([sum(by_family_delta[f]) for f in fams])
    sr = np.array([sum(by_family_ref[f]) for f in fams])
    sf = np.array([sum(by_family_flip[f]) for f in fams])
    nn = np.array([len(by_family_delta[f]) for f in fams], float)
    rng = np.random.default_rng(seed)
    c = rng.multinomial(len(fams), np.full(len(fams), 1 / len(fams)), size=n)
    md, mr, mf = (c @ sd) / (c @ nn), (c @ sr) / (c @ nn), (c @ sf) / (c @ nn)
    with np.errstate(divide="ignore", invalid="ignore"):
        sh = md / mr
    def ci(a):
        a = a[np.isfinite(a)]
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if len(a) else [None, None]
    D, Rf = sd.sum() / nn.sum(), sr.sum() / nn.sum()
    return {"delta": float(D), "delta_ci95": ci(md), "share_of_reference": float(D / Rf) if abs(Rf) > 1e-9 else None,
            "share_ci95": ci(sh), "flip_rate": float(sf.sum() / nn.sum()), "flip_ci95": ci(mf),
            "n": int(nn.sum()), "n_families": len(fams)}


# ----------------------------------------------------------------------------- main
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--layers", required=True, metavar="L1,L2,...", help="first = the frozen role layer")
    p.add_argument("--instruction", default="Reply with one name only.")
    p.add_argument("--k", default="1,2,4,8", help="role-subspace ranks to swap")
    p.add_argument("--n-random", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--chat-template", action="store_true")
    p.add_argument("--no-thinking", action="store_true")
    p.add_argument("--assistant-prefix", default="")
    p.add_argument("--template-kwarg", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--device-map", default=None,
                   help="'auto': split the model over all visible GPUs (70B-class models on 2 x H100)")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--split", default="dev", choices=SPLITS, help="test0..test3 only after a freeze")
    p.add_argument("--max-sentences", type=int, default=0, help="debug: cap the number of sentences")
    p.add_argument("--fit-constructions", required=True, help="comma list, e.g. active,passive")
    p.add_argument("--eval-constructions", required=True, help="comma list, e.g. object_cleft,by_cleft")
    p.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = p.parse_args(argv)

    from relational_lab.instrumentation import chat as _chat
    chat_kwargs = _chat.configure(no_thinking=args.no_thinking, template_kwargs=args.template_kwarg,
                                  assistant_prefix=args.assistant_prefix)
    import torch
    import transformers

    from relational_lab.experiments import order_role_stimuli as ors
    from relational_lab.instrumentation.hf_scoring import load_for_run, load_tokenizer
    from relational_lab.instrumentation.patching import (_hidden, _replace_hidden, answer_token, decoder_layers,
                                                         encode_batch, token_index)

    tok = load_tokenizer(args.model)
    model, device = load_for_run(args.model, dtype=getattr(torch, args.dtype), device_map=args.device_map)
    blocks = decoder_layers(model)
    L = len(blocks)
    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    if not layers or min(layers) < 0 or max(layers) >= L or len(set(layers)) != len(layers):
        raise SystemExit(f"--layers must be distinct values in 0..{L - 1}")
    ks = sorted({int(x) for x in args.k.split(",")})
    lead = not args.chat_template
    emb_dev = model.get_input_embeddings().weight.device

    # ---- materials: one prompt per (sentence, question role); sentences keyed without the question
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
        for f in fams0:  # whole families, so every partner sentence stays in
            keep_f.add(f)
            if sum(by_key[k]["agent"].family_id in keep_f for k in keys) >= args.max_sentences:
                break
        keys = [k for k in keys if by_key[k]["agent"].family_id in keep_f]
    # Role-swapped partner of each sentence: the other person is the agent, in the partner construction,
    # so the same name order (active <-> passive, object cleft <-> by-cleft). The generator has one role
    # assignment per verb, so partners are built here; they are only captured, never asked.
    partner, cap_item = {}, {k: by_key[k]["agent"] for k in keys}
    for k in keys:
        a, pt, lem, c = k
        it = by_key[k]["agent"]
        pk = (pt, a, lem, PARTNER[c])
        if pk not in cap_item:
            cap_item[pk] = ors.build_item(pt, a, lem, it.verb, PARTNER[c], "agent", "active",
                                          family_id=it.family_id, split=it.split, test_set=it.test_set)
        q = cap_item[pk]
        assert [n.name for n in q.names] == [n.name for n in it.names], (k, pk)
        assert [n.is_agent for n in q.names] == [not n.is_agent for n in it.names], (k, pk)
        assert [(n.is_first, n.is_subject) for n in q.names] == [(n.is_first, n.is_subject) for n in it.names]
        partner[k] = pk
    cap_keys = keys + sorted(set(cap_item) - set(keys))
    fams = sorted({by_key[k]["agent"].family_id for k in keys})
    rng = random.Random(f"{args.seed}:otr17")
    shuffled = fams[:]
    rng.shuffle(shuffled)
    fit_fams = set(shuffled[: len(shuffled) // 2])
    is_fit = {k: by_key[k]["agent"].family_id in fit_fams for k in keys}

    def with_instr(it):
        if not args.instruction:
            return it.prompt
        return it.prompt.replace("\nAnswer:", f"\n{args.instruction}\nAnswer:")

    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    # ---- capture name states (sentence states do not depend on the question)
    states = {}
    t0 = time.time()
    for s in range(0, len(cap_keys), args.batch_size):
        bk = cap_keys[s:s + args.batch_size]
        its = [cap_item[k] for k in bk]
        ids, mask, lens, offs = encode_batch(tok, [with_instr(i) for i in its], pad, args.chat_template)
        pos = [[token_index(offs[r], *its[r].span(sl)) for sl in SLOTS] for r in range(len(its))]
        grab, hs = {}, []
        for li in layers:
            def hook(_m, _i, out, li=li):
                h = _hidden(out)
                rows = torch.arange(len(pos), device=h.device)
                grab[li] = torch.stack([h[rows, torch.tensor([q[j] for q in pos], device=h.device)]
                                        for j in range(2)], 1).float().cpu().numpy()
            hs.append(blocks[li].register_forward_hook(hook))
        try:
            with torch.no_grad():
                model(input_ids=ids.to(emb_dev), attention_mask=mask.to(emb_dev))
        finally:
            for h in hs:
                h.remove()
        for li in layers:
            if li not in states:
                states[li] = np.zeros((len(cap_keys), 2, grab[li].shape[-1]), np.float32)
            states[li][s:s + len(bk)] = grab[li]
    t_capture = time.time() - t0
    kidx = {k: i for i, k in enumerate(cap_keys)}

    def labels(k, j):
        tokn = by_key[k]["agent"].names[j]
        return (int(tokn.is_agent), int(tokn.is_first), int(tokn.is_subject), tokn.name)

    fit_c = [c.strip() for c in args.fit_constructions.split(",") if c.strip()]
    ev_c = [c.strip() for c in args.eval_constructions.split(",") if c.strip()]
    for c in fit_c + ev_c:
        if c not in ors.MAIN_CONSTRUCTIONS:
            raise SystemExit(f"unknown construction {c}")
    if set(fit_c) & set(ev_c):
        raise SystemExit("fit and eval constructions must be disjoint")
    fit_keys = [k for k in keys if is_fit[k] and k[3] in fit_c]
    ev_keys = [k for k in keys if not is_fit[k] and k[3] in ev_c]

    def stack(li, ks_):
        X = np.concatenate([states[li][[kidx[k] for k in ks_], j] for j in range(2)])
        rows = [labels(k, j) for j in range(2) for k in ks_]
        lem = [k[2] for j in range(2) for k in ks_]
        return X, rows, lem

    # ---- eval prompts: both question roles of held-out sentences
    ev_items = [(k, by_key[k][role]) for k in ev_keys for role in ("agent", "patient") if role in by_key[k]]
    ev_items = [(k, it) for k, it in ev_items
                if answer_token(tok, it.answer, lead) != answer_token(tok, it.distractor, lead)]

    results = {}
    rs = np.random.default_rng(args.seed)
    for li in layers:
        Xf, rf, lf = stack(li, fit_keys)
        Xe, re_, _ = stack(li, ev_keys)
        D = Xf.shape[1]
        dirs = fit_directions(Xf, rf, lf, list(ors.NAMES), k_max=max(ks))
        unit = lambda v: (v / np.linalg.norm(v))[None, :]  # noqa: E731
        subspaces = {f"role_k{k}": dirs["role_basis"][:k] for k in ks if k <= len(dirs["role_basis"])}
        subspaces["order"] = unit(dirs["o"])
        subspaces["function"] = unit(dirs["f"])
        for d in range(args.n_random):
            subspaces[f"random_k1_{d}"] = orthonormal(rs.standard_normal((1, D)))
        subspaces[f"random_k{max(ks)}"] = orthonormal(rs.standard_normal((max(ks), D)))
        means = {n: (Xf @ P.T).mean(0) for n, P in subspaces.items()}
        # equal-magnitude controls (1.1.0): move each name by the same distance as the role swap
        # (per item, ||d_role||), but along a random unit direction
        eq_dirs = {f"eqnorm_random_k1_{d}": orthonormal(rs.standard_normal((1, D)))[0] for d in range(args.n_random)}
        edits = (["reference"] + [f"swap_{n}" for n in subspaces] + ["remove_role_k1", "remove_order", "remove_random_k1_0"]
                 + list(eq_dirs))
        u = {n: unit(v)[0] for n, v in (("role", dirs["r"]), ("order", dirs["o"]), ("function", dirs["f"]))}
        cos = {f"{a}_{b}": float(u[a] @ u[b]) for a, b in (("role", "order"), ("role", "function"), ("order", "function"))}
        tP = {}

        def tens(name, h):
            key = (name, str(h.device), h.dtype)
            if key not in tP:
                tP[key] = (torch.tensor(subspaces[name], dtype=torch.float32, device=h.device),
                           torch.tensor(means[name], dtype=torch.float32, device=h.device))
            return tP[key]

        recs = []
        for s in range(0, len(ev_items), args.batch_size):
            batch = ev_items[s:s + args.batch_size]
            ids, mask, lens, offs = encode_batch(tok, [with_instr(it) for _, it in batch], pad, args.chat_template)
            pos = [[token_index(offs[r], *it.span(sl)) for sl in SLOTS] for r, (_, it) in enumerate(batch)]
            ans = [(answer_token(tok, it.answer, lead), answer_token(tok, it.distractor, lead)) for _, it in batch]
            ref_vecs = np.stack([states[li][kidx[partner[k]]] for k, _ in batch])  # [B, 2, D]

            def run(edit):
                def hook(_m, _i, out):
                    h = _hidden(out).clone()
                    rows = torch.arange(len(pos), device=h.device)
                    p1 = torch.tensor([q[0] for q in pos], device=h.device)
                    p2 = torch.tensor([q[1] for q in pos], device=h.device)
                    h1, h2 = h[rows, p1].float(), h[rows, p2].float()
                    if edit == "reference":
                        rv = torch.tensor(ref_vecs, device=h.device)
                        n1, n2 = rv[:, 0], rv[:, 1]
                    elif edit.startswith("eqnorm_"):
                        P, _ = tens("role_k1", h)
                        dn = ((h2 - h1) @ P.T @ P).norm(dim=1, keepdim=True)  # role-swap distance per item
                        key = (edit, str(h.device))
                        if key not in tP:
                            tP[key] = torch.tensor(eq_dirs[edit], dtype=torch.float32, device=h.device)
                        d = dn * tP[key][None, :]
                        n1, n2 = h1 + d, h2 - d
                    elif edit.startswith("swap_"):
                        P, _ = tens(edit[5:], h)
                        d = (h2 - h1) @ P.T @ P
                        n1, n2 = h1 + d, h2 - d
                    else:
                        P, m = tens(edit[7:], h)
                        n1, n2 = h1 - (h1 @ P.T - m) @ P, h2 - (h2 @ P.T - m) @ P
                    h[rows, p1], h[rows, p2] = n1.to(h.dtype), n2.to(h.dtype)
                    return _replace_hidden(out, h)
                hd = blocks[li].register_forward_hook(hook) if edit else None
                try:
                    with torch.no_grad():
                        lg = model(input_ids=ids.to(emb_dev), attention_mask=mask.to(emb_dev)).logits
                finally:
                    if hd:
                        hd.remove()
                return [float(lg[r, lens[r] - 1, a] - lg[r, lens[r] - 1, b]) for r, (a, b) in enumerate(ans)]

            base = run(None)
            out = {e: run(e) for e in edits}
            for r, (k, it) in enumerate(batch):
                recs.append({"item_id": it.item_id, "family_id": it.family_id, "construction": it.construction,
                             "role_asked": it.role_asked, "ld": base[r], **{e: out[e][r] for e in edits}})
        ok = [x for x in recs if x["ld"] > 0]
        summ = {}
        for e in edits:
            dd, rr, ff = defaultdict(list), defaultdict(list), defaultdict(list)
            for x in ok:
                dd[x["family_id"]].append(x[e] - x["ld"])
                rr[x["family_id"]].append(x["reference"] - x["ld"])
                ff[x["family_id"]].append(float(x[e] < 0))
            summ[e] = boot_summary(dd, rr, ff) if ok else None
        results[str(li)] = {
            "readout_role_direction": readout(Xe, re_, dirs["r"], Xf, rf),
            "readout_order_direction_vs_role": readout(Xe, re_, dirs["o"], Xf, rf),
            "cosines": cos, "norms": {n: float(np.linalg.norm(dirs[n])) for n in ("r", "o", "f")},
            "role_basis_rank": int(len(dirs["role_basis"])),
            "n_fit_states": int(len(Xf)), "n_eval_prompts": len(recs), "n_eval_correct": len(ok),
            "summary": summ, "items": recs,
        }
        s1 = summ.get("swap_role_k1") or {}
        print(f"layer {li}: readout {results[str(li)]['readout_role_direction']['accuracy']:.2f}  "
              f"ref delta {summ['reference']['delta'] if summ.get('reference') else float('nan'):+.2f}  "
              f"swap_role_k1 delta {s1.get('delta', float('nan')):+.2f} share {s1.get('share_of_reference')}",
              flush=True)

    slug = args.model.replace("/", "__")
    stamp = time.strftime("%Y%m%dT%H%M%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ftag = "-".join(fit_c) + "_to_" + "-".join(ev_c)
    out = args.out_dir / f"otr22_{slug}_{args.split}_{ftag}_{stamp}.json"
    out.write_text(json.dumps({
        "experiment": "OTR-22", "otr17_version": OTR17_VERSION, "otr22_version": OTR22_VERSION,
        "fit_constructions": fit_c, "eval_constructions": ev_c, "status": split_status(args.split),
        "model": args.model, "dtype": args.dtype, "device_map": args.device_map,
        "generator_version": ors.GENERATOR_VERSION, "split": args.split, "seed": args.seed,
        "chat_template": args.chat_template, "chat_template_kwargs": chat_kwargs, "instruction": args.instruction,
        "layers": layers, "role_layer": layers[0], "ks": ks, "n_random": args.n_random,
        "n_sentences": len(keys), "n_fit_families": len(fit_fams), "n_eval_families": len(fams) - len(fit_fams),
        "fit_families": sorted(fit_fams), "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
        "capture_seconds": round(t_capture, 1), "seconds": round(time.time() - t0, 1),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__},
        "results": results,
    }))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
