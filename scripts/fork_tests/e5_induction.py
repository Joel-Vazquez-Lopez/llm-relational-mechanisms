"""E5 (EXPERIMENTS_PLAN.md, third round): induction-head formation on real text, pilot and fork test.

  train:  python e5_induction.py --seed S --end 8000 --out runs/e5/pilot/sS
  fork:   python e5_induction.py --seed S --end F --out runs/e5/fork/sS/parent          (saves state at F)
          python e5_induction.py --seed S --resume runs/e5/fork/sS/parent/state.pt --data-seed D \
                                 --end CAP --out runs/e5/fork/sS/cK --stop-on-exit
Writes eval.jsonl (step, copy_acc, loss) and log lines. Byte-level, no tokenizer.
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.environ.get('E5_CORPUS', os.path.join(HERE, 'data', 'TinyStories-valid.txt'))
CTX, D, H, BS, LR, WARM, EVERY, EXIT = 256, 128, 4, 32, 1e-3, 200, 100, 0.80
DATA = os.environ.get('E5_DATA', 'text'); TOK = os.environ.get('E5_TOK', 'byte'); V = 4096 if TOK == 'word' else 256
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


class Attn(nn.Module):
    def __init__(s):
        super().__init__(); s.qkv = nn.Linear(D, 3 * D, bias=False); s.o = nn.Linear(D, D, bias=False)
    def forward(s, x):
        B, T, _ = x.shape
        q, k, v = s.qkv(x).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return s.o(y.transpose(1, 2).reshape(B, T, D))


class Net(nn.Module):  # attention-only, 2 layers (Olsson et al. 2022 setting)
    def __init__(s):
        super().__init__(); s.emb = nn.Embedding(V, D); s.pos = nn.Embedding(CTX, D)
        s.ln = nn.ModuleList([nn.LayerNorm(D) for _ in range(2)]); s.att = nn.ModuleList([Attn() for _ in range(2)])
        s.lnf = nn.LayerNorm(D); s.out = nn.Linear(D, V, bias=False)
    def forward(s, x):
        h = s.emb(x) + s.pos(torch.arange(x.shape[1], device=x.device))
        for ln, a in zip(s.ln, s.att): h = h + a(ln(h))
        return s.out(s.lnf(h))


def load_corpus():
    if TOK == 'word':
        import re, collections
        toks = re.findall(r"\w+|[^\w\s]", open(CORPUS, encoding='utf-8', errors='ignore').read())
        top = [w for w, _ in collections.Counter(toks).most_common(V - 1)]; ix = {w: i + 1 for i, w in enumerate(top)}
        b = np.array([ix.get(w, 0) for w in toks], dtype=np.int16)
        cut = int(len(b) * 0.95); return b[:cut], b[cut:]
    b = np.frombuffer(open(CORPUS, 'rb').read(), dtype=np.uint8)
    cut = int(len(b) * 0.95); return b[:cut], b[cut:]  # last 5% held out for loss


E10_DATA = os.environ.get('E10_DATA', '')  # E10: training distribution after the fork (default: E6's)


def synth_batch(r, n):  # E6: random letters, random period 16..119, repeated to fill the context
    if E10_DATA == 'short': lo, hi = 16, 41    # D1: more induction signal
    elif E10_DATA == 'long': lo, hi = 80, 120  # D2: less induction signal
    elif E10_DATA in ('', 'probe', 'twocopy', 'twocopyhalf'): lo, hi = 16, 120
    else: raise SystemExit(f'unknown E10_DATA {E10_DATA}')
    rows = [np.resize(r.integers(97, 123, r.integers(lo, hi)), CTX + 1) for _ in range(n)]
    if E10_DATA == 'probe':  # D3: half of each batch in the probe-like regime (period 48)
        rows[: n // 2] = [np.resize(r.integers(97, 123, 48), CTX + 1) for _ in range(n // 2)]
    if E10_DATA in ('twocopy', 'twocopyhalf'):  # E10b: the probe's structure (string, then once more), lengths != 40..56
        k = n if E10_DATA == 'twocopy' else n // 2
        for j in range(k):
            L = int(r.choice(np.r_[16:40, 57:120])); s_ = r.integers(97, 123, L)
            rows[j] = np.concatenate([s_, s_, r.integers(97, 123, CTX + 1 - 2 * L)])
    return torch.tensor(np.stack(rows), dtype=torch.long, device=dev)


def probes(n=256, L=48):
    if TOK == 'word':  # random words from ids 100..2099 (common but not function words), repeated
        r = np.random.default_rng(12345); s = r.integers(100, 2100, (n, L // 2))
        return torch.tensor(np.concatenate([s, s], 1), dtype=torch.long)
    r = np.random.default_rng(12345); letters = np.frombuffer(b'abcdefghijklmnopqrstuvwxyz', np.uint8)
    s = letters[r.integers(0, 26, (n, L))]; return torch.tensor(np.concatenate([s, s], 1), dtype=torch.long)


@torch.no_grad()
def evaluate(m, P, held):
    m.eval(); lg = m(P.to(dev)); L = P.shape[1] // 2
    acc = (lg[:, L - 1:-1].argmax(-1) == P[:, L:].to(dev)).float().mean().item()
    if DATA == 'synth': x = synth_batch(np.random.default_rng(7), 64)
    else:
        r = np.random.default_rng(7); i = r.integers(0, len(held) - CTX - 1, 64)
        x = torch.tensor(np.stack([held[j:j + CTX + 1] for j in i]), dtype=torch.long, device=dev)
    loss = F.cross_entropy(m(x[:, :-1]).reshape(-1, V), x[:, 1:].reshape(-1)).item()
    m.train(); return acc, loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--data-seed', type=int)
    ap.add_argument('--end', type=int, required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--resume'); ap.add_argument('--stop-on-exit', action='store_true')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    tr, held = (None, None) if DATA == 'synth' else load_corpus(); P = probes()
    torch.manual_seed(a.seed); m = Net().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01, betas=(0.9, 0.98))
    sched = lambda s: min(1.0, (s + 1) / WARM)
    step, ds = 0, a.seed if a.data_seed is None else a.data_seed
    if a.resume:
        st = torch.load(a.resume, map_location=dev, weights_only=False)
        m.load_state_dict(st['model']); opt.load_state_dict(st['opt']); step = st['step']
        if a.data_seed is None: ds = st['data_seed']
    F0, INT = step, os.environ.get('E7_INT', '')  # E7 part B: one intervention at the fork (default: none)
    if INT == 'optreset':
        opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.01, betas=(0.9, 0.98))
        sched = lambda s: min(1.0, (s - F0 + 1) / WARM)
    elif INT == 'noise':
        g = torch.Generator().manual_seed(ds)
        with torch.no_grad():
            for p_ in m.parameters():
                p_.add_((torch.randn(p_.shape, generator=g) * 0.1 * p_.detach().cpu().pow(2).mean().sqrt()).to(dev))
    elif INT == 'lrbump':
        sched = lambda s: 3.0 if s < F0 + 500 else 1.0
    elif INT == 'reinit1':
        torch.manual_seed(ds)
        for mod in m.att[0].modules():
            if isinstance(mod, nn.Linear):
                mod.reset_parameters(); opt.state.pop(mod.weight, None)
    elif INT in ('reinit1qk', 'reinit1ov'):  # E11: part of layer 1; Adam moments zeroed for the re-initialised rows
        torch.manual_seed(ds); fresh = nn.Linear(D, 3 * D, bias=False).to(dev); W = m.att[0].qkv.weight
        rows = slice(0, 2 * D) if INT == 'reinit1qk' else slice(2 * D, 3 * D)
        with torch.no_grad():
            W[rows] = fresh.weight[rows]
            for key in ('exp_avg', 'exp_avg_sq'):
                if W in opt.state and key in opt.state[W]: opt.state[W][key][rows] = 0
        if INT == 'reinit1ov':
            m.att[0].o.reset_parameters(); opt.state.pop(m.att[0].o.weight, None)
    elif INT == 'reinit2':  # E11 control: re-initialise layer 2 entirely
        torch.manual_seed(ds)
        for mod in m.att[1].modules():
            if isinstance(mod, nn.Linear):
                mod.reset_parameters(); opt.state.pop(mod.weight, None)
    elif INT: raise SystemExit(f'unknown E7_INT {INT}')
    # data stream: batch t uses rng(ds, t), so a replay from step F reproduces the parent's batches exactly
    log = open(os.path.join(a.out, 'eval.jsonl'), 'a'); t0 = time.time(); hits = 0
    while step < a.end:
        r = np.random.default_rng([ds, step])
        if DATA == 'synth': x = synth_batch(r, BS)
        else:
            i = r.integers(0, len(tr) - CTX - 1, BS)
            x = torch.tensor(np.stack([tr[j:j + CTX + 1] for j in i]), dtype=torch.long, device=dev)
        for g in opt.param_groups: g['lr'] = LR * sched(step)
        loss = F.cross_entropy(m(x[:, :-1]).reshape(-1, V), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        step += 1
        if step % EVERY == 0:
            acc, hl = evaluate(m, P, held)
            log.write(json.dumps({'step': step, 'copy_acc': round(acc, 4), 'loss': round(hl, 4)}) + '\n'); log.flush()
            print(f'{a.out} step {step} copy {acc:.3f} loss {hl:.3f} {time.time() - t0:.0f}s', flush=True)
            if a.stop_on_exit:
                hits = hits + 1 if acc >= EXIT else 0
                if hits == 2: break
    torch.save({'model': m.state_dict(), 'opt': opt.state_dict(), 'step': step, 'data_seed': ds},
               os.path.join(a.out, 'state.pt'))


if __name__ == '__main__':
    main()
