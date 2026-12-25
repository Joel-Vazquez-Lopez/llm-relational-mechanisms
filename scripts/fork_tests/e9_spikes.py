"""E9 (EXPERIMENTS_PLAN.md): loss spikes in a small GPT, fork at the spike: replay vs skip data vs state changes.

  train:  python e9_spikes.py --seed S --lr LR --end N --out DIR [--store]   (--store keeps rolling states, saves rewind.pt)
  child:  python e9_spikes.py --seed S --lr LR --resume DIR/rewind.pt --data-seed D --end N --out DIR2 [--int optreset|lrhalf]
Pre-LN GPT with MLPs, no QK-layernorm, no z-loss (Wortsman et al. 2023 proxy), byte-level TinyStories.
Batch t uses rng(data_seed, t), so a replay from step r sees the parent's batches again.
Writes loss.jsonl (step, loss, ema, runmin every 10 steps) and events.json (first spike, recovery, divergence).
"""
import argparse, json, math, os, shutil, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.environ.get('E9_CORPUS', os.path.join(HERE, 'data', 'TinyStories-valid.txt'))
CTX, L, H, BS, V = 256, 4, 4, 32, 256
D, WARM = int(os.environ.get('E9_D', 256)), int(os.environ.get('E9_WARM', 500))  # stage 1b: 512, 0
GATE = max(WARM, int(os.environ.get('E9_DETECT', 0)))  # spikes counted only after this step (stage 1: = WARM)
SPIKE, RECOV, WIN = 0.5, 0.1, 1000
dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


class Block(nn.Module):
    def __init__(s):
        super().__init__(); s.l1 = nn.LayerNorm(D); s.qkv = nn.Linear(D, 3 * D); s.o = nn.Linear(D, D)
        s.l2 = nn.LayerNorm(D); s.f1 = nn.Linear(D, 4 * D); s.f2 = nn.Linear(4 * D, D)
    def forward(s, x):
        B, T, _ = x.shape
        q, k, v = s.qkv(s.l1(x)).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        x = x + s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))
        return x + s.f2(F.gelu(s.f1(s.l2(x))))


class GPT(nn.Module):
    def __init__(s):
        super().__init__(); s.emb = nn.Embedding(V, D); s.pos = nn.Embedding(CTX, D)
        s.blocks = nn.ModuleList([Block() for _ in range(L)]); s.lnf = nn.LayerNorm(D); s.out = nn.Linear(D, V, bias=False)
    def forward(s, x):
        h = s.emb(x) + s.pos(torch.arange(x.shape[1], device=x.device))
        for b in s.blocks: h = b(h)
        return s.out(s.lnf(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, required=True); ap.add_argument('--lr', type=float, required=True)
    ap.add_argument('--end', type=int, required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--data-seed', type=int); ap.add_argument('--resume'); ap.add_argument('--store', action='store_true')
    ap.add_argument('--int', default='')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    tr = np.frombuffer(open(CORPUS, 'rb').read(), dtype=np.uint8)
    torch.manual_seed(a.seed); m = GPT().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.95))
    step, ds, ema, runmin = 0, a.seed if a.data_seed is None else a.data_seed, None, float('inf')
    if a.resume:
        st = torch.load(a.resume, map_location=dev, weights_only=False)
        m.load_state_dict(st['model']); opt.load_state_dict(st['opt']); step, ema, runmin = st['step'], st['ema'], st['runmin']
        if a.data_seed is None: ds = st['data_seed']
    r0 = step
    if a.int == 'optreset':
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.95))
    elif a.int not in ('', 'lrhalf'): raise SystemExit(f'unknown --int {a.int}')
    lr_at = lambda s: a.lr * (min(1.0, (s + 1) / WARM) if WARM else 1.0) * (0.5 if a.int == 'lrhalf' and s < r0 + 500 else 1.0)
    ev = {'spike': None, 'recovered': None, 'diverged': None, 'start': r0}
    log = open(os.path.join(a.out, 'loss.jsonl'), 'a'); store = []; t0 = time.time()
    while step < a.end:
        if a.store and step % 100 == 0 and ev['spike'] is None:  # rolling store of full state
            p = os.path.join(a.out, f'st{step}.pt')
            torch.save({'model': m.state_dict(), 'opt': opt.state_dict(), 'step': step, 'data_seed': ds,
                        'ema': ema, 'runmin': runmin}, p)
            store.append((step, p))
            while len(store) > 5: os.remove(store.pop(0)[1])
        r = np.random.default_rng([ds, step]); i = r.integers(0, len(tr) - CTX - 1, BS)
        x = torch.tensor(np.stack([tr[j:j + CTX + 1] for j in i]), dtype=torch.long, device=dev)
        for g in opt.param_groups: g['lr'] = lr_at(step)
        loss = F.cross_entropy(m(x[:, :-1]).reshape(-1, V), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
        lv = loss.item()
        if not math.isfinite(lv):
            ev['diverged'] = step; break
        ema = lv if ema is None else 0.95 * ema + 0.05 * lv
        if step > GATE: runmin = min(runmin, ema)
        if ev['spike'] is None and step > GATE and ema > runmin + SPIKE:
            ev['spike'] = step; ev['premin'] = runmin
            if a.store:  # keep the stored state at least 200 steps before the spike as the rewind point
                cand = [(s_, p) for s_, p in store if s_ <= step - 200]
                if cand: shutil.copy(cand[-1][1], os.path.join(a.out, 'rewind.pt')); ev['rewind'] = cand[-1][0]
                for _, p in store: os.remove(p)
                store = []
        if ev['spike'] is not None and ev['recovered'] is None and ema < ev['premin'] + RECOV:
            ev['recovered'] = step
        if ev['spike'] is not None and ev['recovered'] is None and step > ev['spike'] + WIN:
            ev['diverged'] = ev['diverged'] or f'no recovery by {ev["spike"] + WIN}'
        if step % 10 == 0:
            log.write(json.dumps({'step': step, 'loss': round(lv, 4), 'ema': round(ema, 4),
                                  'runmin': round(runmin, 4) if math.isfinite(runmin) else None}) + '\n')
        if step % 500 == 0: print(f'{a.out} step {step} loss {lv:.3f} ema {ema:.3f} {time.time() - t0:.0f}s', flush=True)
        if not a.store and ev['spike'] is not None and a.resume and step > ev['spike'] + 50: break  # child: first re-spike is enough
    for _, p in store: os.remove(p)
    json.dump(ev, open(os.path.join(a.out, 'events.json'), 'w'))
    print(a.out, 'events', ev, flush=True)


if __name__ == '__main__':
    main()
