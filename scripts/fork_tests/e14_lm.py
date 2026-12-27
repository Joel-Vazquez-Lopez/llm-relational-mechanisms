"""E14 (EXPERIMENTS_PLAN.md, sixth round; NOT approved yet): fork test on a small language model trained on real text.

Stage 0 pilot only is wired up to run; stage 1 (fork) reuses --resume / --data-seed / --int, as in e5_induction.py.

  python e14_lm.py prep  --train TinyStories-train.txt --valid TinyStories-valid.txt --out DATA
  python e14_lm.py train --data DATA --seed S --end 3000 --out RUNS/pilot/sS
  python e14_lm.py train --data DATA --seed S --end F --save-at F --out RUNS/fork/sS/parent        (stage 1)
  python e14_lm.py train --data DATA --resume RUNS/fork/sS/parent/state.pt --data-seed D \\
                         --end CAP --out RUNS/fork/sS/cK --stop-on-onset [--int lrbump]      (stage 1)

prep trains a byte-level BPE tokenizer (8,192 tokens) on the training text and writes uint16 token files, so the
only download is the corpus. Batch t draws its windows from rng([data_seed, t]): a replay from a saved step
reproduces the parent's batches. Writes eval.jsonl: step, copy_acc, copy_loss, first_loss (loss on the first copy,
for reference), lm_loss (held-out text). With --probes all (27 Dec, exploratory) also the 'freq' and 'text'
copy probes (second- and first-copy accuracy and loss); --save-every N saves model weights every N steps.
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

V, CTX, D, H, L = 8192, 256, 256, 4, 4
BS, LR, WARM, WD, EVERY = 64, 1e-3, 200, 0.1, 50
PROBE_N, PROBE_LEN, PROBE_LO = 256, 64, 256  # 256 sequences of 64 random tokens, shown twice; ids >= 256 (merges)
FREQ_TOP = 2000  # 'freq' probe draws from the 2,000 most frequent training tokens


def pick_device():
    if torch.cuda.is_available(): return torch.device('cuda')
    if os.environ.get('E14_CPU') != '1' and torch.backends.mps.is_available(): return torch.device('mps')
    return torch.device('cpu')


class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
        s.qkv, s.o = nn.Linear(D, 3 * D, bias=False), nn.Linear(D, D, bias=False)
        s.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(s, x):
        B, T, _ = x.shape
        q, k, v = s.qkv(s.ln1(x)).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + s.o(y.transpose(1, 2).reshape(B, T, D))
        return x + s.mlp(s.ln2(x))


class LM(nn.Module):  # 4-layer pre-LN decoder with MLPs, learned positions, untied output
    def __init__(s):
        super().__init__()
        s.emb, s.pos = nn.Embedding(V, D), nn.Embedding(CTX, D)
        s.blocks = nn.ModuleList([Block() for _ in range(L)])
        s.lnf, s.out = nn.LayerNorm(D), nn.Linear(D, V, bias=False)

    def forward(s, x):
        h = s.emb(x) + s.pos(torch.arange(x.shape[1], device=x.device))
        for b in s.blocks: h = b(h)
        return s.out(s.lnf(h))


def prep(a):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    os.makedirs(a.out, exist_ok=True)
    tok = Tokenizer(models.BPE()); tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=V, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
                             special_tokens=['<|endoftext|>'])
    tok.train([a.train], tr); tok.save(os.path.join(a.out, 'tokenizer.json'))
    assert tok.get_vocab_size() == V, tok.get_vocab_size()
    eot = tok.token_to_id('<|endoftext|>')
    for name, path in (('train', a.train), ('valid', a.valid)):
        out, n, buf = open(os.path.join(a.out, f'{name}.bin'), 'wb'), 0, []
        with open(path, encoding='utf-8', errors='replace') as f:
            for line in f:  # stories are separated by <|endoftext|> lines in TinyStories
                buf.append(line)
                if len(buf) == 20000:
                    ids = [i for e in tok.encode_batch(buf) for i in e.ids]; np.array(ids, np.uint16).tofile(out); n += len(ids); buf = []
        if buf: ids = [i for e in tok.encode_batch(buf) for i in e.ids]; np.array(ids, np.uint16).tofile(out); n += len(ids)
        out.close(); print(f'{name}: {n:,} tokens', flush=True)
    json.dump({'vocab': V, 'eot': eot, 'train': a.train, 'valid': a.valid}, open(os.path.join(a.out, 'meta.json'), 'w'))


def probes(dev, tr=None, valid=None, eot=None):
    """Copy probes, each 256 sequences of 64 tokens shown twice. '' = the original probe (uniform random ids >= 256,
    unchanged). Added 27 Dec after the spike (exploratory): 'freq' = random sequences of the 2,000 most frequent
    training tokens (EOT excluded); 'text' = 64-token held-out story segments, so the first copy is itself predictable."""
    r = np.random.default_rng(14001); s = r.integers(PROBE_LO, V, (PROBE_N, PROBE_LEN))
    out = {'': s}
    if tr is not None:
        cnt = np.bincount(np.asarray(tr), minlength=V); cnt[eot] = 0
        top = np.argsort(-cnt)[:FREQ_TOP]
        out['freq'] = np.random.default_rng(14002).choice(top, (PROBE_N, PROBE_LEN))
        i = np.random.default_rng(14003).integers(0, len(valid) - PROBE_LEN, PROBE_N)
        out['text'] = np.stack([valid[j:j + PROBE_LEN] for j in i]).astype(np.int64)
    return {k: torch.tensor(np.concatenate([v, v], 1), dtype=torch.long, device=dev) for k, v in out.items()}


def score(m, P):
    lg = m(P).float(); T = PROBE_LEN
    nll = F.cross_entropy(lg[:, :-1].reshape(-1, V), P[:, 1:].reshape(-1), reduction='none').view(P.shape[0], -1)
    second, first = slice(T - 1, 2 * T - 1), slice(0, T - 1)  # predictions of tokens T..2T-1 / 1..T-1
    hit = (lg[:, :-1].argmax(-1) == P[:, 1:]).float()
    return (hit[:, second].mean().item(), nll[:, second].mean().item(), hit[:, first].mean().item(),
            nll[:, 1:T - 1].mean().item())


@torch.no_grad()
def evaluate(m, P, valid, dev):
    m.eval(); acc, closs, _, floss = score(m, P[''])
    rec = dict(copy_acc=round(acc, 4), copy_loss=round(closs, 4), first_loss=round(floss, 4))
    for k in ('freq', 'text'):
        if k in P:
            a2, l2, a1, l1 = score(m, P[k])
            rec.update({f'copy_acc_{k}': round(a2, 4), f'first_acc_{k}': round(a1, 4),
                        f'copy_loss_{k}': round(l2, 4), f'first_loss_{k}': round(l1, 4)})
    r = np.random.default_rng(7); i = r.integers(0, len(valid) - CTX - 1, 64)
    x = torch.tensor(np.stack([valid[j:j + CTX + 1] for j in i]).astype(np.int64), device=dev)
    rec['lm_loss'] = round(F.cross_entropy(m(x[:, :-1]).float().reshape(-1, V), x[:, 1:].reshape(-1)).item(), 4)
    m.train()
    return rec


def train(a):
    dev = pick_device(); os.makedirs(a.out, exist_ok=True)
    tr = np.memmap(os.path.join(a.data, 'train.bin'), dtype=np.uint16, mode='r')
    valid = np.memmap(os.path.join(a.data, 'valid.bin'), dtype=np.uint16, mode='r')
    eot = json.load(open(os.path.join(a.data, 'meta.json')))['eot']
    P = probes(dev, tr, valid, eot) if a.probes == 'all' else probes(dev)
    seed = a.seed
    if a.resume: st = torch.load(a.resume, map_location='cpu', weights_only=False); seed = st['seed']
    torch.manual_seed(seed); m = LM().to(dev)
    decay = [p for n, p in m.named_parameters() if p.dim() >= 2]; rest = [p for n, p in m.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': WD}, {'params': rest, 'weight_decay': 0.0}],
                            lr=LR, betas=(0.9, 0.95))
    step, ds = 0, seed
    if a.resume:
        m.load_state_dict(st['model']); opt.load_state_dict(st['opt']); step, ds = st['step'], st['data_seed']
    if a.data_seed is not None: ds = a.data_seed
    F0 = step
    if a.int == 'lrbump': mult = lambda s: 3.0 if s < F0 + 500 else 1.0
    elif a.int: raise SystemExit(f'unknown --int {a.int}')
    else: mult = lambda s: 1.0
    warm = lambda s: min(1.0, (s + 1) / WARM)
    with open(os.path.join(a.out, 'config.json'), 'w') as f:
        json.dump(dict(vars(a), device=str(dev), params=sum(p.numel() for p in m.parameters()), V=V, CTX=CTX, D=D,
                       H=H, L=L, BS=BS, LR=LR, WARM=WARM, WD=WD, EVERY=EVERY, start_step=step, data_seed_used=ds), f)
    log = open(os.path.join(a.out, 'eval.jsonl'), 'a'); t0, hits = time.time(), 0
    amp = dev.type == 'cuda'
    while step < a.end:
        r = np.random.default_rng([ds, step]); i = r.integers(0, len(tr) - CTX - 1, BS)
        x = torch.tensor(np.stack([tr[j:j + CTX + 1] for j in i]).astype(np.int64), device=dev)
        for g in opt.param_groups: g['lr'] = LR * warm(step) * mult(step)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
            loss = F.cross_entropy(m(x[:, :-1]).float().reshape(-1, V), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        step += 1
        if step % EVERY == 0:
            rec = dict(step=step, train_loss=round(loss.item(), 4), **evaluate(m, P, valid, dev))
            log.write(json.dumps(rec) + '\n'); log.flush()
            print(f'{a.out} step {step} copy {rec["copy_acc"]:.3f} lm {rec["lm_loss"]:.3f} {time.time() - t0:.0f}s', flush=True)
            if a.stop_on_onset is not None:
                hits = hits + 1 if rec['copy_acc'] >= a.stop_on_onset else 0
                if hits == 2: break
        if a.save_at and step == a.save_at:
            torch.save({'model': m.state_dict(), 'opt': opt.state_dict(), 'step': step, 'data_seed': ds, 'seed': seed},
                       os.path.join(a.out, 'state.pt'))
        if a.save_every and step % a.save_every == 0:  # model weights only (~30 MB), to re-score later probes
            torch.save({'model': m.state_dict(), 'step': step, 'seed': seed}, os.path.join(a.out, f'model_{step}.pt'))
    (open(os.path.join(a.out, 'done'), 'w')).write(str(step))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prep'); p.add_argument('--train', required=True); p.add_argument('--valid', required=True)
    p.add_argument('--out', required=True)
    t = sub.add_parser('train'); t.add_argument('--data', required=True); t.add_argument('--out', required=True)
    t.add_argument('--seed', type=int); t.add_argument('--end', type=int, required=True)
    t.add_argument('--resume'); t.add_argument('--data-seed', type=int); t.add_argument('--int', default='')
    t.add_argument('--save-at', type=int); t.add_argument('--stop-on-onset', type=float)
    t.add_argument('--probes', choices=['orig', 'all'], default='orig'); t.add_argument('--save-every', type=int)
    a = ap.parse_args()
    if a.cmd == 'train' and a.seed is None and not a.resume: ap.error('--seed or --resume is required')
    prep(a) if a.cmd == 'prep' else train(a)
