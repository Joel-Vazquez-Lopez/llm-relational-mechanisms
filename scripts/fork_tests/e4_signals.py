"""
E4 (EXPERIMENTS_PLAN.md, second round): label-free signals at every saved E3 checkpoint.

Inputs only (no probe labels): the 512 + 512 held-out unseen_quartets_rich sequences (both voices), and two fixed
training batches for gradient signals (the model's own training loss, available in any run).
Signals per checkpoint:
  collapse      mean pairwise cosine of final-block states across non-pad positions of a sequence (Gopalani & Hu)
  spec_entropy  normalised spectral entropy of the covariance of final-block readout states (Khanh et al.)
  attn_entropy  mean attention entropy of the readout row, over heads and blocks
  grad_norm     gradient norm of the training loss on batch A
  grad_cos      cosine between the gradients on batches A and B (cheap stand-in for gradient non-commutativity)
Output: runs/fork/signals.csv (incremental; skips checkpoints already done).
"""
import csv, os, sys
from pathlib import Path

SRC = Path(os.environ.get('ORIGINS_SRC', 'origins-src'))  # worktree of commit 557b2bd
HERE = Path(__file__).resolve().parent
BASE = HERE / 'runs' / 'fork' / 'runs'
OUT = HERE / 'runs' / 'fork' / 'signals.csv'
WEIGHTS = Path(os.environ.get('ORIGINS_WEIGHTS', 'results/role_learning_origins_v0'))
sys.path.insert(0, str(SRC / 'scripts'))
os.chdir(SRC / 'scripts')

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import role_learning_origins_v0 as O  # noqa: E402

torch.set_num_threads(2)
FIELDS = ['parent', 'child', 'step', 'collapse', 'spec_entropy', 'attn_entropy', 'grad_norm', 'grad_cos']


def forward_states(model, ids):
    bs, n = ids.shape
    x = model.embed(ids) + model.pos(torch.arange(n))
    mask = torch.ones(n, n, dtype=torch.bool).triu(1)
    ents = []
    for blk in model.blocks:
        z = blk.n1(x)
        out, w = blk.attn(z, z, z, attn_mask=mask, need_weights=True, average_attn_weights=False)
        ents.append(w)
        x = x + out
        x = x + blk.mlp(blk.n2(x))
    return x, ents


def signals(model, ids, ro, pad, batches):
    model.eval()
    with torch.no_grad():
        x, ws = forward_states(model, ids)
        h = F.normalize(x, dim=-1)
        keep = (ids != pad).float()
        sim = h @ h.transpose(1, 2)
        pm = keep[:, :, None] * keep[:, None, :] * (1 - torch.eye(ids.shape[1]))
        collapse = float((sim * pm).sum() / pm.sum())
        r = x[torch.arange(len(ro)), ro]
        ev = torch.linalg.eigvalsh(torch.cov(r.T)).clamp(min=0)
        q = ev / ev.sum()
        spec = float(-(q[q > 0] * q[q > 0].log()).sum() / np.log(len(q)))
        att = []
        for w in ws:  # (bs, heads, n, n): readout row
            row = w[torch.arange(len(ro)), :, ro]
            att.append(float(-(row.clamp(min=1e-12) * row.clamp(min=1e-12).log()).sum(-1).mean()))
        attn = float(np.mean(att))
    grads = []
    for ids_b, ro_b, y_b, _ in batches:
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(ids_b, ro_b), y_b).backward()
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
    return dict(collapse=collapse, spec_entropy=spec, attn_entropy=attn, grad_norm=float(grads[0].norm()),
                grad_cos=float(F.cosine_similarity(grads[0], grads[1], dim=0)))


def main():
    rep, repair, p, r = O.parents()
    m, (train, training, vocab, full, small) = O.setup()
    pad = vocab['<pad>']
    ids = torch.cat([small['unseen_quartets_rich'][v][0] for v in p.VOICES])
    ro = torch.cat([small['unseen_quartets_rich'][v][1] for v in p.VOICES])
    rows = O.schedule(12345, train, p.CELLS, 2)
    batches = [rep.batches(row[2], training, vocab) for row in rows]
    done = set()
    if OUT.exists():
        done = {(d['parent'], d['child'], d['step']) for d in csv.DictReader(open(OUT))}
    new = not OUT.exists()
    f = open(OUT, 'a', newline='')
    w = csv.DictWriter(f, FIELDS)
    if new:
        w.writeheader()
    for par in sorted(os.listdir(BASE)):
        init = int(par[1:6])
        for c in range(6):
            d = BASE / par / f'c{c}'
            if not d.is_dir():
                continue
            files = [(WEIGHTS / par / 'step25600.pt', 25600)] + sorted(
                ((d / x, int(x[1:-3])) for x in os.listdir(d) if x.startswith('w') and x.endswith('.pt')), key=lambda t: t[1])
            for path, step in files:
                if (par, str(c), str(step)) in done:
                    continue
                st = torch.load(path, map_location='cpu', weights_only=True)
                model = O.make_model(p, vocab, init, torch.device('cpu'))
                model.load_state_dict(st['model'])
                w.writerow(dict(parent=par, child=c, step=step, **signals(model, ids, ro, pad, batches)))
            f.flush()
        print(par, 'done', flush=True)


if __name__ == '__main__':
    main()
