"""E11 diagnostic (pre-stated in EXPERIMENTS_PLAN.md, E11): previous-token score of each layer-1 head on the
12 E6 parents at the fork (step 2,200), no training; Spearman with control remaining time (E6 children c1-c3).

Previous-token score of a head = mean attention weight from position t to t-1 (t >= 1) on the copy probes
(random letters of length 48, repeated). Exploratory extras, labelled as such in the output: the same at the
E7 A fork points (500, 1,000, 1,500) and the layer-2 induction score (attention from the second copy at t to the
token after the first occurrence, t - 48 + 1).
    python e11_diag.py   -> runs/e11_diag.out
"""
import os, statistics, sys
import torch, torch.nn.functional as F
from scipy.stats import spearmanr

os.environ.setdefault('E5_DATA', 'synth')
import e5_induction as e5  # noqa: E402

e5.dev = torch.device('cpu')
HERE = e5.HERE; E6 = f'{HERE}/runs/e6/fork'; A = f'{HERE}/runs/e7/A'; PARENTS = list(range(101, 113))
L = 48; P = e5.probes(256, L)


def exit_step(d):
    import json
    for line in open(f'{d}/eval.jsonl'):
        r = json.loads(line)
        if r['copy_acc'] >= e5.EXIT: return r['step']
    return None


@torch.no_grad()
def scores(path):
    m = e5.Net(); m.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['model']); m.eval()
    x = P; T = x.shape[1]
    h = m.emb(x) + m.pos(torch.arange(T))
    out = []
    for li, (ln, a) in enumerate(zip(m.ln, m.att)):
        z = ln(h); B = z.shape[0]
        q, k, v = a.qkv(z).view(B, T, 3, e5.H, e5.D // e5.H).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2) / (e5.D // e5.H) ** 0.5).masked_fill(
            torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float('-inf')).softmax(-1)  # B,H,T,T
        t = torch.arange(1, T)
        if li == 0: out.append(att[:, :, t, t - 1].mean((0, 2)).tolist())          # previous-token, per head
        else:
            t2 = torch.arange(L, T); out.append(att[:, :, t2, t2 - L + 1].mean((0, 2)).tolist())  # induction
        h = h + a(z)
    return out


def main():
    remain = {s: statistics.median(exit_step(f'{E6}/s{s}/c{k}') - 2200 for k in (1, 2, 3)) for s in PARENTS}
    lines = ['E11 diagnostic (pre-stated): layer-1 previous-token score at the fork (2,200) vs control remaining time',
             'parent remaining  L1 prev-token per head            max   | L2 induction max (exploratory)']
    rows = {s: scores(f'{E6}/s{s}/parent/state.pt') for s in PARENTS}
    for s in PARENTS:
        p, ind = rows[s]
        lines.append(f's{s}  {remain[s]:>6.0f}  ' + ' '.join(f'{x:.3f}' for x in p) + f'   {max(p):.3f} | {max(ind):.3f}')
    r = [remain[s] for s in PARENTS]
    for name, f in [('max head', max), ('mean of heads', statistics.mean)]:
        rho = spearmanr([f(rows[s][0]) for s in PARENTS], r)
        lines.append(f'L1 prev-token ({name}) vs remaining: Spearman {rho.statistic:+.2f} (p={rho.pvalue:.4f})')
    rho = spearmanr([max(rows[s][1]) for s in PARENTS], r)
    lines.append(f'[exploratory] L2 induction (max head) vs remaining: Spearman {rho.statistic:+.2f} (p={rho.pvalue:.4f})')
    # exploratory: earlier fork points (E7 A parents), against the exit step of the E6 forks at 2,200
    ex = {s: statistics.median(exit_step(f'{E6}/s{s}/c{k}') for k in range(1, 6)) for s in PARENTS}
    for t in (500, 1000, 1500):
        st = [max(scores(f'{A}/s{s}/parent{t}/state.pt')[0]) for s in PARENTS]
        rho = spearmanr(st, [ex[s] for s in PARENTS])
        lines.append(f'[exploratory] step {t}: L1 prev-token (max head) vs exit step: Spearman {rho.statistic:+.2f} '
                     f'(p={rho.pvalue:.4f}); median score {statistics.median(st):.3f}')
    txt = '\n'.join(lines); print(txt); open(f'{HERE}/runs/e11_diag.out', 'w').write(txt + '\n')


if __name__ == '__main__':
    sys.exit(main())
