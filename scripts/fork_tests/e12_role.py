"""E12 (EXPERIMENTS_PLAN.md): E7 B / E11 interventions on role binding, at E3's fork (25,600 updates).
Derived from fork_plateau.py (same loading, data stream, metric and exit rule); imports the study's code read-only.

  python e12_role.py child --run i38102_d39107 --child 1 --int lrbump|reinit1|reinit3
  python e12_role.py run       -> 12 parents x 3 interventions x 3 children (4 in parallel)
  python e12_role.py analyse   -> runs/e12/analyse.out
"""
import argparse, json, math, os, random, statistics, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get('ORIGINS_SRC', 'origins-src'))
WEIGHTS = Path(os.environ.get('ORIGINS_WEIGHTS', 'results/role_learning_origins_v0'))
OUT = HERE / 'runs' / 'e12'; E3 = HERE / 'runs' / 'fork' / 'runs'
START, CAP, EVERY, BUMP = 25600, int(os.environ.get('E12_CAP', 76800)), 1600, 6400  # E12_CAP only for smoke tests
INTS = ('lrbump', 'reinit1', 'reinit3')


def units():
    return list(dict.fromkeys(l.split()[0] for l in open(HERE / 'runs' / 'fork' / 'units.txt') if l.strip()))


def child(run, k, intv):
    sys.path.insert(0, str(SRC / 'scripts')); os.chdir(SRC / 'scripts')
    import torch
    import role_learning_origins_v0 as O
    sys.path.insert(0, str(HERE)); from fork_plateau import summary
    init, order = (int(x[1:]) for x in run.split('_'))
    rep, repair, p, r = O.parents()
    m, (train, training, vocab, full, small) = O.setup()
    dev = torch.device('mps')
    out = OUT / run / intv / f'c{k}'; out.mkdir(parents=True, exist_ok=True)
    st = torch.load(WEIGHTS / run / f'step{START}.pt', map_location='cpu', weights_only=True)
    assert (st['init'], st['order'], st['step']) == (init, order, START)
    model = O.make_model(p, vocab, init, dev); model.load_state_dict(st['model'])
    opt = torch.optim.AdamW(model.parameters(), lr=p.old.LR, weight_decay=p.old.WD); opt.load_state_dict(st['optimizer'])
    if intv in ('reinit1', 'reinit3'):
        att = model.blocks[0 if intv == 'reinit1' else -1].attn
        torch.manual_seed(49000 + k); att._reset_parameters()
        for prm in att.parameters(): opt.state.pop(prm, None)
    elif intv not in ('lrbump', 'none'): raise SystemExit(f'unknown intervention {intv}')
    torch.set_rng_state(st['cpu_rng'])
    if st.get('mps_rng') is not None: torch.mps.set_rng_state(st['mps_rng'])
    # as fork_plateau.py: score the state at the fork before training (same calls, so the run stays identical)
    first = {pop: {vv: repair.metrics(model, small[pop][vv], dev) for vv in p.VOICES} for pop in O.POPS}
    if intv in ('none', 'lrbump'):
        for pop in O.POPS:
            for vv in p.VOICES:
                assert abs(first[pop][vv]['C_query'] - st['report']['native'][pop][vv]['C_query']) < 1e-6, (pop, vv)
    log = open(out / 'log.txt', 'a'); hits = 0; t0 = time.monotonic()
    for t, _, events in O.schedule(49000 + k, train, p.CELLS, CAP):
        if t <= START: continue
        for g in opt.param_groups: g['lr'] = p.old.LR * (3.0 if intv == 'lrbump' and t <= START + BUMP else 1.0)
        loss = p.old.one_update(model, opt, rep.batches(events, training, vocab), dev); assert math.isfinite(loss)
        if t % EVERY == 0:
            native = {pop: {vv: repair.metrics(model, small[pop][vv], dev) for vv in p.VOICES} for pop in O.POPS}
            rec = dict(run=run, step=t, intervention=intv, **summary(native))
            (out / f'step{t}.json').write_text(json.dumps(rec))
            log.write(f'{run} {intv} c{k} step {t} C_query {rec["C_query"]:.3f} loss {loss:.4f} {time.monotonic() - t0:.0f}s\n'); log.flush()
            hits = hits + 1 if rec['C_query'] >= 0.90 else 0
            if hits == 2: break
    (out / 'done').write_text('1')


def exit_rem(d):
    """Remaining updates to exit (first evaluation after START with C_query >= 0.90); CAP-START+EVERY if censored."""
    for s in range(START + EVERY, CAP + 1, EVERY):
        f = Path(d) / f'step{s}.json'
        if f.exists() and json.load(open(f))['C_query'] >= 0.90: return s - START
    return CAP - START + EVERY


def analyse():
    sys.path.insert(0, str(HERE / 'forktest')); import forktest as ft
    U = units(); res = {u: {f'ctl{k}': exit_rem(E3 / u / f'c{k}') for k in (1, 2, 3)} for u in U}; out = ['E12 (role binding, fork at 25,600; remaining updates, median of 3)']
    for i in INTS:
        if not all((OUT / u / i / f'c{k}' / 'done').exists() for u in U for k in (1, 2, 3)): out.append(f'{i}: incomplete'); continue
        for u in U:
            for k in (1, 2, 3): res[u][f'{i}{k}'] = exit_rem(OUT / u / i / f'c{k}')
        out.append(f'{i}: {ft.intervention_test(res, ["ctl1", "ctl2", "ctl3"], [f"{i}{k}" for k in (1, 2, 3)])}')
    out.append('per parent: ' + '; '.join(f'{u} ' + ' '.join(f'{n}={statistics.median(res[u][n + str(k)] for k in (1, 2, 3)):.0f}'
                                                         for n in ('ctl',) + INTS if f'{n}1' in res[u]) for u in U))
    txt = '\n'.join(out); print(txt); OUT.mkdir(parents=True, exist_ok=True); (OUT / 'analyse.out').write_text(txt + '\n')


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(u, k, i) for u in units() for i in INTS for k in (1, 2, 3)]; random.Random(12).shuffle(jobs)
    def go(j):
        u, k, i = j
        if (OUT / u / i / f'c{k}' / 'done').exists(): return
        with open(OUT / 'all.log', 'a') as f:
            subprocess.run([sys.executable, __file__, 'child', '--run', u, '--child', str(k), '--int', i], stdout=f, stderr=f)
    with ThreadPoolExecutor(4) as ex: list(ex.map(go, jobs))


if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('cmd'); a.add_argument('--run'); a.add_argument('--child', type=int); a.add_argument('--int')
    v = a.parse_args()
    {'child': lambda: child(v.run, v.child, v.int), 'run': run, 'analyse': analyse}[v.cmd]()
