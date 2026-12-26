"""
E3 (EXPERIMENTS_PLAN.md, second round): fork a plateau run at 25,600 updates. Child 0 replays the parent's own data
stream; children 1-5 continue the same state on new data streams (order seeds 49001-49005). Evaluates every 1,600
updates, saves model weights at each evaluation (for E4), stops one evaluation after exit (C_query >= 0.90).
Derived from continue_stuck.py; imports the study's code read-only.

  python fork_plateau.py --run i38102_d39107 --child 3 --start 25600 --end 76800
  python fork_plateau.py --run i38102_d39107 --child 0 --start 25600 --end 27200 --every 800 --check
"""
import argparse, hashlib, json, math, os, sys, time
from pathlib import Path

SRC = Path(os.environ.get('ORIGINS_SRC', 'origins-src'))  # worktree of commit 557b2bd
WEIGHTS = Path(os.environ.get('ORIGINS_WEIGHTS', 'results/role_learning_origins_v0'))
OUT = Path(__file__).resolve().parent / 'runs' / 'fork'
sys.path.insert(0, str(SRC / 'scripts'))
os.chdir(SRC / 'scripts')

import torch  # noqa: E402
import role_learning_origins_v0 as O  # noqa: E402

HELD = (('unseen_roles_rich', 'AP'), ('unseen_roles_rich', 'PA'), ('unseen_quartets_rich', 'AP'), ('unseen_quartets_rich', 'PA'))


def summary(native):
    m = lambda k: sum(native[p][v][k] for p, v in HELD) / len(HELD)
    return dict(C_query=m('C_query'), acc4=m('accuracy4'), event_mass=m('event_mass'),
                role_p=m('role_probability'), collapsed=m('both_pairs_collapsed'))


def main():
    a = argparse.ArgumentParser()
    a.add_argument('--run', required=True)
    a.add_argument('--start', type=int, required=True)
    a.add_argument('--end', type=int, required=True)
    a.add_argument('--every', type=int, default=1600)
    a.add_argument('--child', type=int, required=True, help='0 = replay of the parent stream; 1-5 = order seed 49000+k')
    a.add_argument('--check', action='store_true', help='compare with the original per-step reports')
    v = a.parse_args()
    init, order = (int(x[1:]) for x in v.run.split('_'))
    rep, repair, p, r = O.parents()
    m, (train, training, vocab, full, small) = O.setup()
    dev = torch.device('mps')
    out = OUT / ('check' if v.check else 'runs') / v.run / f'c{v.child}'
    out.mkdir(parents=True, exist_ok=True)

    st = torch.load(WEIGHTS / v.run / f'step{v.start}.pt', map_location='cpu', weights_only=True)
    assert (st['init'], st['order'], st['step'], st['protocol_digest']) == (init, order, v.start, m['protocol_digest'])
    model = O.make_model(p, vocab, init, dev)
    model.load_state_dict(st['model'])
    opt = torch.optim.AdamW(model.parameters(), lr=p.old.LR, weight_decay=p.old.WD)
    opt.load_state_dict(st['optimizer'])
    torch.set_rng_state(st['cpu_rng'])
    if st.get('mps_rng') is not None:
        torch.mps.set_rng_state(st['mps_rng'])

    stream_order = order if v.child == 0 else 49000 + v.child

    def evaluate(t, final=False):
        native = {pop: {vv: repair.metrics(model, small[pop][vv], dev) for vv in p.VOICES} for pop in O.POPS}
        rec = dict(run=v.run, step=t, **summary(native), native=native)
        if final:
            rec['full_final'] = {pop: {vv: repair.metrics(model, full[pop][vv], dev) for vv in p.VOICES} for pop in O.POPS}
        (out / f'step{t}.json').write_text(json.dumps(rec, indent=1))
        return rec

    # The saved checkpoint must score as the original report did.
    first = evaluate(v.start)
    orig = st['report']['native']
    for pop in O.POPS:
        for vv in p.VOICES:
            assert abs(first['native'][pop][vv]['C_query'] - orig[pop][vv]['C_query']) < 1e-6, (pop, vv)

    trace = hashlib.sha256()
    hits = 0
    t0 = time.monotonic()
    log = open(out / 'log.txt', 'a')
    for row in O.schedule(stream_order, train, p.CELLS, v.end):
        t, _, events = row
        trace.update(O.line(row))
        if t < v.start:
            continue
        if t == v.start:
            if v.child == 0:
                assert trace.hexdigest() == st['schedule_digest'], 'training stream differs from the saved one'
            continue
        loss = p.old.one_update(model, opt, rep.batches(events, training, vocab), dev)
        assert math.isfinite(loss)
        if t % v.every == 0 or t == v.end:
            rec = evaluate(t, final=(t == v.end and not v.check))
            msg = (f'{v.run} step {t} C_query {rec["C_query"]:.3f} acc4 {rec["acc4"]:.3f} event {rec["event_mass"]:.3f} '
                   f'collapsed {rec["collapsed"]:.3f} loss {loss:.4f} {time.monotonic() - t0:.0f}s')
            print(msg, flush=True)
            log.write(msg + '\n'); log.flush()
            if v.check:
                o = json.loads((SRC / 'reports/role_learning_origins_v0/per_run' / v.run / f'step{t}.json').read_text())
                os_ = summary(o['native'])
                d = {k: round(rec[k] - os_[k], 4) for k in ('C_query', 'acc4', 'event_mass', 'collapsed')}
                print('   vs original:', {k: round(os_[k], 3) for k in d}, 'difference', d, flush=True)
        if t % v.every == 0 and not v.check:
            torch.save(dict(init=init, order=order, child=v.child, step=t, model=model.state_dict()), out / f'w{t}.pt')
            hits = hits + 1 if rec['C_query'] >= 0.90 else 0
            if hits == 2:   # exited at the previous evaluation, confirmed once; stop
                break


if __name__ == '__main__':
    main()
