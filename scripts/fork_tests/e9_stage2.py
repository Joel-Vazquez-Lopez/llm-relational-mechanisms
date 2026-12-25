"""E9 stage 2 (EXPERIMENTS_PLAN.md, E9): fork at loss spikes. Not run until stage 1 has chosen the learning rate.

  python e9_stage2.py pick              -> applies the stage-1 rule to runs/e9/sweep, prints the chosen LR
  python e9_stage2.py run LR            -> 16 parents (seeds 11-26, --store, 4,000 steps), then 7 children per spiking parent
  python e9_stage2.py analyse           -> forktest.event_test (replay R1,R2 vs skip S1-S3), T1/T2 vs replay, R1-R2 agreement
Children start from the parent's rewind.pt (stored state >= 200 steps before its first spike) and run 1,000 steps.
Disk: each parent keeps at most 5 rolling states (~40 MB each: ~3.3M weights + Adam) and one rewind.pt; children save nothing.
"""
import glob, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable
sys.path.insert(0, f'{HERE}/forktest'); import forktest as ft  # noqa: E402

SWEEP = os.environ.get('E9_SWEEP', f'{HERE}/runs/e9/sweep'); ROOT = os.environ.get('E9_STAGE2', f'{HERE}/runs/e9/stage2')
# stage 1b: E9_SWEEP=runs/e9/sweep1b E9_STAGE2=runs/e9/stage2b, with E9_D/E9_WARM/E9_DETECT set as in the sweep
SEEDS = list(range(11, 27)); END = int(os.environ.get('E9_END', 4000)); HORIZON = 1000
KIDS = {'R1': {}, 'R2': {}, 'S1': {'--data-seed': '69001'}, 'S2': {'--data-seed': '69002'},
        'S3': {'--data-seed': '69003'}, 'T1': {'--int': 'optreset'}, 'T2': {'--int': 'lrhalf'}}


def pick():
    by = {}
    for f in glob.glob(f'{SWEEP}/*/events.json'):
        lr = os.path.basename(os.path.dirname(f)).split('_')[0][2:]; by.setdefault(float(lr), []).append(json.load(open(f)))
    for lr in sorted(by):
        ev = by[lr]; sp = sum(e['spike'] is not None for e in ev); dv = sum(e['diverged'] is not None for e in ev)
        print(f'lr {lr:g}: runs {len(ev)}, spiked {sp}, diverged {dv}')
    ok = [lr for lr in sorted(by) if 2 * sum(e['spike'] is not None for e in by[lr]) >= len(by[lr])
          and 2 * sum(e['diverged'] is not None for e in by[lr]) < len(by[lr])]
    print('chosen LR:', ok[0] if ok else 'none (no LR meets the rule; stage 2 not run, report as the plan requires)')
    return ok[0] if ok else None


def sh(args, log):
    with open(log, 'a') as f: subprocess.run([PY, f'{HERE}/e9_spikes.py', *args], stdout=f, stderr=f)


def parent(s, lr):
    out = f'{ROOT}/p{s}'
    if not os.path.exists(f'{out}/events.json'):
        sh(['--seed', str(s), '--lr', lr, '--end', str(END), '--out', out, '--store'], f'{ROOT}/all.log')


def kid(s, lr, k):
    out = f'{ROOT}/p{s}/{k}'; ev = json.load(open(f'{ROOT}/p{s}/events.json'))
    if os.path.exists(f'{out}/events.json') or 'rewind' not in ev: return
    extra = sum(([a, b] for a, b in KIDS[k].items()), [])
    sh(['--seed', str(s), '--lr', lr, '--resume', f'{ROOT}/p{s}/rewind.pt', '--end', str(ev['rewind'] + HORIZON),
        '--out', out, *extra], f'{ROOT}/all.log')


def run(lr):
    os.makedirs(ROOT, exist_ok=True)
    with ThreadPoolExecutor(2) as ex: list(ex.map(lambda s: parent(s, lr), SEEDS))
    jobs = [(s, k) for s in SEEDS for k in KIDS]
    with ThreadPoolExecutor(3) as ex: list(ex.map(lambda j: kid(j[0], lr, j[1]), jobs))
    for s in SEEDS:  # keep only what analysis needs: drop rewind states once all children are done
        p = f'{ROOT}/p{s}/rewind.pt'
        if os.path.exists(p) and all(os.path.exists(f'{ROOT}/p{s}/{k}/events.json') for k in KIDS): os.remove(p)


def analyse():
    res, info = {}, []
    for s in SEEDS:
        f = f'{ROOT}/p{s}/events.json'
        if not os.path.exists(f): info.append(f'p{s}: missing'); continue
        ev = json.load(open(f))
        if ev['spike'] is None or 'rewind' not in ev: info.append(f'p{s}: no spike (or no rewind state)'); continue
        kids = {}
        for k in KIDS:
            g = f'{ROOT}/p{s}/{k}/events.json'
            if os.path.exists(g):
                e = json.load(open(g)); kids[k] = e['spike'] is not None or e['diverged'] is not None
        if len(kids) == len(KIDS): res[s] = kids
        info.append(f'p{s}: spike {ev["spike"]}, rewind {ev["rewind"]}, ' + ' '.join(f'{k}={int(v)}' for k, v in kids.items()))
    out = ['E9 stage 2 (1 = re-spiked or diverged within 1,000 steps of the rewind point)', *info]
    if res:
        out.append('primary: ' + str(ft.event_test(res, ['R1', 'R2'], ['S1', 'S2', 'S3'])))
        for t in ('T1', 'T2'):
            d = [int(res[s][t]) - (res[s]['R1'] + res[s]['R2']) / 2 for s in res]
            neg, pos, p = ft.sign_test(d)
            out.append(f'{t} vs replay: lower in {neg}, higher in {pos}, sign p={p:.4f}; rate {sum(res[s][t] for s in res) / len(res):.2f}')
        out.append(f'replay noise floor: R1 and R2 agree in {sum(res[s]["R1"] == res[s]["R2"] for s in res)}/{len(res)} parents')
    txt = '\n'.join(out); print(txt); os.makedirs(ROOT, exist_ok=True); open(f'{ROOT}/analyse.out', 'w').write(txt + '\n')


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'pick': pick()
    elif c == 'run': run(sys.argv[2])
    else: analyse()
