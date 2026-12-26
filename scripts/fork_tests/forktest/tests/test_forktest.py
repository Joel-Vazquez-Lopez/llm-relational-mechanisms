"""Checks: forktest reproduces the paper's own analyses from the saved runs, plus synthetic sanity cases.
Run from the project root:  python -m pytest -q forktest/tests"""
import json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import forktest as ft

ROOT = os.environ.get('FORKTEST_LOGS', os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', 'reports', 'fork_tests', 'logs'))


def _exit(d, cap=5800):
    for line in open(f'{d}/eval.jsonl'):
        r = json.loads(line)
        if r['copy_acc'] >= 0.80: return r['step']
    return cap + 100


def test_reproduces_e6():  # RESULTS_E6.md: rank-ICC 0.992, p = 0.0001, run-specific clock
    base = f'{ROOT}/e6/fork'
    parents = json.load(open(f'{base}/parents.json'))['parents']
    res = {p: {f'c{k}': _exit(f'{base}/s{p}/c{k}') - 2200 for k in range(6)} for p in parents}
    out = ft.timing_test(res, [f'c{k}' for k in range(1, 6)])
    assert out['icc'] == 0.992 and out['p'] == 0.0001 and out['verdict'] == 'state'


def test_reproduces_e7_reinit():  # RESULTS_E7.md: reinit1 resets the clock (rho 0.01), lrbump shortens 12/12
    e6, e7 = f'{ROOT}/e6/fork', f'{ROOT}/e7/B'
    parents = range(101, 113)
    res = {p: {**{f'ctl{k}': _exit(f'{e6}/s{p}/c{k}') - 2200 for k in (1, 2, 3)},
               **{f'{i}{k}': _exit(f'{e7}/s{p}/{i}/c{k}') - 2200 for i in ('lrbump', 'reinit1') for k in (1, 2, 3)}}
           for p in parents}
    ctl = ['ctl1', 'ctl2', 'ctl3']
    lr = ft.intervention_test(res, ctl, ['lrbump1', 'lrbump2', 'lrbump3'])
    ri = ft.intervention_test(res, ctl, ['reinit11', 'reinit12', 'reinit13'])
    assert lr['effect'] == 'shortens' and lr['shorter'] == 12
    assert ri['clock'] == 'reset' and abs(ri['rho']) < 0.1


def test_memoryless_synthetic():
    rng = random.Random(1)
    res = {p: {f'c{k}': rng.expovariate(1 / 500) for k in range(5)} for p in range(12)}
    assert ft.timing_test(res, [f'c{k}' for k in range(5)], n_perm=2000)['verdict'] in ('memoryless', 'partial')


def test_event_rules():
    data = {p: {'r1': True, 'r2': True, 's1': False, 's2': False, 's3': False} for p in range(16)}
    assert ft.event_test(data, ['r1', 'r2'], ['s1', 's2', 's3'])['verdict'] == 'data-triggered'
    state = {p: {k: True for k in ('r1', 'r2', 's1', 's2', 's3')} for p in range(16)}
    assert ft.event_test(state, ['r1', 'r2'], ['s1', 's2', 's3'])['verdict'] == 'state-determined'


def test_binom():
    assert abs(ft.binom_two_sided(0, 12) - 2 / 4096) < 1e-12
