#!/usr/bin/env python3
"""Engineering replay only: no interventions, no writes to frozen source."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import math

sys.dont_write_bytecode = True
FROZEN = '557b2bd59be1478968a1b3bf3d20619123582fa1'
DIGEST = '45d4a7e7308439572f339c0642b1df7a923eb6a1591207f29f6bd0ff1a9bb7f4'
CASES = ((38106, 39104), (38106, 39108))
START, END = 6400, 6800


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--source', type=Path, required=True)
    a.add_argument('--output', type=Path, required=True)
    args = a.parse_args()
    root, output = args.source.resolve(), args.output.resolve()
    if output.is_relative_to(root):
        raise RuntimeError('Output must be outside frozen source')
    if output.exists():
        raise FileExistsError(output)
    def git(*cmd):
        return subprocess.check_output(['git', '-C', str(root), *cmd])
    assert git('rev-parse', 'HEAD').decode().strip() == FROZEN
    assert not git('status', '--porcelain', '--untracked-files=no'), 'Tracked source changes'
    sys.path.insert(0, str(root / 'scripts'))
    import torch
    import role_learning_origins_v0 as orig
    assert torch.backends.mps.is_available()
    dev = torch.device('mps')
    rep, repair, p, _ = orig.parents()
    m, data = orig.setup()
    assert m == orig.read(orig.MANIFEST)
    assert m['protocol_digest'] == DIGEST
    train, training, vocab, _, small = data
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    def report(i, o, t):
        rel = f'reports/role_learning_origins_v0/per_run/i{i}_d{o}/step{t}.json'
        q = json.loads(git('show', f'{FROZEN}:{rel}'))
        assert (q['init'], q['order'], q['step'], q['protocol_digest'], q['pilot']) == (i,o,t,DIGEST,False)
        return q
    def compare(model, q, i, o, t, loss=None):
        rows = []
        for pop in orig.POPS:
            for voice in p.VOICES:
                observed = repair.metrics(model, small[pop][voice], dev)
                for key, expected in q['native'][pop][voice].items():
                    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
                        actual = float(observed[key])
                        assert math.isfinite(actual)
                        tol = 1e-5 + 1e-4 * abs(expected)
                        rows.append(dict(population=pop, voice=voice, metric=key, expected=expected, actual=actual, abs_error=abs(actual-expected), tolerance=tol, within_tolerance=abs(actual-expected)<=tol))
        if loss is not None:
            expected = q['mean_training_loss']
            tol = 1e-5 + 1e-4 * abs(expected)
            rows.append(dict(population='training', voice=None, metric='mean_training_loss', expected=expected, actual=loss, abs_error=abs(loss-expected), tolerance=tol, within_tolerance=abs(loss-expected)<=tol))
        failed = sum(not r['within_tolerance'] for r in rows)
        print(f'{i}/{o} step {t}: {failed}/{len(rows)} outside engineering tolerance', flush=True)
        return dict(step=t, failed=failed, comparisons=rows)
    results = []
    for i, o in CASES:
        start_time = time.monotonic()
        path = root / 'results' / 'role_learning_origins_v0' / f'i{i}_d{o}' / f'step{START}.pt'
        checksum = sha(path)
        st = torch.load(path, map_location='cpu', weights_only=True)
        assert (st['init'],st['order'],st['step'],st['protocol_digest'],st['pilot']) == (i,o,START,DIGEST,False)
        q = report(i,o,START)
        assert st['report'] == q
        model = orig.make_model(p,vocab,i,dev)
        opt = torch.optim.AdamW(model.parameters(),lr=p.old.LR,weight_decay=p.old.WD)
        model.load_state_dict(st['model'], strict=True)
        opt.load_state_dict(st['optimizer'])
        initial = compare(model,q,i,o,START)
        if initial['failed']:
            results.append(dict(init=i,order=o,checkpoint_sha256=checksum,status='initial reproduction failed; no training',checks=[initial]))
            continue
        torch.set_rng_state(st['cpu_rng'])
        torch.mps.set_rng_state(st['mps_rng'])
        trace = hashlib.sha256()
        losses = []
        checks = [initial]
        for row in orig.schedule(o,train,p.CELLS,END):
            t,_,events = row
            trace.update(orig.line(row))
            if t <= START:
                if t == START:
                    assert trace.hexdigest() == st['schedule_digest'] == q['schedule_digest']
                continue
            loss = p.old.one_update(model,opt,rep.batches(events,training,vocab),dev)
            assert math.isfinite(loss)
            losses.append(loss)
            if t in orig.STEPS:
                expected = report(i,o,t)
                assert trace.hexdigest() == expected['schedule_digest']
                checks.append(compare(model,expected,i,o,t,sum(losses)/len(losses)))
                losses.clear()
        assert sha(path) == checksum
        results.append(dict(init=i,order=o,checkpoint_sha256=checksum,status='replay completed',checks=checks,seconds=time.monotonic()-start_time))
    assert not git('status','--porcelain','--untracked-files=no')
    result = dict(study='RELATIONAL-LEARNING-COUNTERFACTUALS-v0',scope='engineering replay; retrospectively chosen cases; not causal evidence',source_commit=FROZEN,protocol_digest=DIGEST,torch_version=torch.__version__,device=str(dev),script_sha256=sha(Path(__file__)),start=START,end=END,tolerance='exploratory absolute 1e-5 + relative 1e-4; not a bitwise equivalence criterion',results=results)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    print('Saved', output, flush=True)


if __name__ == '__main__':
    main()
