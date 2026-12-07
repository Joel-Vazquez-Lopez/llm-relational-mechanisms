"""Development-only C3 selection control: same failing-question refit on correct/wrong items.

Uses stored unpatched next-token correctness, not generation correctness. No model inference.
Within-(base item, recipient slot) OLS on order, function, role. The source-slot nuisance is
collinear with order for an agent-only subset and is omitted, as in the released fitter.
2,000 paired name-pair-family bootstrap draws, seed 2026. All seven frozen role layers.
"""
from collections import defaultdict
import argparse
import csv
import json
from pathlib import Path
import random

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'papers/order-to-role'
CONFIG = [('Gemma', 'google__gemma-4-31B-it', 28), ('Qwen3.8', 'Qwen__Qwen3.8-27B', 29),
          ('phi-4', 'microsoft__phi-4', 15), ('OLMo', 'allenai__Olmo-3.1-32B-Instruct', 18),
          ('Granite', 'ibm-granite__granite-4.2-30b', 37),
          ('Llama 3.3 70B', 'meta-llama__Llama-3.3-70B-Instruct', 34),
          ('Qwen2.5 72B', 'Qwen__Qwen2.5-72B-Instruct', 48)]


def moments(records, li, families):
    groups = defaultdict(list)
    for r in records:
        groups[r['base_id'], r['k']].append(r)
    index = {f: i for i, f in enumerate(families)}
    aa, bb = np.zeros((len(families), 3, 3)), np.zeros((len(families), 3))
    full_x, full_y = [], []
    for g in groups.values():
        x = np.array([[r['x'][c] for c in ['order', 'function', 'role']] for r in g], float)
        y = np.array([r['y'][li] for r in g], float)
        x -= x.mean(0); y -= y.mean()
        f = index[g[0]['family_id']]
        aa[f] += x.T @ x; bb[f] += x.T @ y
        full_x.extend(x); full_y.extend(y)
    estimate = np.linalg.solve(aa.sum(0), bb.sum(0))
    # Independent least-squares computation verifies grouped sufficient statistics.
    direct = np.linalg.lstsq(np.array(full_x), np.array(full_y), rcond=None)[0]
    assert np.allclose(estimate, direct, atol=1e-8)
    return aa, bb, estimate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT/'results')
    parser.add_argument('--out', type=Path, default=BASE/'results/tables')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    out = []
    for model, slug, layer in CONFIG:
        files = sorted(args.results.glob('otr03_' + slug + '_dev_aq_*.json'))
        assert len(files) == 1, (model, files)
        path = files[0]; data = json.loads(path.read_text()); li = data['layers'].index(layer)
        recs = [r for r in data['records'] if r['role_asked'] == 'agent']
        assert all(isinstance(r.get('base_correct'), bool) for r in recs)
        families = sorted({r['family_id'] for r in recs})
        rng = random.Random(2026)
        weights = np.array([[sum(j == i for j in draw) for i in range(len(families))]
                            for draw in [[rng.randrange(len(families)) for _ in families] for _ in range(2000)]], float)
        estimates, boots, counts = {}, {}, {}
        for label, correct in [('correct', True), ('wrong', False)]:
            subset = [r for r in recs if r['base_correct'] is correct]
            aa, bb, est = moments(subset, li, families)
            boot = np.linalg.solve(np.einsum('bf,fij->bij', weights, aa), (weights @ bb)[..., None])[..., 0]
            estimates[label], boots[label] = est[2], boot[:, 2]
            counts[label] = len({r['base_id'] for r in subset})
        row = dict(model=model, layer=layer, n_families=len(families), n_correct_bases=counts['correct'],
                   n_wrong_bases=counts['wrong'], source=str(path.resolve().relative_to(ROOT)) if path.resolve().is_relative_to(ROOT) else str(path.resolve()), seed=2026, n_boot=2000)
        for label in ['correct', 'wrong']:
            lo, hi = np.percentile(boots[label], [2.5, 97.5])
            row['role_' + label] = float(estimates[label]); row[label + '_lo'] = float(lo); row[label + '_hi'] = float(hi)
        lo, hi = np.percentile(boots['correct'] - boots['wrong'], [2.5, 97.5])
        row.update(correct_minus_wrong=float(estimates['correct'] - estimates['wrong']), difference_lo=float(lo), difference_hi=float(hi))
        out.append(row)
        print(model, 'correct', round(row['role_correct'], 3), 'wrong', round(row['role_wrong'], 3), flush=True)
    target = args.out / 'c3_selection_control_dev.csv'
    with target.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0])); writer.writeheader(); writer.writerows(out)


if __name__ == '__main__':
    main()
