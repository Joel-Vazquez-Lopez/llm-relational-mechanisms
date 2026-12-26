"""
E2 (EXPERIMENTS_PLAN.md): can the residual stream tell which of the event's two participants is the answer,
before the model's behaviour does?

Target b (name-free): 1 if the answer is the participant mentioned first in its event clause, computed from the
grammar (agent asked == active voice), because distractor mentions make raw word order unreliable.
Probe: logistic regression on standardised readout-position states; trained on unseen_roles_rich, tested on
unseen_quartets_rich (different quartets and names); both voices pooled. Controls: step-0 model, shuffled labels.
Behaviour on b: does the model score the answer above its event mate (role_accuracy in the study's metrics).

Output: runs/probe/probe_results.csv (one row per model x checkpoint x layer).
"""
import csv, os, sys, time
from pathlib import Path

SRC = Path(os.environ.get('ORIGINS_SRC', 'origins-src'))  # worktree of commit 557b2bd
WEIGHTS = Path(os.environ.get('ORIGINS_WEIGHTS', 'results/role_learning_origins_v0'))
OUT = Path(__file__).resolve().parent / 'runs' / 'probe'
sys.path.insert(0, str(SRC / 'scripts'))
os.chdir(SRC / 'scripts')

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
import role_learning_origins_v0 as O  # noqa: E402

TRAIN_POP, TEST_POP = 'unseen_roles_rich', 'unseen_quartets_rich'
LAYERS = ('block0', 'block1', 'block2', 'final_norm')
torch.set_num_threads(2)


def labels(a, y, vocab_inv):
    """b from word order: first mention of each pair member inside the text before <sep>."""
    mate = y.reshape(-1, 4)[:, [1, 0, 3, 2]].reshape(-1)
    b = []
    for ids, yi, mi in zip(a.tolist(), y.tolist(), mate.tolist()):
        sep = ids.index(SEP)
        text = ids[:sep]
        b.append(int(text.index(yi) < text.index(mi)))
    return np.array(b), mate


def grammar_labels(n, voice):
    """b from grammar: active -> agent first; query order per quartet: ev1 agent, ev1 patient, ev2 agent, ev2 patient."""
    out = []
    for i in range(n):
        k = i % 4
        ev_voice = voice[0] if k < 2 else voice[1]
        agent_q = k % 2 == 0
        out.append(int(agent_q == (ev_voice == 'A')))
    return np.array(out)


def states(model, a, ro):
    caught = []
    hooks = [blk.register_forward_hook(lambda m, i, o: caught.append(o)) for blk in model.blocks]
    hooks.append(model.norm.register_forward_hook(lambda m, i, o: caught.append(o)))
    with torch.no_grad():
        z = model(a, ro)
    for h in hooks:
        h.remove()
    ix = torch.arange(len(a))
    # final_norm hook sees only the readout rows already (applied after indexing)
    feats = [c[ix, ro].numpy() for c in caught[:3]] + [caught[3].numpy()]
    return dict(zip(LAYERS, feats)), z


def main():
    global SEP
    rep, repair, p, r = O.parents()
    m, (train, training, vocab, full, small) = O.setup()
    SEP = vocab['<sep>']
    inv = {v: k for k, v in vocab.items()}
    data = {}
    for pop in (TRAIN_POP, TEST_POP):
        a = torch.cat([small[pop][v][0] for v in p.VOICES]); ro = torch.cat([small[pop][v][1] for v in p.VOICES])
        y = torch.cat([small[pop][v][2] for v in p.VOICES])
        wb, mate = labels(a, y, inv)
        g = np.concatenate([grammar_labels(len(small[pop][v][2]), v) for v in p.VOICES])
        # The word-order label is fooled by distractor mentions ("beside Emina's gate"); the grammar label is the
        # definition: within its event clause, the answer comes first iff (agent asked) == (active voice).
        print(pop, 'word-order label agrees with grammar label on', f'{(wb == g).mean():.4f}', 'of', len(g), flush=True)
        data[pop] = (a, ro, y, mate, g)
    OUT.mkdir(parents=True, exist_ok=True)
    f = open(OUT / 'probe_results.csv', 'w', newline='')
    w = csv.writer(f)
    w.writerow(['init', 'order', 'step', 'layer', 'probe_test', 'probe_train', 'shuffled_test', 'behaviour_test', 'C_query'])
    rng = np.random.default_rng(2026)
    t0 = time.monotonic()
    for i in O.INIT:
        for o in O.ORDER:
            run = f'i{i}_d{o}'
            for t in O.ARCHIVE:
                st = torch.load(WEIGHTS / run / f'step{t}.pt', map_location='cpu', weights_only=True)
                model = O.make_model(p, vocab, i, torch.device('cpu'))
                model.load_state_dict(st['model']); model.eval()
                fe, beh = {}, {}
                for pop, (a, ro, y, mate, b) in data.items():
                    fe[pop], z = states(model, a, ro)
                    ix = torch.arange(len(y))
                    chose_answer = (z[ix, y] > z[ix, mate]).numpy()
                    beh[pop] = chose_answer.mean()
                cq = st['report']['native']
                cq = np.mean([cq[pp][vv]['C_query'] for pp in (TRAIN_POP, TEST_POP) for vv in p.VOICES])
                ytr, yte = data[TRAIN_POP][4], data[TEST_POP][4]
                for layer in LAYERS:
                    sc = StandardScaler().fit(fe[TRAIN_POP][layer])
                    xtr, xte = sc.transform(fe[TRAIN_POP][layer]), sc.transform(fe[TEST_POP][layer])
                    clf = LogisticRegression(C=1.0, max_iter=2000).fit(xtr, ytr)
                    shuf = LogisticRegression(C=1.0, max_iter=2000).fit(xtr, rng.permutation(ytr))
                    w.writerow([i, o, t, layer, f'{clf.score(xte, yte):.4f}', f'{clf.score(xtr, ytr):.4f}',
                                f'{shuf.score(xte, yte):.4f}', f'{beh[TEST_POP]:.4f}', f'{cq:.4f}'])
                f.flush()
            print(run, 'done', f'{time.monotonic() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
