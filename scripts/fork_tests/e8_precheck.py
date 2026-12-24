"""E8 pre-check (approved 24 Dec 2026): when does copying appear in each PolyPythias-14M seed?

Streams one public checkpoint at a time (EleutherAI/pythia-14m[-seedN], revision stepS, pytorch_model.bin, ~53 MB),
loads it as plain weights (weights_only=True), measures copy accuracy, deletes the file.
Copy probe as in E5/E6: 256 random token strings of length 48 (token ids 1000-20000), repeated twice;
accuracy of next-token predictions on the second copy. Also reports first-copy accuracy as a baseline.
Output: runs/e8/precheck.jsonl (one line per seed x step). Skips pairs already done.
"""
import json, os, subprocess, sys, urllib.request
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f'{HERE}/runs/e8'; os.makedirs(OUT, exist_ok=True)
TMP = os.environ.get('E8_TMP', 'e8tmp'); os.makedirs(TMP, exist_ok=True)
STEPS = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else '512,1000,2000,4000,8000,143000').split(',')]
SEEDS = [int(x) for x in os.environ.get("E8_SEEDS", "0,1,2,3,4,5,6,7,8,9").split(",")]
repo = lambda s: 'EleutherAI/pythia-14m' + ('' if s == 0 else f'-seed{s}')

cfg_path = f'{TMP}/config.json'
if not os.path.exists(cfg_path):
    urllib.request.urlretrieve('https://huggingface.co/EleutherAI/pythia-14m/raw/main/config.json', cfg_path)
cfg = GPTNeoXConfig.from_json_file(cfg_path)
g = torch.Generator().manual_seed(12345); s = torch.randint(1000, 20000, (256, 48), generator=g)
P = torch.cat([s, s], 1)
done = set()
res = f'{OUT}/precheck.jsonl'
if os.path.exists(res):
    for line in open(res): r = json.loads(line); done.add((r['seed'], r['step']))

for sd in SEEDS:
    for st in STEPS:
        if (sd, st) in done: continue
        f = f'{TMP}/w.bin'
        url = f'https://huggingface.co/{repo(sd)}/resolve/step{st}/pytorch_model.bin'
        rc = subprocess.run(['curl', '-sfL', '--retry', '6', '--retry-delay', '30', '--retry-all-errors', '-o', f, url]).returncode
        if rc: print('download failed', sd, st, flush=True); continue
        sdict = torch.load(f, map_location='cpu', weights_only=True); os.remove(f)
        m = GPTNeoXForCausalLM(cfg); missing = m.load_state_dict(sdict, strict=False); m.eval()
        with torch.no_grad(): lg = m(P).logits
        pred = lg[:, :-1].argmax(-1); tgt = P[:, 1:]
        second = (pred[:, 47:] == tgt[:, 47:]).float().mean().item()
        first = (pred[:, :47] == tgt[:, :47]).float().mean().item()
        r = dict(seed=sd, step=st, copy_acc=round(second, 4), first_acc=round(first, 4),
                 missing=len(missing.missing_keys))
        open(res, 'a').write(json.dumps(r) + '\n'); print(r, flush=True)
