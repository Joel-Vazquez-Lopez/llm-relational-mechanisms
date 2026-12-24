"""Rebuild origins_trajectories.csv from the reports stored inside the archived ROLE-LEARNING-ORIGINS-v0 checkpoints.
Read-only. Needs torch (any Python with PyTorch).
Metric means: unseen_roles_rich + unseen_quartets_rich x AP/PA, per-checkpoint sample (128 quartets); final_full_* from
the protocol's full evaluation at 51,200."""
import torch, glob, os, re, csv, statistics as st
R = os.environ.get("ORIGINS_WEIGHTS", "results/role_learning_origins_v0")
POPS = [(p, v) for p in ("unseen_roles_rich", "unseen_quartets_rich") for v in ("AP", "PA")]
out = []
for d in sorted(glob.glob(R + "/i*_d*")):
    i, o = re.search(r"i(\d+)_d(\d+)", d).groups()
    for f in sorted(glob.glob(d + "/step*.pt"), key=lambda x: int(re.search(r"step(\d+)", x).group(1))):
        r = torch.load(f, map_location="cpu", weights_only=True)["report"]
        g = [r["native"][p][v] for p, v in POPS]
        m = lambda k: st.mean(x[k] for x in g)
        row = dict(init=i, order=o, step=r["step"], C_query=m("C_query"), acc4=m("accuracy4"), event_mass=m("event_mass"),
                   role_p=m("role_probability"), collapsed=m("both_pairs_collapsed"), event_acc=m("event_accuracy"))
        if r.get("full_final"):
            row["final_full_C_query"] = st.mean(r["full_final"][p][v]["C_query"] for p, v in POPS)
        out.append(row)
keys = ["init", "order", "step", "C_query", "acc4", "event_mass", "role_p", "collapsed", "event_acc", "final_full_C_query"]
with open("origins_trajectories.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, keys); w.writeheader(); w.writerows(out)
print(len(out), "rows")
