"""Rebuild replication_table.txt from the archived per-checkpoint reports (read-only: git show at a pinned commit).
Run from the repository root:  python3 scripts/fork_tests/extract_replication_table.py
"""
import json, subprocess, statistics as st
C = "9c7146f88f96ad1c38de179c4ca8c3f26ebf1702"
for seed in range(27101, 27117):
    for step in (6400, 12800, 25600, 51200):
        d = json.loads(subprocess.run(["git", "show", f"{C}:reports/role_mechanism_replication_v0/per_checkpoint/seed{seed}_step{step}.json"],
                                      capture_output=True, text=True, check=True).stdout)
        g = [d["native"][p][v] for p in ("unseen_roles_rich", "unseen_quartets_rich") for v in ("AP", "PA")]
        pair = lambda k: st.mean((x["event1_pair_classes"][k] + x["event2_pair_classes"][k]) / 2 for x in g)
        print(seed, step, f"C_query={st.mean(x['C_query'] for x in g):.4f}", f"acc4={st.mean(x['accuracy4'] for x in g):.4f}",
              f"collapsed={pair('collapsed'):.4f}", f"reversed={pair('reversed'):.4f}", f"wrong_event={pair('wrong_event_name'):.4f}", d.get("category", ""))
