# E6 result: fork test on the induction task (pre-registered in EXPERIMENTS_PLAN.md, E6, 24 Dec 2026)

Pilot (8 seeds, 4,000 steps): exits 2,400 / 3,000 / 3,100 / 2,700 / 3,300 / 3,600 / 3,100 / none; CV 0.129 (≥ 0.10,
so the test proceeds). Frozen by rule: fork F = 2,200, cap 5,800 (`runs/e6/frozen.json`). Learning is two-stage:
copy accuracy sits near 0.55–0.60 for several hundred steps, then jumps to ~0.95; forks are taken on that plateau.
12 parents (seeds 101–112, none had already exited, none replaced) × 6 children; all 72 ran to exit.

Remaining steps after the fork (c0 = replay, c1–c5 = new data orders 59001–59005):

| parent | c0 | c1 | c2 | c3 | c4 | c5 |
|---|---|---|---|---|---|---|
| 108 | 300 | 300 | 300 | 300 | 300 | 300 |
| 107 | 500 | 500 | 500 | 500 | 500 | 500 |
| 105 | 700 | 600 | 700 | 600 | 600 | 600 |
| 109 | 600 | 600 | 600 | 600 | 600 | 600 |
| 110 | 600 | 600 | 600 | 600 | 600 | 600 |
| 106 | 800 | 700 | 800 | 800 | 700 | 700 |
| 112 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |
| 103 | 1,100 | 1,100 | 1,200 | 1,100 | 1,100 | 1,100 |
| 102 | 1,200 | 1,200 | 1,300 | 1,300 | 1,300 | 1,300 |
| 111 | 1,400 | 1,300 | 1,300 | 1,300 | 1,300 | 1,400 |
| 104 | 1,600 | 1,600 | 1,600 | 1,600 | 1,500 | 1,500 |
| 101 | 1,800 | 1,800 | 1,800 | 1,800 | 1,800 | 1,800 |

**Primary: rank-ICC 0.992, permutation p = 0.0001.** Pre-stated reading: **run-specific clock** (ICC ≥ 0.50,
p < .01). Between parents, remaining time ranges 300–1,800 steps (6×); within a parent, children differ by at most
100 steps (one evaluation interval). All 60 new-order children exited before the cap.

Notes and limits:
- Stronger than E3 (0.854): here the escape time is almost fully set by the state at the fork. Part of this may be
  the task: every batch is fresh random strings, so data orders differ less in content than in E3; the claim is
  about this setting, not a general constant.
- Resolution is the 100-step evaluation interval; many children tie exactly.
- Secondary comparison with an exponential fitted to the pilot after F was planned but is weak with 7 pilot exits;
  descriptively, the pilot's post-F exits (200–1,400) spread like the parents, not like children of one parent.
- Second task, second mechanism (induction heads, attention-only model), same pre-stated test and same reading as E3.
