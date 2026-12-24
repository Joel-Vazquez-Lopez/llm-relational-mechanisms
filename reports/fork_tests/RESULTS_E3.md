# E3 result: fork test (pre-registered in EXPERIMENTS_PLAN.md, "Second round", 23 Dec 2026)

Run 23–24 Dec 2026: 12 plateau parents × 6 children = 72 runs, all complete (`runs/fork/all.log`, no errors).
Analysis: `analyse_fork.py` (output kept in `runs/fork/analyse_fork.out`).

## Remaining time after the fork (updates after 25,600; "cens" = still on the plateau at the 76,800 cap)

| parent | c0 (replay) | c1 | c2 | c3 | c4 | c5 |
|---|---|---|---|---|---|---|
| i38104_d39104 | 3,200 | 3,200 | 3,200 | 4,800 | 3,200 | 3,200 |
| i38108_d39108 | 6,400 | 9,600 | 4,800 | 6,400 | 6,400 | 8,000 |
| i38105_d39107 | 4,800 | 8,000 | 16,000 | 6,400 | 8,000 | 9,600 |
| i38105_d39104 | 14,400 | 6,400 | 9,600 | 8,000 | 12,800 | 12,800 |
| i38102_d39107 | 20,800 | 14,400 | 14,400 | 24,000 | 12,800 | 11,200 |
| i38105_d39103 | 20,800 | 17,600 | 17,600 | 16,000 | 19,200 | 17,600 |
| i38107_d39104 | 17,600 | 12,800 | 28,800 | 25,600 | 16,000 | 19,200 |
| i38107_d39108 | 25,600 | 27,200 | 40,000 | 38,400 | 24,000 | 16,000 |
| i38107_d39103 | 46,400 | 22,400 | 32,000 | 30,400 | 41,600 | 24,000 |
| i38108_d39104 | 27,200 | cens | 12,800 | cens | 30,400 | cens |
| i38105_d39102 | cens | 35,200 | cens | cens | cens | cens |
| i38103_d39101 | cens | cens | cens | cens | cens | 48,000 |

(Rows ordered by children's median for reading; the analysis does not use this order.)

## Primary analysis (children 1–5, n = 60)

**Rank-ICC = 0.854, permutation p = 0.0001 (10,000 permutations).**
Pre-stated reading: ICC ≥ 0.50 and p < .01 → **hidden progress / run-specific state.** Children forked from the
same plateau state, on fresh data orders, exit at similar times; children of different parents do not.

## Secondary (descriptive, as planned)

- (a) Parent's original exit vs its children's median remaining time: Spearman ρ = 0.61, p = .034 (pre-stated
  support threshold ρ ≥ 0.6: met, narrowly). The parents' original exit times are known only at the 25.6k checkpoint
  grid (9 of 12 tie at "exited by 51.2k"), which limits this test.
- (b) Pooled children exited by +51.2k: 49/60 = 0.82, against 0.78 predicted by the constant rate (0.30 per 10k).
  **The pooled timing still looks memoryless.** Together with the primary result: the population-level constant
  hazard is a mixture of run-specific clocks, not a property of each run.
- (c) Replay child vs parent: consistent where comparable (the two never-exit parents: replay also censored;
  i38107_d39108, parent exit 57.6k = R 32,000, replay R 25,600). Elsewhere the parent's exit is known only as
  "≤ 51.2k" (R ≤ 25,600), and every replay R lies in that range.

## Notes and limits

- The two parents that never exited in E1 (to 102.4k) are the two with 5/6 censored children: the slow state is
  inherited by forks.
- Within-parent spread is not zero (e.g. i38108_d39104: 12.8k to censored), so data order still matters; it
  matters much less than the state at the fork.
- The test does not separate "accumulated progress" from "run-specific rate" (stated in the plan). E4 asks
  whether label-free signals read the clock.
- One task, one width (3 blocks, d = 96). Generalisation (real text: induction-head formation) is proposed, not run.
