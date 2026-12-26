# E7 results (24 Dec 2026). Plan and pre-stated readings: EXPERIMENTS_PLAN.md, E7.

## Part B: can a stuck run be moved? (induction task, 12 E6 parents forked at step 2,200, 3 children each)

Remaining steps to exit, median of 3 children (control = E6 children c1-c3 on the same data seeds):

| parent | control | optimiser reset | weight noise | LR x3 for 500 steps | re-init layer 1 |
|---|---:|---:|---:|---:|---:|
| s101 | 1800 | 1900 | 1800 | 700 | 1400 |
| s102 | 1300 | 1300 | 1300 | 500 | 1400 |
| s103 | 1100 | 1300 | 1200 | 500 | 1600 |
| s104 | 1600 | 1700 | 1600 | 600 | 1400 |
| s105 | 600 | 700 | 700 | 300 | 1300 |
| s106 | 800 | 800 | 800 | 300 | 1400 |
| s107 | 500 | 600 | 500 | 200 | 1600 |
| s108 | 300 | 400 | 300 | 200 | 1200 |
| s109 | 600 | 700 | 600 | 300 | 1700 |
| s110 | 600 | 700 | 600 | 300 | 1500 |
| s111 | 1300 | 1400 | 1300 | 500 | 1600 |
| s112 | 1000 | 1100 | 1000 | 400 | 1500 |

| intervention | median change | shorter / longer | sign p | clock kept (Spearman rho vs control) | pre-stated reading |
|---|---:|---|---:|---:|---|
| optimiser reset | +100 | 0 / 10 | .002 | 0.99 | does not shorten (lengthens slightly); keeps clock |
| weight noise (0.1 RMS) | 0 | 0 / 2 | .50 | 0.99 | no effect; keeps clock |
| **LR x3 for 500 steps** | **-550** | **12 / 0** | **.0005** | 0.98 | **shortens the plateau; keeps clock** |
| **re-init first attention layer** | +550 | 2 / 10 | .039 | **0.01** | **resets the clock** (does not shorten overall) |

Reading: the run-specific delay is carried by the weights, not by Adam's moments (resetting them keeps the clock),
and specifically by the first attention layer (re-initialising it erases the parent's timing: all children then
take 1,200-1,700 steps). A brief learning-rate increase runs the same clock faster. Exploratory interpretation,
not pre-stated: re-initialising layer 1 helps only the slowest parents (s101, s104), so it is a targeted reset
for runs that are far from exit, cheaper than a fresh restart (pilot median exit 3,100 steps).

## Part A: when is the clock set? (12 parents retrained on their own data, forked at 500, 1,000, 1,500; 5 children each)

| fork step | rank-ICC of remaining time | permutation p | median remaining steps | reading |
|---:|---:|---:|---:|---|
| 500 | 0.759 | .0001 | 2,700 | state |
| 1,000 | 0.959 | .0001 | 2,100 | state |
| 1,500 | 0.983 | .0001 | 1,600 | state |
| 2,200 (E6) | 0.992 | .0001 | | state |

Pre-stated reading: the earliest fork step tested (500, i.e. 300 steps after warm-up) already passes the state
rule, so the clock is **set almost from the start** of training, long before the plateau is visible.

Exploratory, not pre-stated: per-parent median exit step, compared with the E6 forks at 2,200 (Spearman over 12
parents): fork 500 rho 0.82 (p .001); fork 1,000 rho 0.99; fork 1,500 rho 0.99. Exit steps range 2,500-4,000.
So the ranking of parents is mostly fixed by step 500 and fully fixed by step 1,000, about a third of the way to
the typical exit. Children forked at 500 still differ more (ICC 0.76), so some of the timing is still open then.
Per-parent table: runs/e7/A (exit step = median of 5 children).

| parent | f500 | f1000 | f1500 | f2200 |
|---|---:|---:|---:|---:|
| s101 | 3300 | 4000 | 4000 | 4000 |
| s102 | 3300 | 3500 | 3500 | 3500 |
| s103 | 3500 | 3300 | 3400 | 3300 |
| s104 | 3300 | 3900 | 3700 | 3800 |
| s105 | 2800 | 2800 | 2900 | 2800 |
| s106 | 3200 | 3000 | 3000 | 2900 |
| s107 | 3000 | 2700 | 2700 | 2700 |
| s108 | 2700 | 2500 | 2500 | 2500 |
| s109 | 2800 | 2900 | 2800 | 2800 |
| s110 | 3000 | 2800 | 2800 | 2800 |
| s111 | 3500 | 3500 | 3400 | 3500 |
| s112 | 3300 | 3200 | 3200 | 3200 |

Combined reading (E7): the delay is decided early (by ~1,000 steps), lives in the first attention layer's weights,
not in Adam's state, and a short learning-rate increase runs the same clock faster.
