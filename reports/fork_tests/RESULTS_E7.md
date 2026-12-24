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

## Part A: when is the clock set? (running)
