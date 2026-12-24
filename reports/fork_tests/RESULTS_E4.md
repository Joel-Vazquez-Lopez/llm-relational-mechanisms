# E4 result: do label-free signals read the clock? (pre-registered in EXPERIMENTS_PLAN.md, second round)

Data: 1,123 saved E3 checkpoints → `runs/fork/signals.csv` (`e4_signals.py`); 999 plateau observations
(checkpoints before exit) from 72 children of 12 parents. Analysis: `analyse_e4.py` → `runs/fork/analyse_e4.out`.
Target: remaining updates to exit (censored at 76,800). Harrell's C; direction fitted on one half of the parents,
C evaluated on the other half (both splits, and their mean). Pre-stated: C ≥ 0.70 useful; ≤ 0.60 not predictive.

## Primary (held-out C, mean of the two splits)

| signal | level | change since previous checkpoint |
|---|---|---|
| representation collapse | 0.548 | 0.489 |
| spectral entropy | 0.626 (0.531 / 0.720) | 0.532 |
| attention entropy | **0.300** (0.322 / 0.277) | 0.512 |
| gradient norm | 0.407 | 0.535 |
| gradient cosine between batches | 0.456 | 0.510 |

**Pre-stated reading: no signal reaches 0.70.** Spectral entropy (0.63) falls between the bars and is unstable
across the two splits (0.53 / 0.72); every other signal is ≤ 0.60. **The clock that E3 shows exists is not read by
any of the five published label-free signals, at the level of a held-out run.**

C values well below 0.5 (attention entropy 0.30) mean the direction fitted on one half of the parents reverses on
the other half: the signal carries information, but not in a direction that transfers across runs (below).

## Lead test (children that exit, n = 46): |z| > 2 at the last checkpoint before exit, against the child's first three plateau checkpoints

attention entropy 40/46 · spectral entropy 30/46 · collapse 27/46 · gradient norm 25/46 · gradient cosine 14/46.

Caveat (stated now, not in the plan): the last pre-exit checkpoint can already be the onset of the exit
(C_query < 0.90 but rising), so a large z there does not by itself show an *early* warning.

## Exploratory diagnosis (not pre-registered; written after reading the primary result)

Attention entropy, Harrell's C within each parent (its own children only): above 0.5 for 9 of 12 parents
(0.63–0.78 for 7 of them), so within a run, rising attention entropy goes with a shorter remaining time.
Between parents its level differs widely (0.31 to 0.96, mean over plateau checkpoints) and does not order the
parents by exit time, so a threshold fitted on some runs fails on others. Reading: **the signal tracks progress
within a run but has a run-specific baseline**. A run-normalised version (change from the run's own plateau start)
is the obvious next test; it was not pre-registered, so it would be a new, labelled analysis.

## What this means for the paper

E3 + E4 together: plateau escape *looks* memoryless across seeds (pooled timing matches the constant rate) but is
set by the state at the plateau (forks of one state exit together, rank-ICC 0.85), and standard label-free
precursors do not read that state across runs. This contrasts with the early-warning claims in the grokking
literature, which mostly rest on a few seeds and within-run trends.

## E4b (exploratory; defined in EXPERIMENTS_PLAN.md before running): run-normalised signals

Each signal minus (or divided by) its value at the fork checkpoint. Held-out C, median over 200 random 6/6 parent
splits [10th, 90th percentile]: collapse 0.43, spectral entropy 0.56 [0.30, 0.71], attention entropy 0.49
[0.38, 0.55], gradient norm 0.49, gradient cosine 0.41 (ratios the same within 0.01; `analyse_e4b.py`,
`runs/fork/analyse_e4b.out`). **Removing the run's baseline does not produce a usable early warning.** The
within-run trend of attention entropy (9/12 parents) is too small, against the noise between runs, to rank remaining
time across runs.
