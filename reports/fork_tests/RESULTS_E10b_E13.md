# Results: E10b (targeted data without the probe confound) and E13 (is the clock in the initialisation?)

Run 25 Dec 2026 on the laptop (MPS) as planned in EXPERIMENTS_PLAN.md, fifth round; exploratory. Raw output:
runs/e13/analyse.out.

## E10b

Fork at step 2,200 of the 12 E6 parents, 3 children each (data seeds 59001-59003), cap 5,800; control = E6
children c1-c3. Two-copy rows: random string of length L ~ U{16..119} excluding 40..56, repeated once, then fresh
random fill; the probe's period (48) is never trained.

| arm | data | median change in remaining steps | shorter / longer (of 12) | sign test p | clock (rho) | censored |
|---|---|---:|---|---:|---|---:|
| T1_half | half of each batch two-copy | +150 | 1 / 11 | .0063 | kept (0.95) | 0 of 36 |
| T2_all | every row two-copy | +500 | 0 / 12 | .0005 | kept (0.94) | 3 of 36 |

**Prediction not met.** Both arms *lengthen* the time to escape, the opposite of the prediction (both shorten),
and both keep the parents' order. So E10's D3 shortening (-800 steps) came from training at the probe's period, as
suspected, and with that confound removed, data that looks like the probe's structure slows escape in this setting.
On the question that mattered, the clock is not reset by targeted data (rho 0.94-0.95), which supports
"data sets the rate, the state sets the rank". Why two-copy data slows escape is not tested here; one candidate is
that it removes the ordinary rows that train the previous-token head.

## E13

Each of the 12 E6 seeds restarted from its own initialisation with 5 data streams (59001-59005), forked at step 0
and, separately, at step 200 after training on its own stream; 120 runs to exit, cap 5,800. Rank-ICC over the 5
children, 10,000 permutations.

| fork step | ICC | p | pre-stated verdict | exploratory: rho of median exit with the 2,200-fork exit |
|---:|---:|---:|---|---|
| 0 | 0.415 | .0003 | partial | 0.83 (p .0009) |
| 200 | 0.445 | .0001 | partial | 0.65 (p .022) |

With E7 A (ICC 0.76 at step 500, 0.96 at 1,000, 0.98 at 1,500), the timing is **partly in the initialisation**:
about 0.42 of the rank variance is fixed by the initial weights alone (significant, but below the 0.50 threshold
for "largely"), it barely moves by step 200, and it rises to 0.76 by step 500 and near 1 by step 1,000. Neither
pre-stated extreme holds: unlike stability to SGD noise in Frankle et al. 2020, part of the timing is present at
initialisation; unlike a fully inherited clock, the first 500-1,000 steps of data write most of the rest.
Exploratory: a seed's median exit from step 0 already correlates with its exit after the 2,200-step fork
(rho 0.83).

## What this adds to Paper I

- The ordering of runs (which escape early) survives data changes that move the rate: E10 D1, E10b T1/T2, E11 LR.
- The order is partly fixed at initialisation (ICC 0.42) and mostly fixed by step 500-1,000.
- Targeted "probe-like" data does not rescue stuck runs here; the apparent rescue in E10 D3 was a probe confound.
