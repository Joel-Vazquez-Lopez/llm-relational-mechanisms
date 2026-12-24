# E10 / E11 results (started 24 Dec 2026). Plan and pre-stated readings: EXPERIMENTS_PLAN.md, fourth round.

E10 (targeted data at the fork) and E11 (partial re-initialisation of layer 1): queued on the laptop after the
E9 sweep; results will be added here. Planned deviation, stated before the runs: for the partial re-inits (A1, A2)
Adam's moments are *zeroed* for the re-initialised rows rather than dropped, because the fused qkv weight has one
optimiser state for Q, K and V together.

## E11 diagnostic (no training): previous-token heads at the fork

Script: `e11_diag.py`, output `runs/e11_diag.out`. Previous-token score of a head = mean attention from position t
to t-1 on the 256 copy probes. Control remaining time = median of E6 children c1-c3 (steps after 2,200).

| parent | remaining | L1 head 0 | head 1 | head 2 | head 3 | max |
|---|---:|---:|---:|---:|---:|---:|
| s101 | 1800 | 0.632 | 0.807 | 0.088 | 0.772 | 0.807 |
| s102 | 1300 | 0.128 | 0.806 | 0.256 | 0.784 | 0.806 |
| s103 | 1100 | 0.071 | 0.477 | 0.028 | 0.841 | 0.841 |
| s104 | 1600 | 0.024 | 0.438 | 0.801 | 0.888 | 0.888 |
| s105 | 600 | 0.093 | 0.872 | 0.529 | 0.073 | 0.872 |
| s106 | 800 | 0.206 | 0.095 | 0.790 | 0.211 | 0.790 |
| s107 | 500 | 0.650 | 0.261 | 0.049 | 0.917 | 0.917 |
| s108 | 300 | 0.084 | 0.930 | 0.125 | 0.068 | 0.930 |
| s109 | 600 | 0.065 | 0.791 | 0.918 | 0.139 | 0.918 |
| s110 | 600 | 0.500 | 0.191 | 0.881 | 0.099 | 0.881 |
| s111 | 1300 | 0.069 | 0.775 | 0.031 | 0.807 | 0.807 |
| s112 | 1000 | 0.534 | 0.889 | 0.112 | 0.436 | 0.889 |

- Every parent already has a strong previous-token head at the fork (max 0.79-0.93), although none has exited.
  So on this task the plateau is not "waiting for the previous-token head"; the layer-2 step is what is missing
  (layer-2 induction score 0.30-0.34 in all parents, unrelated to remaining time: rho +0.04, exploratory).
- Strongest head vs remaining time: Spearman -0.61 (p = .035): a sharper previous-token head goes with an earlier
  exit. Mean over the four heads: +0.65 (p = .022): more attention to the previous token spread over several
  heads goes with a later exit. Neither passes p < .01 with 12 parents; both are leads, not findings.
- Exploratory, over training (E7 A parents; vs the E6 exit step): the previous-token head forms between steps
  1,000 and 1,500 (median max score 0.04 at 500, 0.09 at 1,000, 0.62 at 1,500). At 500 it does not track exit
  (rho +0.21), yet E7 A shows the timing is already largely set then (ICC 0.76). So whatever fixes the clock early
  comes *before* the previous-token head and is not its strength. E11 A1/A2 (QK vs OV re-init) test where it sits.
