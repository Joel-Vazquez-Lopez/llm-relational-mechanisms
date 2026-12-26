# E10 / E11 results (started 24 Dec 2026). Plan and pre-stated readings: EXPERIMENTS_PLAN.md, fourth round.

## E10 and E11 (12 E6 parents forked at 2,200, 3 children per arm; remaining steps, median of 3; cap 3,600)

| parent | control | D1 more repeats | D2 fewer repeats | D3 period-48 half | A1 L1 QK re-init | A2 L1 OV re-init | A3 L2 re-init |
|---|---:|---:|---:|---:|---:|---:|---:|
| s101 | 1800 | 1200 | >3600 | 100 | 1600 | 1700 | 2600 |
| s102 | 1300 | 600 | >3600 | 100 | 1200 | 1300 | 2200 |
| s103 | 1100 | 1100 | >3600 | 100 | 1300 | 1200 | 1600 |
| s104 | 1600 | 1900 | >3600 | 100 | 1300 | 1800 | 1900 |
| s105 | 600 | 300 | >3600 | 100 | 900 | 1000 | 1400 |
| s106 | 800 | 400 | >3600 | 100 | 900 | 1200 | 1900 |
| s107 | 500 | 300 | >3600 | 100 | 800 | 900 | 1000 |
| s108 | 300 | 200 | >3600 | 100 | 700 | 600 | 1000 |
| s109 | 600 | 300 | >3600 | 100 | 900 | 1100 | 1000 |
| s110 | 600 | 300 | >3600 | 100 | 900 | 900 | 1400 |
| s111 | 1300 | 1000 | >3600 | 100 | 1300 | 1400 | 2200 |
| s112 | 1000 | 700 | >3600 | 100 | 1100 | 1100 | 1400 |

| arm | median change | shorter / longer | sign p | clock (rho vs control) | pre-stated reading | prediction |
|---|---:|---|---:|---|---|---|
| D1 more repeats (periods 16-40) | -300 | 10 / 1 | .012 | kept (0.94) | no clear effect (misses p < .01 narrowly) | shortens: not met by the rule |
| D2 fewer repeats (80-119) | +2,800 (censored) | 0 / 12 | .0005 | not measurable (all 36 children censored) | **lengthens** | met |
| D3 half at period 48 | -800 | 12 / 0 | .0005 | not measurable (all exit at the first check) | shortens, **confounded** (below) | not interpretable |
| A1 layer-1 QK re-init | +150 | 3 / 8 | .23 | **kept (0.96)** | no clear effect | resets: **not met** |
| A2 layer-1 OV re-init | +250 | 1 / 10 | .012 | **kept (0.96)** | no clear effect | keeps: met |
| A3 layer-2 re-init | +750 | 0 / 12 | .0005 | kept (0.90) | **lengthens, keeps the clock** | (no prediction) |

**Readings.**
- **E11: neither half of layer 1 carries the clock alone.** Re-initialising where layer 1 attends (QK) or what it
  writes (OV) each keeps the parents' order (rho 0.96), while re-initialising all of layer 1 erased it (E7 B,
  rho 0.01). By the pre-stated rule the clock lies in their combination: the parents' timing survives as long as
  either half of layer 1 is intact. Layer 2 re-init costs time (+750 in 12/12) but keeps the order: the clock is
  not in layer 2.
- **E10: the data distribution sets the speed, and can stop the run.** Fewer repeats per sequence stops all 36
  children from exiting by the cap (copy accuracy 0.29-0.36 at step 5,800); more repeats tends to shorten
  (10 of 11 parents, p = .012, just short of the rule) while keeping the order (rho 0.94). Together with E7 B
  (LR bump: faster, same order) this supports the reading stated in the plan: data and learning rate change the
  rate; the state sets the rank. The stop under D2 is a change of task difficulty as much as of data order.
- **D3 is confounded (my design error, found on the partial results before the analysis):** its training rows
  have exactly the probe's period (48), so the model can pass the probe with a fixed offset at 48 rather than with
  general induction. Every child exits at the first evaluation. D3 does not show that targeted data repairs a
  stuck run. A clean version would aim at a period the probe never uses and score on held-out periods.
- Also note: the D1 and D2 ranges both exclude period 48, so in those arms the probe tests transfer to an unseen
  period; D2's failure could partly be a failure to transfer from long to short periods.

Planned deviation, stated before the runs: for the partial re-inits (A1, A2)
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
