# E1 results: continuing the 19 stuck origins runs (51.2k → 102.4k updates)

Run 22–23 Dec 2026, as fixed in `EXPERIMENTS_PLAN.md` (E1). Source: `runs/continuation/all.log` and
`runs/continuation/runs/<model>/step*.json`. Exit = first checkpoint (every 3,200 updates) with C_query ≥ 0.90.

**Primary outcome: 15 of 19 exited.** Prediction was ~15 (13–17); the pre-stated rule (≥ 11) reads this as
consistent with a single population of late learners.

| Model | Exit (updates) | C at 102.4k |
|---|---:|---:|
| i38102_d39103, i38104_d39101, i38106_d39102 | 54,400 | 1.00 |
| i38101_d39107, i38107_d39108, i38108_d39102 | 57,600 | 1.00 |
| i38104_d39105 | 60,800 | 1.00 |
| i38103_d39103, i38107_d39107 | 64,000 | 1.00 |
| i38106_d39104 | 67,200 | 1.00 |
| i38105_d39106 | 70,400 | 1.00 |
| i38106_d39105 | 73,600 | 1.00 |
| i38101_d39102 | 76,800 | 0.965 |
| i38103_d39104 | 80,000 | 1.00 |
| i38106_d39106 | 89,600 | 0.969 |
| i38101_d39104, i38103_d39101, i38105_d39102, i38105_d39105 | not exited | 0.00 (collapsed ≥ 0.97, event mass ≥ 0.999) |

**Secondary (descriptive):**
- Interval probability 15/19 = 0.79 [Wilson 0.57, 0.91]; rate −ln(1−p)/5.12 = 0.30 per 10k (Table 1 convention),
  in line with 0.17 / 0.27 / 0.33 in the earlier intervals. Exponential MLE with midpoint exit times: 0.38 per 10k
  (≈ 0.23–0.63).
- No relapse: every exited run stays exited through 102.4k.
- Timing: 13 of 19 exited in 51.2k–76.8k, 2 of the remaining 6 in 76.8k–102.4k. Too few to tell a constant rate
  from a slowing one; the 4 remaining runs are not evidence of a trapped subgroup, but they do not exclude one.

Not yet done: Figure 1 with the continued runs appended.

**Exact cure-mixture fit (23 Dec, `survival_mixture_exact.py`, exploratory, defined after reading E1).** Per-run
interval-censored likelihood, conditional on being on the plateau at the first plateau checkpoint. Stuck fraction
MLE 0 in every set; 95% profile upper bound 0.205 (origins to 51.2k), 0.090 (origins + E1 to 102.4k), 0.090 (pooled
with replication); rate at the MLE 0.31–0.33 per 10k updates. The 4 unexited runs are 7% of 56, inside the bound.

**Figure.** `figure2_stages_e1.svg` (`make_figure2_e1.py`): stage counts to 102.4k; at 76.8k/102.4k the 45 runs
exited by 51.2k are carried forward, not re-measured. Plateau rule aligned with the analysis (collapsed ≥ 0.90; `make_figure2.py` used 0.87).
