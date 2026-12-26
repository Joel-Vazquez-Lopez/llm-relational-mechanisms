# DRAFT protocol — ROLE-PLATEAU-CONTINUATION-v0 (not frozen; for Joel to review, edit and freeze)

**Question.** Are the origins runs that are on the role-binding plateau at 51,200 updates late learners, or stuck?

**Cohort (fixed before any training).** The 14 ROLE-LEARNING-ORIGINS-v0 runs that at 51,200 have strict C_query < 5%,
conditional role probability within 0.50 ± 0.01, event mass ≥ 0.95 and ≥ 87% collapsed pairs (list in
`origins_runs.csv`, rows with exit = inf and final_rolep ≈ 0.5). The 5 runs caught mid-exit are a secondary cohort.

**Intervention.** Resume each run from `latest.pt` (51,200) with its saved AdamW state and RNG, unchanged lr/wd, and
the deterministic extension of its own data stream; continue to 102,400 updates. No new objective, no targeting.
This differs from the repair pilot's `full_ce` arm, which used a fresh optimiser.

**Measurements.** Same native metrics at every 1,600 updates on the fixed 128-quartet samples; full evaluation at
102,400.

**Primary outcome (descriptive).** Number of the 14 runs that reach strict C_query ≥ 90% by 102,400, and the update at
which each first does. Compare the exit-time distribution with the 45 runs that exited by 51,200.

**Prediction to state in advance.** If plateau exits are a single stochastic process with a roughly constant hazard,
a substantial share of the 14 should exit within another 51,200 updates (the cohort's exit counts per doubling were
2 → 15 → 28). If most stay at role probability 0.500 throughout, the plateau is absorbing for them, which would point
to a different explanation (e.g. a representational dead end).

**Cost.** 14 runs × 51,200 updates on the same hardware as the origins study (~the cost of 14/64 of it).

**Do not** start until frozen and hashed like the other protocols.
