[← Paper I](README.md) · [Methods](METHODS.md) · [Evidence ledger](EVIDENCE.md) · [Manuscript map](PAPER_MAP.md)

# Results

*Text, tables and numbers as in the manuscript (27 December 2026); every number comes from the result file named under each heading. Figures: [Figure 1](results/figures/figure_fork.svg), [Figure 2](results/figures/figure_timing.svg).*

## 1 Pooled exits look memoryless

*Task 1, origins and replication cohorts; continuation E1. Sources: [RESULTS_E1](../../reports/fork_tests/RESULTS_E1.md), [origins_runs.csv](../../reports/fork_tests/origins_runs.csv).*

- **Runs share one plateau.** 56 of 64 origins runs and 15 of 16 replication seeds are observed on it. The other
  eight origins runs exit between two saved checkpoints, so we cannot say whether they crossed it. On the plateau, single-answer accuracy is 50% and strict correctness 0%: the model names a participant of the right event
  for both roles. Reversed answers stay ≤ 2.1%, so a role distinction is missing rather than inverted.
- **Exit is abrupt and its timing varies.** Only 13 of 448 post-initialisation origins checkpoints lie between 5%
  and 90% C. Runs exited by 12.8k, 25.6k and 51.2k updates: 2, 17 and 45 of 64.
- **Constant rate, no stuck subgroup.** Among runs on the plateau, the exit rate per interval does not fall
  (0.26, 0.29, 0.33 per 10k updates in the origins cohort; Table 1); a constant-rate fit gives 0.30 [0.21, 0.41].
  A mixture with a never-exiting subgroup, fitted exactly to interval-censored exit times, puts that subgroup at
  0% (95% upper bound 9%).
- **A prediction held (E1).** From the constant rate we predicted that about 15 of the 19 origins runs still on the
  plateau at 51.2k would exit by 102.4k (≥ 11 = late learners; ≤ 5 = a trapped subgroup). Resumed from their saved
  state, 15 of 19 exited, at a rate of 0.30 per 10k; none relapsed.

**Table 1.** Exit rate among runs on the plateau, pooled cohorts.

| Interval (updates) | At risk | Exits | P(exit in interval) | Rate per 10k |
|---|---:|---:|---:|---:|
| 6.4k–12.8k | 19 | 2 | 0.11 [0.03, 0.31] | 0.17 |
| 12.8k–25.6k | 48 | 14 | 0.29 [0.18, 0.43] | 0.27 |
| 25.6k–51.2k | 46 | 26 | 0.57 [0.42, 0.70] | 0.33 |
| 51.2k–102.4k (continued, origins) | 19 | 15 | 0.79 [0.57, 0.91] | 0.30 |

A constant rate is what a memoryless process produces. It is also what a population of runs with different
fixed delays can produce. Pooled exit times cannot tell these apart; a fork can.

## 2 Copies of one plateau state escape together

*E3 (role binding) and E6 (induction). Sources: [RESULTS_E3](../../reports/fork_tests/RESULTS_E3.md), [RESULTS_E6](../../reports/fork_tests/RESULTS_E6.md).*

### Role binding (E3)

We drew 12 of the 35 origins runs on the plateau at 25,600 updates (fixed random draw) and forked each into six
children, capped at +51,200 updates (Figure 1A).

- **Primary: rank-ICC 0.854, permutation p = 0.0001** → set by the state (pre-stated bar 0.50).
- Between parents, children's median remaining time ranges from about 3,200 updates to beyond the cap. Within a
  parent the spread is much smaller (e.g. five of six children of one parent exit exactly 3,200 updates after the
  fork; all six children of another between 16,000 and 20,800).
- **The slow state is inherited.** The two parents that never exited in E1 (to 102.4k) are the two whose children
  are mostly censored (5 of 6 each).
- **The parent's own timing predicts its children's** (Spearman ρ = 0.61, p = .034; the pre-stated bar of 0.6 is
  met narrowly; the test is limited by the parents' coarse checkpoint grid).
- **Pooled, the children still look memoryless:** 49 of 60 exit within +51.2k, against 0.78 predicted by the
  constant rate. The population-level rate survives; it is simply not a property of each run.

Data order still matters: one parent's children range from 12,800 updates to censored. It matters much less than the
state at the fork, so we say the timing is *mostly* set, not fixed.

**Figure 1** ([figure_fork.svg](results/figures/figure_fork.svg)): remaining updates to exit for each child, one row per parent. A: role binding
(E3). B: induction (E6). Filled dots: children on new data orders; ring: replay child; triangle: censored at cap.

### The same on induction (E6)

To ask whether this is specific to role binding, we repeated the test on induction. Fork step and cap were fixed by
a pre-stated rule from an 8-seed pilot (exits 2,400–3,600 steps, 7 of 8; coefficient of variation 0.13 ≥ the 0.10
needed for a meaningful test): fork at 2,200, cap at 5,800. Twelve new parents, none exited at the fork.

- **Primary: rank-ICC 0.992, permutation p = 0.0001** (Figure 1B).
- Between parents, remaining time ranges from 300 to 1,800 steps; within a parent, children differ by at most 100
  steps, one evaluation interval. All 60 children on new data orders exit before the cap.

The effect is stronger than in task 1, plausibly because every batch here is fresh random strings, so data orders
differ less in content. The conclusion is the same: the state at the plateau largely sets the escape time.

## 3 The timing is set early

*E7 A and E13 (induction). Sources: [RESULTS_E7](../../reports/fork_tests/RESULTS_E7.md), [RESULTS_E10b_E13](../../reports/fork_tests/RESULTS_E10b_E13.md).*

We forked the same 12 induction runs at earlier steps, with five children on new data orders each time. At step 0 the
children share only their initial weights.

**Table 2** (Figure 2A). Agreement between copies by fork step (induction, 12 parents × 5 children).

| Fork step | 0 | 200 | 500 | 1,000 | 1,500 | 2,200 (§2) |
|---|---:|---:|---:|---:|---:|---:|
| Rank-ICC | 0.42 | 0.45 | 0.76 | 0.96 | 0.98 | 0.99 |
| Permutation p | .0003 | .0001 | .0001 | .0001 | .0001 | .0001 |
| Pre-stated reading | partial | partial | state | state | state | state |

- **Part of the timing is there before training.** The initial weights alone give 0.42, clearly above chance but below
  our bar for "set by the state".
- **Most of the rest is written between steps 200 and 1,000.** Runs exit at 2,500 to 4,000, so the order is settled
  about a third of the way there. Parents' median exit steps from forks at 1,000 and at 2,200 agree at ρ = 0.99
  (from 500: ρ = 0.82; exploratory).
- **This is before the previous-token heads form** (exploratory). The strongest previous-token score in the first layer
  has a median of 0.04 at step 500, 0.09 at 1,000 and 0.62 at 1,500. At step 500 it does not track exit (ρ = +0.21),
  although the timing is already largely set. The strength of these heads is therefore not where the order begins.

Later forks share more history and have less time left in which to drift apart, so some rise with fork step is
expected. The informative parts are how early the agreement is high and that it is not zero at initialisation.

## 4 Speed and order come apart

*E7 B, E10, E10b, E11 (induction) and E12 (role binding). Sources: [RESULTS_E7](../../reports/fork_tests/RESULTS_E7.md), [RESULTS_E10_E11](../../reports/fork_tests/RESULTS_E10_E11.md), [RESULTS_E10b_E13](../../reports/fork_tests/RESULTS_E10b_E13.md), [RESULTS_E12](../../reports/fork_tests/RESULTS_E12.md).*

If the state sets the timing, changing the state should change it. We applied one change at a time to the same 12
induction runs at step 2,200 (E7 B, E10, E10b, E11).

**Table 3.** Interventions at the fork (induction; 12 parents × 3 children; remaining steps against unchanged children;
Figure 2B).

| Change at the fork | Median change | Shorter / longer | Sign p | Order (ρ) | Pre-stated reading |
|---|---:|---:|---:|---:|---|
| **Training** | | | | | |
| Learning rate ×3 for 500 steps | −550 | 12 / 0 | .0005 | 0.98 | **shortens**, order kept |
| Reset optimiser state | +100 | 0 / 10 | .002 | 0.99 | lengthens slightly, order kept |
| Weight noise (0.1 RMS), once | 0 | 0 / 2 | .50 | 0.99 | no effect, order kept |
| **Weights** | | | | | |
| Re-initialise attention layer 1 | +550 | 2 / 10 | .039 | **0.01** | no clear effect on the wait, **order erased** |
| ... only where it attends (QK) | +150 | 3 / 8 | .23 | 0.96 | no clear effect, order kept |
| ... only what it writes (OV) | +250 | 1 / 10 | .012 | 0.96 | no clear effect, order kept |
| Re-initialise attention layer 2 | +750 | 0 / 12 | .0005 | 0.90 | lengthens, order kept |
| **Data** | | | | | |
| More repeats per sequence | −300 | 10 / 1 | .012 | 0.94 | no clear effect (narrowly), order kept |
| Fewer repeats per sequence | > cap | 0 / 12 | .0005 | – | lengthens; no child exits by the cap |
| Half of each batch two-copy strings | +150 | 1 / 11 | .006 | 0.95 | lengthens, order kept |
| All two-copy strings | +500 | 0 / 12 | .0005 | 0.94 | lengthens, order kept |

**A brief learning-rate increase speeds up every run and leaves the order alone.** The slowest parent goes from 1,800
to 700 remaining steps, the fastest from 300 to 200.

**The memory is in the weights, not in the optimiser.** Adam's moments can be thrown away at a cost of about 100 steps.

**The first attention layer carries it, but not in one half.** Re-initialising the whole layer removes the
differences between runs: all parents then take 1,200 to 1,700 steps, against 300 to 1,800 before. This delays most
runs and helps only the two slowest. Yet re-initialising only the half that decides where to attend, or only the half
that decides what to write, keeps the order. We predicted that the first of these would erase it; it did not. The
layer-2 result shows that the order does not simply disappear whenever attention weights are replaced.

**Data changes the speed, not the order.** In every data condition in Table 3 where children exit, the order survives (ρ ≥ 0.94).
Fewer repeats stop learning within the cap, which is a harder task as much as different data. We had predicted that
strings built like the probe would shorten the wait; they lengthened it. An earlier version of that condition did
appear to help (−800 steps), but it trained on exactly the probe's period, so models could pass the probe with a fixed
offset. We exclude it from Table 3.

**Figure 2** ([figure_timing.svg](results/figures/figure_timing.svg)), induction. A: agreement between copies (rank-ICC) by fork step (Table 2).
B: each parent's remaining steps after a fork at 2,200 with and without a change (median of three children):
learning rate ×3 for 500 steps (order kept) and re-initialised first attention layer (order erased).

### Role binding (E12)

We repeated the learning-rate and re-initialisation interventions on the 12 role-binding parents of §2, forked at
25,600 updates: learning rate ×3 for 6,400 updates (about 40% of the median remaining time), re-initialising the
attention of block 1, and of block 3 as a control, with three children each and the rules in [Methods](METHODS.md). Predictions,
written before the runs: the learning-rate increase shortens the wait and keeps the order; block 1 erases the order;
block 3 keeps it.

| Intervention (role binding) | Median change (updates) | Shorter / longer | Sign test p | ρ with control | Reading |
|---|---|---|---|---|---|
| Learning rate ×3 for 6,400 | +15,200 | 1 / 8 | .039 | 0.56 | no clear effect; order partly kept |
| Re-initialise block 1 attention | −6,400 | 9 / 2 | .065 | 0.66 | no clear effect; order partly kept |
| Re-initialise block 3 attention | −1,600 | 7 / 2 | .18 | 0.87 | no clear effect; order kept |

*Table 4. Remaining updates after the fork, median of three children per parent, against the unchanged children of
§2. Ties are parents whose children all reach the cap in both arms.*

Neither prediction about block 1 or the learning rate is met. No arm passes the effect rule (p < .01). The
learning-rate increase, which shortened every induction run, here leans the other way: 8 of the 9 untied parents wait
longer. Re-initialising block 1 leans shorter and lowers the rank correlation to 0.66, just under the threshold for
"kept" and far from the 0.01 seen on induction. Only the block-3 control behaves as predicted. One possible reason
for the learning-rate result is that ×3 on role binding means 6e-3, a larger absolute step than on induction; we did
not test this. With twelve parents these are leanings, not effects. What does carry over is the weaker claim: none of
the interventions erases a run's place in the order.

## 5 Simple signals do not reveal the timing

*E4, the weight-norm check and E2 probes. Sources: [RESULTS_E4](../../reports/fork_tests/RESULTS_E4.md), [RESULTS_BUDGET](../../reports/fork_tests/RESULTS_BUDGET.md) (weight norm), [RESULTS_E2](../../reports/fork_tests/RESULTS_E2.md), [RESULTS_PREDICT](../../reports/fork_tests/RESULTS_PREDICT.md).*

If escape time is set by the state, it should in principle be predictable from the state. We tested five
label-free signals, chosen to cover the kinds of precursor proposed for abrupt learning: representation collapse
(mean pairwise cosine of final-block states across the positions of a sequence; Gopalani & Hu, 2025), normalised
spectral entropy of the final-block readout states, attention
entropy of the readout row, gradient norm, and the cosine between gradients on two fixed training batches (a cheap
stand-in for the gradient non-commutativity of Xu, 2026, not that measure itself). They were computed at every saved checkpoint of the E3 children before exit
(999 observations, 72 children). Target: remaining time to exit. Statistic: Harrell's concordance C, with the
direction of each signal fitted on half of the parents and evaluated on the other half (pre-stated: ≥ 0.70 useful,
≤ 0.60 not predictive).

**No signal reaches 0.70** (Table 5). Spectral entropy comes closest (0.63) and is unstable across the two halves
(0.53 / 0.72). Attention entropy is informative but in opposite directions for different groups of runs (held-out
C 0.30): within a run, rising attention entropy goes with a shorter remaining time in 9 of 12 parents, but its level
differs widely between runs (0.31–0.96). Subtracting or dividing by each run's value at the fork, an exploratory
analysis defined after this result, does not help: medians over 200 random parent splits are ≤ 0.56 for every
signal.

**Table 5.** Held-out concordance with remaining time (mean of the two splits).

| Signal | Level | Change since previous checkpoint | Run-normalised (median of 200 splits) |
|---|---:|---:|---:|
| Representation collapse | 0.55 | 0.49 | 0.43 |
| Spectral entropy | 0.63 | 0.53 | 0.56 |
| Attention entropy | 0.30 | 0.51 | 0.49 |
| Gradient norm | 0.41 | 0.54 | 0.49 |
| Gradient agreement | 0.46 | 0.51 | 0.41 |

**Nor does the size of the weights** (exploratory). After Khanh et al. (2026), who derive grokking delay from the
weight norm, we correlated the squared weight norm at the fork with children's median exit on induction. A larger norm
goes weakly with an earlier exit (ρ from −0.33 to −0.64 across fork steps; the lowest p is .03, uncorrected), far from
the agreement between copies.

**No hidden binding either.** In task 1, linear probes at each participant's position for its role (agent vs
patient; trained on one held-out population, tested on another) decode role at 0.69 in untrained networks, fall to
0.60 on the plateau, and rise to 0.86 with the jump (in 43 of 45 exiting runs). Whatever carries the timing is not a
linearly decodable, unused role representation.

## 6 Attempts on real text

*E5, E8 and E14. Sources: [EXPERIMENTS_PLAN §E5](../../reports/fork_tests/EXPERIMENTS_PLAN.md), [RESULTS_E8_PRECHECK](../../reports/fork_tests/RESULTS_E8_PRECHECK.md), [RESULTS_E14](../../reports/fork_tests/RESULTS_E14.md).*

A fork test needs an abrupt event whose time varies across seeds. Each attempt below had its gate fixed before it ran
(`EXPERIMENTS_PLAN.md`); none passed, so no fork test on real text was run.

**Table B1.** Real-text attempts. Copy probes show a sequence twice and score next-token accuracy on the second copy.

| Attempt | Model and data | Training | Result |
|---|---|---|---|
| E5 | 2-layer attention-only, bytes, TinyStories valid | 8 seeds × 8k steps; 1 seed to 40k (≈330M bytes) | copy accuracy at chance (0.03–0.04); a 4,096-word variant 0.000 |
| E8 (public checkpoints) | Pythia-14M, 10 seeds | released checkpoints | copying of random tokens starts in the same 1,000-step window (2–4B tokens) in all seeds and rises gradually |
| E14 pilot | 4 layers, d = 256, BPE 8,192, TinyStories train | 16 seeds × 3k steps (49M tokens) | 0/16 onsets; gate failed on all three rules |
| E14 test run 1 (exploratory) | as pilot | 2 seeds × 61k steps (1.0B tokens) | random-token copy 0.001 (chance 0.0001); no jump |
| E14 test run 2 (exploratory) | as pilot, three probes | 1 seed × 30k steps (0.5B tokens) | frequent-token copy 0.004; repeated story text 0.55 vs 0.50 on first reading; no jump |

The models learned the text (held-out loss fell to 1.8–1.9 nats per token in the longer runs) but not to copy: a second reading of a 64-token
story passage was only 4–5 points easier than the first, and the gain grew gradually. A model with working induction
heads copies most of such a passage. In Pythia-14M copying began only after 2–4 billion tokens, a budget at which we
estimate a pilot and a fork test with 12 parents and 3 children each would cost roughly 60–100 GPU-hours. The sanity check of E5
(the same model trained on repeated random sequences learns induction with a plateau and a jump) shows that model and
probe work; it is the real-text setting that did not produce the event at this scale.

## 7 How many copies does a fork test need?

*Exploratory re-analysis of the finished induction forks. Source: [RESULTS_BUDGET](../../reports/fork_tests/RESULTS_BUDGET.md).*

We redrew smaller designs 400 times from the finished induction forks and applied the same rule.

**Table A1.** Share of smaller designs that reach the full design's verdict (runs × copies).

| Full result | 4 × 2 | 4 × 3 | 6 × 2 | 6 × 3 | 8 × 3 | 12 × 2 |
|---|---:|---:|---:|---:|---:|---:|
| ICC 0.99 (step 2,200) | 0.38 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 |
| ICC 0.96 (step 1,000) | 0.23 | 0.95 | 0.96 | 1.00 | 1.00 | 1.00 |
| ICC 0.76 (step 500) | 0.01 | 0.46 | 0.23 | 0.84 | 0.97 | 0.92 |
| ICC 0.42 (step 0, partial) | 0.63 | 0.53 | 0.64 | 0.56 | 0.55 | 0.67 |

With a strong effect, 12 to 18 copies are enough. Near the rule's boundary, small designs often disagree with the full
one, so a "partial" verdict from a small test means undecided. These figures come from induction only.
