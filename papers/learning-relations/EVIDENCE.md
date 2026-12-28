[← Paper I](README.md) · [Results](RESULTS.md) · [Methods](METHODS.md) · [Manuscript map](PAPER_MAP.md)

# Evidence ledger

Each experiment's decision rule was written in the [plan](../../reports/fork_tests/EXPERIMENTS_PLAN.md) before it
ran; deviations and outcomes are logged there in place. This page lists every rule with its outcome, including the
predictions that failed. Rows marked *exploratory* were not planned in advance and are not corrected for multiple
tests.

## 1. Fork tests: is the timing set by the state?

Reading for every fork test: **set by the state** if rank-ICC ≥ 0.50 and p < .01; **memoryless** if ICC ≤ 0.20 and
p > .05; **partial** otherwise (10,000 permutations of children across parents).

| Study | Setting | Outcome | Reading | Source |
|:--|:--|:--|:--|:--|
| E3 | Role binding, 12 parents × 6 children, fork at 25,600 | ICC 0.854, p = .0001 | **State** | [RESULTS_E3](../../reports/fork_tests/RESULTS_E3.md) |
| E3, secondary | Parent's own timing predicts its children's (bar ρ 0.6) | ρ = 0.61, p = .034 | Met narrowly | [RESULTS_E3](../../reports/fork_tests/RESULTS_E3.md) |
| E6 | Induction; fork step and cap from an 8-seed pilot (needs CV ≥ 0.10) | Pilot CV 0.13; ICC 0.992, p = .0001 | **State** | [RESULTS_E6](../../reports/fork_tests/RESULTS_E6.md) |
| Seed audit, *exploratory* | Parents drawn as pre-stated; children k = 1–5 of every parent share five data streams | Draw reproduces the 12 E3 parents; no E6 seed replaced; no stream fast or slow (p = .70, .11) | Streams do not create the agreement | [RESULTS_SEEDS](../../reports/fork_tests/RESULTS_SEEDS.md) |
| E7 A / E13 | Induction, forks at steps 0, 200, 500, 1,000, 1,500 | 0.42, 0.45, 0.76, 0.96, 0.98 | Partial, partial, state, state, state | [RESULTS_E7](../../reports/fork_tests/RESULTS_E7.md), [RESULTS_E10b_E13](../../reports/fork_tests/RESULTS_E10b_E13.md) |

## 2. Pooled exits (role binding)

| Study | Pre-stated prediction | Outcome | Reading | Source |
|:--|:--|:--|:--|:--|
| E1 | About 15 of the 19 runs still on the plateau at 51.2k exit by 102.4k; ≥ 11 = late learners, ≤ 5 = trapped subgroup | 15 of 19 | **Late learners** | [RESULTS_E1](../../reports/fork_tests/RESULTS_E1.md) |
| Exit rate | Constant-rate fit; mixture with a never-exiting subgroup | 0.30 per 10k [0.21, 0.41]; subgroup 0% (upper bound 9%) | No stuck subgroup | [RESULTS_E1](../../reports/fork_tests/RESULTS_E1.md) |

## 3. Interventions: what changes the wait and the order?

Rules: a change **shortens** or **lengthens** the wait if the sign test over the 12 parents' medians gives p < .01;
the order is **kept** if Spearman ρ with unchanged children ≥ 0.70, **erased** if ρ ≤ 0.30.

| Study | Change at the fork | Wait (sign p) | Order (ρ) | Reading |
|:--|:--|:--|:--|:--|
| E7 B | Learning rate ×3 for 500 steps (induction) | −550, 12/0 (.0005) | 0.98 | **Shortens**, order kept |
| E7 B | Reset optimiser state | +100, 0/10 (.002) | 0.99 | Lengthens slightly, order kept |
| E7 B | Weight noise (0.1 RMS), once | 0, 0/2 (.50) | 0.99 | No effect, order kept |
| E7 B | Re-initialise attention layer 1 | +550, 2/10 (.039) | **0.01** | No clear effect on the wait, **order erased** |
| E11 | ... only where it attends (QK) | +150, 3/8 (.23) | 0.96 | No clear effect, order kept; **predicted to erase: failed** |
| E11 | ... only what it writes (OV) | +250, 1/10 (.012) | 0.96 | No clear effect, order kept; predicted to keep: met |
| E11 | Re-initialise attention layer 2 | +750, 0/12 (.0005) | 0.90 | Lengthens, order kept |
| E10 | More repeats per sequence | −300, 10/1 (.012) | 0.94 | No clear effect (narrowly), order kept; **predicted to shorten: not met by the rule** |
| E10 | Fewer repeats per sequence | > cap, 0/12 (.0005) | – | Lengthens; no child exits by the cap; predicted to lengthen: met |
| E10b | Half of each batch two-copy strings | +150, 1/11 (.006) | 0.95 | Lengthens, order kept; **predicted to shorten: failed** |
| E10b | All two-copy strings | +500, 0/12 (.0005) | 0.94 | Lengthens, order kept; **predicted to shorten: failed** |
| E12 | Learning rate ×3 for 6,400 (role binding) | +15,200, 1/8 (.039) | 0.56 | No clear effect, order partly kept; **predicted to shorten: failed** |
| E12 | Re-initialise block 1 attention | −6,400, 9/2 (.065) | 0.66 | No clear effect, order partly kept; **predicted to erase: failed** |
| E12 | Re-initialise block 3 attention (control) | −1,600, 7/2 (.18) | 0.87 | No clear effect, order kept; predicted to keep: met |

Sources: [RESULTS_E7](../../reports/fork_tests/RESULTS_E7.md), [RESULTS_E10_E11](../../reports/fork_tests/RESULTS_E10_E11.md),
[RESULTS_E10b_E13](../../reports/fork_tests/RESULTS_E10b_E13.md), [RESULTS_E12](../../reports/fork_tests/RESULTS_E12.md).
An earlier version of the two-copy condition that trained on exactly the probe's period appeared to help (−800
steps); it let models pass the probe with a fixed offset and is excluded.

## 4. Can the timing be read?

| Study | Rule | Outcome | Reading | Source |
|:--|:--|:--|:--|:--|
| E4 | Five label-free signals; held-out concordance ≥ 0.70 useful, ≤ 0.60 not predictive | Best 0.63 (spectral entropy, 0.53 / 0.72 across halves) | **None useful** | [RESULTS_E4](../../reports/fork_tests/RESULTS_E4.md) |
| E4, run-normalised | *Exploratory*, defined after the result | Medians ≤ 0.56 | None useful | [RESULTS_E4](../../reports/fork_tests/RESULTS_E4.md) |
| Weight norm | *Exploratory* | ρ −0.33 to −0.64 across fork steps (lowest p .03, uncorrected) | Weak | [RESULTS_BUDGET](../../reports/fork_tests/RESULTS_BUDGET.md) |
| E2 | Linear role probes at participants' positions | 0.69 untrained, 0.60 on the plateau, 0.86 at the jump | No hidden binding | [RESULTS_E2](../../reports/fork_tests/RESULTS_E2.md) |

## 5. Real text: can the question be tested there?

| Study | Gate | Outcome | Reading | Source |
|:--|:--|:--|:--|:--|
| E5 | Pilot exits at copy accuracy ≥ 0.80; CV ≥ 0.10 | No seed reached 0.80 (chance 0.03–0.04 to 40k steps) | **Stopped** | [EXPERIMENTS_PLAN §E5](../../reports/fork_tests/EXPERIMENTS_PLAN.md) |
| E8 | *Exploratory* pre-check on public Pythia-14M seeds | Copying starts in the same window in all seeds | No spread to test | [RESULTS_E8_PRECHECK](../../reports/fork_tests/RESULTS_E8_PRECHECK.md) |
| E14 pilot | All 16 seeds reach onset; onset CV ≥ 0.20; a real rise ≥ 0.20 | 0/16 onsets; all three checks fail | **Stopped** | [RESULTS_E14](../../reports/fork_tests/RESULTS_E14.md), [gate.json](../../reports/fork_tests/logs/e14/pilot/gate.json) |
| E14 test runs | *Exploratory*: 1B tokens; three probes at 0.5B tokens | No jump on any probe | No usable event | [RESULTS_E14](../../reports/fork_tests/RESULTS_E14.md) |

## Also exploratory

The previous-token head scores in Results §3, the agreement between fork steps (ρ = 0.99 from 1,000; 0.82 from
500) and the design-size re-analysis in Results §7.
