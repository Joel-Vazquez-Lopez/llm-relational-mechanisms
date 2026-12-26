[← Paper I](README.md) · [Experiment index](EXPERIMENTS.md) · [Protocols and results](../../reports/fork_tests/README.md) · [Code](../../scripts/fork_tests/README.md)

# Fork tests: is it the data or the state?

*Stage G of Paper I: experiments in development. Exploratory, not a paper and not peer reviewed; results are added
as each experiment finishes. Status as of 24 December 2026.*

## Question

Matched Transformers trained on the same task leave their learning plateau at very different times, and some
never leave it within budget (Stages A–F). Across seeds that delay looks random. But "random" can mean two different
things:

- **set by the state**: each run carries its own fate from the moment it is on the plateau, and the randomness is only
  in which state a seed happened to produce;
- **a dice roll**: any run could escape at any moment, and what decides it is the luck of the coming batches.

Seed studies cannot tell these apart, because changing the seed changes the initialisation and the data at once.
**Forking can.** Copy the full training state (weights and optimiser) on the plateau into several children, change
only the future data order, and see whether the children escape together. The same design answers practical
questions: does changing the data rescue a stuck run, and which fixes move it?

## Design

- **Children**: c0 replays the parent's own data order; c1–c5 get new data orders. Fixes (optimiser reset, weight
  noise, a short learning-rate increase, re-initialising one layer) are applied at the fork, three children each.
- **Statistic**: rank intraclass correlation (ICC) of remaining time over c1–c5, with a 10,000-permutation test.
- **Pre-stated readings** (written before each run, see the [protocols](../../reports/fork_tests/EXPERIMENTS_PLAN.md)):
  ICC ≥ 0.50 with p < .01 is **set by the state**; ICC ≤ 0.20 with p > .05 is **memoryless**; otherwise partial.
  A fix "shortens" if the sign test across parents gives p < .01; it "keeps the clock" if Spearman ρ with the
  control is ≥ 0.70 and "resets the clock" if ρ ≤ 0.30.

## Results

| Study | Setting | Result against the pre-stated reading |
|:--|:--|:--|
| **E1** | 19 stuck runs from the 64-model origins study, continued 51.2k → 102.4k updates | 15 of 19 exited (prediction ≈ 15; rule ≥ 11): consistent with one population of late learners, not a trapped subgroup. 4 still collapsed. |
| **E2** | Probes on all 64 origins models × 8 checkpoints | No hidden role information on the plateau: role at name positions 0.60, *below* untrained (0.69); jumps to 0.86 at exit (43/45 models). |
| **E3** | Fork test, role-binding task, 12 parents × 6 children | **Rank-ICC 0.854, p = .0001: set by the state.** |
| **E4** | Five published label-free warning signals on 999 plateau checkpoints | None reaches held-out C ≥ 0.70: the clock exists but these signals do not read it. |
| **E5** | Induction on real text (TinyStories, byte- and word-level, laptop scale) | Negative: induction did not form at this scale, so the fork test was not run. Reported as uninformative. |
| **E6** | Fork test, synthetic induction task, 12 parents × 6 children | **Rank-ICC 0.992, p = .0001: set by the state.** |
| **E7 B** | Four fixes applied at the fork (E6 parents) | Optimiser reset: does not help, keeps the clock (ρ 0.99). Weight noise: no effect. **Learning rate ×3 for 500 steps: shorter in 12/12, median −550 steps, p = .0005, same clock (ρ 0.98).** **Re-initialising the first attention layer: resets the clock (ρ 0.01).** |
| **E7 A** | When is the clock set (forks at steps 500, 1,000, 1,500)? | **Already at step 500 (ICC 0.76, p = .0001); 0.96 at 1,000, 0.98 at 1,500.** Parents' exit order at 1,000 matches the order at 2,200 (ρ 0.99). The delay is decided early, about a third of the way to the typical exit. |
| E11 diagnostic | Previous-token heads at the fork (no training) | Every stuck parent already has a strong previous-token head (0.79–0.93); the head forms between steps 1,000 and 1,500, after the timing is already largely set. Strongest head vs remaining time ρ −0.61 (p = .035): a lead, not a finding. [Details](../../reports/fork_tests/RESULTS_E10_E11.md). |
| E10b | Targeted two-copy data without the probe's period (fork at 2,200) | Both arms **lengthen** escape (half two-copy +150 steps, 11/12 longer, p = .006; all two-copy +500, 12/12, p = .0005) and keep the order (ρ 0.95, 0.94). Prediction (shorten) not met; E10's shortening came from the probe confound. [Details](../../reports/fork_tests/RESULTS_E10b_E13.md). |
| E13 | Is the timing in the initialisation? (5 data streams from step 0 and from step 200) | ICC 0.42 at step 0 (p = .0003) and 0.45 at 200: partial by the pre-stated rule. With E7 A (0.76 at 500, 0.96 at 1,000), the order is partly fixed by the initial weights and mostly by step 500–1,000. [Details](../../reports/fork_tests/RESULTS_E10b_E13.md). |
| E12 | The induction interventions on role binding (LR bump, reinit layer 1 or 3; 12 parents, fork at 25,600) | No arm passes the effect rule (p < .01). LR bump leans slower (+15,200 updates, 1 shorter/8 longer, p = .04, ρ 0.56); reinit layer 1 leans faster (−6,400, 9/2, p = .07, ρ 0.66); reinit layer 3 keeps the order (ρ 0.87). Unlike induction, nothing speeds escape clearly or erases the order. Predictions not met. [Details](../../reports/fork_tests/RESULTS_E12.md). |
| Budget | How small can a fork test be? (re-analysis of E6, E7 A and E13; no new training) | When the state decides strongly (ICC ≥ 0.95), 4 runs × 3 copies or 6 × 2 reach the full verdict 95–100% of the time; at ICC 0.76, 8 × 3 (97%) or 12 × 2 (92%). Near the rule's boundary small designs are undecided. A draft procedure for practitioners follows from it. [Details](../../reports/fork_tests/RESULTS_BUDGET.md), [procedure](../../reports/fork_tests/FORKTEST_PROCEDURE.md). |
| **E10** | Changed data distribution at the fork | Fewer repeats per sequence: no child exits by the cap (12/12 parents longer). More repeats: shorter in 10/11, p = .012 (just short of the rule), same order (ρ 0.94). Data changes the speed; the order stays. A third arm (half the data at the probe's own period) was confounded by design. [Details](../../reports/fork_tests/RESULTS_E10_E11.md). |
| **E11** | Re-initialise half of layer 1 | Where layer 1 looks (QK) or what it writes (OV): **each keeps the order (ρ 0.96)**; all of layer 1 erased it (E7 B). Layer 2: +750 steps in 12/12, order kept. The timing survives while either half of layer 1 is intact. |
| E8 | Pre-checks on public PolyPythias-14M checkpoints | Exploratory, no claim. Copying onset is synchronous across seeds; subject–verb agreement timing varies about 8× across seeds. A full fork at that scale is not affordable as designed. |
| E9 | Loss spikes in a small GPT trained at high learning rate: is "rewind and skip the data" justified? | Two sweeps (LR 3e-3 to 3e-1; widths 256 and 512; with and without warm-up): **no real spike** in any trained run, so the spike question is dropped, as pre-stated. [Details](../../reports/fork_tests/RESULTS_E9.md). |

**Reading so far.** Delay looks random across seeds but is fixed within a run: copies of one plateau state on new
data escape together, on two tasks. Changing or skipping data does not move it. The delay is carried by the weights,
specifically the first attention layer, not by Adam's moments. A brief learning-rate increase runs the same
clock faster.

## Open questions guiding the next experiments

1. Is the "random" delay reported across seeds in other work variance in state or in luck? Forking separates them.
2. Neither half of layer 1 carries the delay alone (E11): what in their combination does, and is it the component other work points to
   (previous-token heads; query–key alignment)?
3. Can data aimed at the skill (without the probe confound) move a stuck run's place in the order, not just its speed?
4. Does the same test apply to loss spikes, where the common fix is to rewind and skip data (E9)?
5. Does the result hold on real text at a scale where induction forms?

The analysis code is packaged as [`forktest`](../../scripts/fork_tests/forktest/forktest.py) so each new
experiment uses the same pre-stated rules; its tests reproduce E6 and E7 B from the logs in this repository.

## Current limits

Small models on synthetic tasks; induction did not form on real text at laptop scale (E5). E9 found no setting
that spikes at laptop scale. E10 and E11 are done. Where this sits in the literature: [POSITIONING.md](../../reports/fork_tests/POSITIONING.md) (the fork design
itself goes back to Frankle et al. 2020; what is new is applying it to the timing of abrupt learning). Earlier gap notes:
[NOVELTY.md](../../reports/fork_tests/NOVELTY.md); verified
references in [LITERATURE.md](../../reports/fork_tests/LITERATURE.md).
