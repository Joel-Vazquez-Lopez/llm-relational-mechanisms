[← Model Linguistics](../../README.md) · [Research history](../../investigations/README.md) · [Paper II](../order-to-role/README.md)

# Paper I · Is Escaping a Plateau Luck?

### Forking Training Runs of Small Transformers

**Status, 28 December 2026.** The manuscript is final and being prepared for arXiv:
[PDF](manuscript/paper.pdf) · [LaTeX source](manuscript/). Every experiment had its prediction and decision rule
written before it ran ([plan](../../reports/fork_tests/EXPERIMENTS_PLAN.md)); failed predictions are reported as
such.

| Question | Pre-stated reading | Result |
|:--|:--|:--|
| Are pooled exits memoryless? (80 runs, role binding) | Constant rate, prediction for continued runs | **Constant rate**; prediction held (15 of 19) |
| Do copies of one stuck run escape together? Role binding | Rank-ICC ≥ 0.50, p < .01 | **0.85**, p = .0001 |
| The same on induction | Rank-ICC ≥ 0.50, p < .01 | **0.99**, p = .0001 |
| When is the timing set? (induction) | Same rule at each fork step | Partial at steps 0 and 200; **set from step 500** |
| What changes the wait or the order? (induction, 11 changes) | Sign test p < .01; order kept if ρ ≥ 0.70 | Learning rate shortens 12/12; only re-initialising layer 1 **erases the order** |
| Do the induction results carry over to role binding? | Same rules, predictions written first | **No**: no clear effect, order never erased |
| Can five simple signals read the timing? | Concordance ≥ 0.70 useful | **No signal** reaches 0.70 |
| Can real text test it? | An onset that varies across seeds | **No**: no usable event in five attempts |

## The puzzle

Small Transformers often sit on a loss plateau and then improve abruptly, at a time that differs from run to run.
Across 80 runs of a role-binding task, exits from a shared plateau occur at a constant rate with no detectable stuck
subgroup: exactly what a game of chance would produce. But a population of runs with different fixed delays can
produce the same constant rate. **Pooled exit times cannot tell the two apart.** Is a stuck run waiting for lucky
data, or is its escape time already written in its state?

## The design

Copy a run while it is stuck, give each copy a different order of future data, and ask whether the copies escape
together. If luck decides, copies of one run should escape at unrelated times. If the state decides, copies of one
run should agree with each other while runs differ.

- **Children:** from each parent's saved state (weights, optimiser and random state), child 0 replays the parent's
  own data; children 1–5 get new data orders.
- **Statistic:** rank intraclass correlation (ICC) of remaining time to exit over children 1–5, with p from 10,000
  permutations of children across parents.
- **Two tasks:** role binding (three-block Transformers asked for the agent or patient of two events) and induction
  (two-layer attention-only Transformers copying repeated random strings). → [Methods](METHODS.md)

## What we found

**1. Pooled exits look memoryless.** Among runs on the plateau, the exit rate per interval does not fall
(0.30 per 10,000 updates [0.21, 0.41]); a never-exiting subgroup is estimated at 0% (95% upper bound 9%). From that
rate we predicted that about 15 of the 19 runs still stuck at 51.2k updates would exit by 102.4k; 15 did.
→ [Results §1](RESULTS.md#1-pooled-exits-look-memoryless)

**2. Single runs are not.** Copies of one plateau state escape at similar times while runs differ widely: rank-ICC
0.854 on role binding and 0.992 on induction (both p = .0001). The two role-binding parents that never exited in
the continuation are the two whose children are mostly censored. Pooled, the children still look memoryless.
→ [Results §2](RESULTS.md#2-copies-of-one-plateau-state-escape-together)

<p align="center"><img src="results/figures/figure_fork.svg" alt="Remaining updates to exit for each child, one row per parent. A: role binding, 12 parents. B: induction, 12 parents. Children of one parent cluster; parents spread widely." width="90%"></p>

*Remaining time to exit for each child, one row per parent. A: role binding (E3). B: induction (E6). Filled dots:
new data orders; ring: replay child; triangle: censored at the cap.*

**3. The timing is set early.** Forking the same induction runs earlier, agreement between copies is 0.42 from the
initial weights alone, 0.76 at step 500 and 0.96 at step 1,000, well before exits at 2,500 to 4,000 steps and before
the previous-token heads that induction builds on have formed. → [Results §3](RESULTS.md#3-the-timing-is-set-early)

**4. Speed and order come apart.** On induction, a brief learning-rate increase shortens the wait in 12 of 12 runs
and keeps their order (ρ = 0.98); data changes move the speed, not the order; re-initialising the whole first
attention layer erases the order (ρ = 0.01), while either half of that layer keeps it. On role binding none of these
interventions has a clear effect and none erases the order. → [Results §4](RESULTS.md#4-speed-and-order-come-apart)

<p align="center"><img src="results/figures/figure_timing.svg" alt="A: agreement between copies by fork step on induction, rising from 0.42 at step 0 to 0.99 at step 2,200. B: each parent's remaining steps with and without a change at step 2,200: a learning-rate increase shortens every run and keeps the order; re-initialising the first attention layer flattens the differences between runs." width="90%"></p>

*Induction. A: agreement between copies by fork step. B: each parent's remaining steps with and without a change at
step 2,200 (median of three children).*

**5. Simple signals do not reveal it.** Five label-free warning signals fail to rank runs by remaining time (best
held-out concordance 0.63 against a 0.70 bar); neither the weight norm nor linear role probes read it either.
→ [Results §5](RESULTS.md#5-simple-signals-do-not-reveal-the-timing)

**Real text.** Five attempts to find a real-text event to fork (byte, word and BPE models on TinyStories, up to
1 billion tokens, and the public Pythia-14M seeds) found none: the small models never formed a copying mechanism,
and Pythia's seeds began copying in the same window. → [Results §6](RESULTS.md#6-attempts-on-real-text)

## Pre-stated rules and outcomes

Every decision rule, its source and its outcome, including the failed predictions on role binding and the real-text
attempts, is in the [evidence ledger](EVIDENCE.md).

## Explore

| Page | What it holds |
|:--|:--|
| [Results](RESULTS.md) | All findings with their tables |
| [Methods](METHODS.md) | Tasks, models, exit rules, the fork test, interventions, signals |
| [Evidence ledger](EVIDENCE.md) | Each experiment's pre-stated rule, outcome and source file |
| [Manuscript map](PAPER_MAP.md) | Each manuscript section, its evidence and figure |
| [Reproduce](REPRODUCE.md) | Code, logs and commands for every table and figure |
| [Lab notebook](../../reports/fork_tests/README.md) | Plans, per-experiment results and logs, as written at the time |
| [Code](../../scripts/fork_tests/README.md) | Experiment scripts and the reusable `forktest` tool |
| [How we got here](../../investigations/learning-to-bind/README.md) | The earlier studies (stages A–F) that produced the role-binding plateau and its cohorts |

*Small models on two synthetic tasks: these are results about learning dynamics at this scale, not claims about
large language models.*
