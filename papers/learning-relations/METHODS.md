[← Paper I](README.md) · [Results](RESULTS.md) · [Evidence ledger](EVIDENCE.md) · [Reproduce](REPRODUCE.md)

# Methods

*As in the manuscript (27 December 2026). Every rule below was written in the
[plan](../../reports/fork_tests/EXPERIMENTS_PLAN.md) before the experiment it governs ran.*

## Tasks, models and the fork test

**Task 1: role binding.** A short text describes two events with four participants, e.g. *Gilda followed Lena;
Emina was thanked by Berto beside Gilda's gate.* Four questions ask for the agent or patient of either event;
voice differs between the events and is counterbalanced, and distractor mentions are added, so word order alone
does not solve it. Answers are read at the final token over the four participants. Evaluation uses held-out
participant sets and role mappings (128 sets per checkpoint). Three-block Transformers (width 96, four heads),
AdamW (lr 0.002, weight decay 0.01), 64 questions per update. Two cohorts: 16 seeds (*replication*) and 8
initialisations × 8 data orders (*origins*), trained to 51,200 updates and saved at doubling intervals. *Strict joint correctness* C: all four
answers of an item correct. A run has **exited** when C ≥ 0.90, and is on the **plateau** when, before that, event
selection is ≥ 0.95 and the model gives one answer to both role questions of an event in ≥ 90% of items.

**Task 2: induction.** Sequences of 257 random lowercase letters with a random period L ~ U{16, …, 119},
repeated to fill the context, so a fixed positional offset cannot copy them. Two-layer attention-only Transformer
(width 128, four heads, byte vocabulary), AdamW (lr 0.001, 200 warm-up steps), batch 32. Copy probe: 256 random
48-letter strings repeated twice; accuracy on the second copy. A run **exits** at the first evaluation (every 100
steps) with copy accuracy ≥ 0.80. Learning is two-stage: accuracy holds near 0.55–0.60, then jumps to ≈ 0.95.

**Fork test (both tasks).** From a parent's saved state on the plateau (weights, optimiser and random state) we
train six children: child 0 replays the parent's own data stream, children 1–5 use new data orders. Children are
evaluated on the parent's schedule and stopped one evaluation after exit, or censored at a cap. **Primary
statistic:** rank intraclass correlation (ICC) of the children's remaining time to exit, over children 1–5
(censored values tied at the top), with p from 10,000 permutations of children across parents. **Pre-stated
reading:** memoryless if ICC ≤ 0.20 and p > .05; set by the state if ICC ≥ 0.50 and p < .01; partial otherwise.

**Interventions ([Results §4](RESULTS.md#4-speed-and-order-come-apart)).** At the fork we change one thing, train three children per parent, and compare them with
three unchanged children on the same data seeds. *Does it change the wait?* Sign test over the 12 parents' medians
(p < .01). *Does it keep the order?* Spearman ρ between treated and control medians: kept if ρ ≥ 0.70, erased if
ρ ≤ 0.30. Both rules were fixed before the runs. We use *order* for which runs escape early or late, and *speed* for
how long they take overall.

## Warning signals (Results §5)

If escape time is set by the state, it should in principle be predictable from the state. We tested five
label-free signals, chosen to cover the kinds of precursor proposed for abrupt learning: representation collapse
(mean pairwise cosine of final-block states across the positions of a sequence; Gopalani & Hu, 2025), normalised
spectral entropy of the final-block readout states, attention
entropy of the readout row, gradient norm, and the cosine between gradients on two fixed training batches (a cheap
stand-in for the gradient non-commutativity of Xu, 2026, not that measure itself). They were computed at every saved checkpoint of the E3 children before exit
(999 observations, 72 children). Target: remaining time to exit. Statistic: Harrell's concordance C, with the
direction of each signal fitted on half of the parents and evaluated on the other half (pre-stated: ≥ 0.70 useful,
≤ 0.60 not predictive).

## Cohorts, code and compute

- **Role-binding cohorts.** The 16-seed replication and the 64-model origins study (8 initialisations × 8 data
  orders) come from the earlier studies of this project; see [How we got here](../../investigations/learning-to-bind/README.md)
  and its [experiment index](../../investigations/learning-to-bind/EXPERIMENTS.md). Their code and weights are at
  commit [`557b2bd`](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/tree/557b2bd) on branch
  `experiments/role-learning-origins-v0`; the fork tests import that code.
- **Induction and fork tests.** Standalone PyTorch scripts in [`scripts/fork_tests`](../../scripts/fork_tests/README.md),
  run on a laptop GPU (Apple MPS). MPS is not bit-reproducible, so the replay child is itself a minimal-noise fork.
- **Real text (E14).** One NVIDIA L40S on UPPMAX Pelle: the pilot used 19 minutes, the two test runs 33 and 10
  minutes ([RESULTS_E14](../../reports/fork_tests/RESULTS_E14.md)).
