# Paper I: novelty map (24 Dec 2026, for Joel's decision)

## What is already published (checked 24 Dec 2026)

| Claim | Who | Method | Forks a run? |
|---|---|---|---|
| Emergence is random across seeds (bimodal outcomes across seeds) | Zhao, Qin, Alvarez-Melis, Kakade & Saphra 2025, arXiv:2502.17356 | hundreds of seeds; LLMs with re-initialised top layers | no |
| "Emergent capabilities arise randomly" during training (Pythia, 10 seeds) | Baherwani, Chen, Qiu, Wilson & Izmailov 2026, arXiv:2606.25010 | emergence step per PolyPythias seed; attention patching | no |
| Per-seed timing is forecastable (prev-token head → induction, rho 0.977) | Howe 2026, arXiv:2609.19000 | 30 seeds, precursor rule, blind gates | no |
| Plateau delay = rare joint alignment; re-init QK restores learnability | Dong 2026, arXiv:2607.27281 | rate law; ablations; Pythia | no |
| Chimeras of two runs (norm vs direction) in grokking | Khanh 2026, arXiv:2607.06628 | swap parts between seeds | no (cross-seed) |
| Hidden progress during plateaus (sparse parity) | Barak et al. 2022, arXiv:2207.08799 | theory + measures | no |
| Plateaus shortened by more varied training tasks | Kim et al. 2024, arXiv:2410.05448 | change data from the start | no |
| Seeds: init and data order matter equally (fine-tuning) | Dodge et al. 2020, arXiv:2002.06305 | many seeds | no |
| Small perturbations early make runs diverge, less so later | Kwok et al. 2025, arXiv:2506.13234 | perturb-and-continue (final solutions, not timing) | yes, but not timing |
| PolyPythias: 10 seeds x 5 sizes, raw checkpoints every 1k steps | van der Wal et al. 2025, arXiv:2503.09543 | resource | n/a |

## The gap

Everyone above treats "random" as one thing. There are two very different kinds:
(a) the run is a lottery ticket from the start (its fate is set by its state, and the randomness is only in which
state you got), or (b) the run keeps rolling dice as it trains (any run could escape at any moment).
Seed-level studies (Zhao 2025, Baherwani 2026) cannot tell (a) from (b), because changing the seed changes
everything at once. **Only forking a run, i.e. copying its full state and changing only the future data,
separates them. Nobody has done that for the timing of abrupt learning.** We have, on two tasks: (a), strongly.

## Proposed headline

**"Random across runs, fixed within a run."** The delay before abrupt learning looks random across seeds, but
once a run is on its plateau, its escape time is fixed by its state: copies on new data escape together (role
binding 0.85, induction 0.99). Reshuffling or skipping data, the usual practitioner fix for a misbehaving run,
cannot change it.

Why useful:
1. It corrects how the "random emergence" results are read: seed variance in *when* is mostly variance in state.
2. Practical: rewinding and changing the data will not rescue a late or stuck run; what can is the E7 question.
3. Method: forking is a cheap, general test that anyone with checkpoints can run.

## Experiments, capped

Done: E1 (prediction held), E2/E3 (fork, role binding), E4 (signals; becomes a short side result), E6 (fork,
induction). E5 (failed real-text attempt) goes to limitations.
Running (laptop, approved): E7 A (when the clock is set) and B (four fixes vs restart).
Proposed, one real-scale test (needs Joel's OK and the cluster decision):
- **E8: fork test in real pretraining.** PolyPythias-14M (and 70M if affordable): for each of the 10 seeds, from
  the raw checkpoint just before its copying ability appears, continue with (i) its own data and (ii) two other
  data orders; measure when the ability appears. Same statistic as E3/E6. Pre-check first, from public weights only:
  find when copying appears in each seed (small download), and confirm the raw checkpoints really hold optimizer
  states and that the data slice for those steps can be fetched.
Nothing else. If E8 is infeasible, the paper stays on two tasks and says so.

## To verify before E8

- Raw checkpoints include Adam states (README says yes; file size fits ~14M x 14 bytes); load one to confirm.
- How to get the exact token stream for steps ~1k-5k of a seed (`EleutherAI/pile-preshuffled-seeds`).
- When copying ability appears in PolyPythias-14M / 70M seeds (some 14M seeds may never get it: Baherwani 2026).
- Compute: ~1 GPU-hour per continued run at 14M (2M tokens per step), so 10 seeds x 3 runs ~ 30-40 GPU-hours.

---

# Direction update (24 Dec 2026, after Joel: no deadline; aim for citable and for opening new research)

What tends to get cited is (1) a named distinction others start using, (2) a method others can run, (3) a resource,
(4) a mechanistic lead others chase. Paper I can have all four:

1. **The distinction: "state-set" vs "dice-roll" randomness in training.** Seed studies (Zhao 2025, Baherwani 2026)
   report that emergence timing is random; they cannot say which kind. Forking can. Anyone reporting seed variance
   can now ask which kind they have. This is the gap.
2. **The method: `forktest/`.** A small library-agnostic package: plan children, run them via a user callback,
   apply pre-stated rules (timing: state / memoryless / partial; fixes: shortens / lengthens, clock kept / reset;
   spikes: data-triggered / state-determined / transient). Checked: reproduces E6 (ICC 0.992, p = .0001) and E7 B
   (lrbump shorter 12/12; reinit1 resets the clock) from the saved runs (`forktest/tests`).
3. **The resource:** release the fork states and child logs (E3, E6, E7, E9; small: ~2.6 MB per state) so others can
   test their own precursor measures (e.g. Howe 2026's previous-token score, Dong 2026's QK alignment) against
   ground-truth remaining time with data held fixed or varied.
4. **The mechanistic lead:** the clock lives in the first attention layer's weights, not in Adam's moments
   (E7 B). This opens: which part of that layer (QK vs OV)? Is it the same component Howe and Dong point to? Does a
   layer-specific fix work? Each is a follow-up others can do with the released states.

Research questions this opens (for the discussion section, and for us later):
- Is rewind-and-skip at loss spikes justified (E9)? If spikes are state-determined, labs are skipping data for nothing.
- Do seed-variance estimates in emergence papers need re-reading as variance in state?
- Can a cheap measure at the fork predict the remaining time (turning the fork test into a forecast check)?

Scale problem, stated honestly: induction did not form on real text at laptop scale (E5). A real-text test needs a
bigger model or more data: the natural single Pelle job, only after the laptop work is complete and with Joel's OK.
