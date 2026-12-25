# Fork tests: where we stand in the literature (checked 24 Dec 2026)

Searched arXiv/PubMed index (Firecrawl research) on: forking/branching runs; data order vs initialisation; plateau
escape and induction-head timing; per-seed emergence; layer resets and plasticity; learning-rate bumps; loss spikes;
binding in transformers. Abstracts read for all listed; full-text passages read for Baherwani 2026, Wen 2026,
Howe 2026, Sevetlidis & Pavlidis 2026.

## 1. The method is not new; what we apply it to is

| Work | What they fork / vary | Outcome measured | Relation to us |
|---|---|---|---|
| Frankle et al. 2020 (arXiv:1912.05671) | **spawn children from step k with different SGD noise** | whether children end in one linearly connected basin; stable "early in training" | The ancestor of our design. They ask *where* runs end; we ask *when* a skill appears. E7 A (when is the clock set) is the timing analogue of their instability analysis. Must cite as the origin. |
| Fort et al. 2020 (arXiv:2010.15110); Kwok et al. 2025 (arXiv:2506.13234) | perturb or respawn early | basin / distance; chaotic early phase, then stable | Same: final solution, not timing. |
| Sevetlidis & Pavlidis 2026 (arXiv:2601.21624), survey | *proposes* "branch-and-hold": fork, change one source (Adam reset, order-window swap), paired estimates | protocol and checklist, no abrupt-learning results | Closest to our tool as a method. We are an instance of their protocol on the timing of abrupt learning, with pre-stated decision rules. Do not claim to have invented forking. |

**Claim we can make:** first fork test of the *timing* of abrupt learning (plateau escape) mid-training,
separating the run's state from its future data, on two tasks. None of the papers below does this.

## 2. Seed-level work that cannot separate state from luck (our gap)

- Zhao et al. 2025 (arXiv:2502.17356): bimodal outcomes across seeds.
- Baherwani et al. 2026 (arXiv:2606.25010): emergence "arises randomly" during training. Uses the 10 Pythia seeds
  (init and data change together) and single-sample emergence times. No forks. Read in full: confirmed.
- Howe 2026 (arXiv:2609.19000): per-seed induction timing forecast from the layer-0 previous-token head (ρ 0.977);
  spread at fixed configuration only 1.31×; seeds vary init and data together. No forks.
- Hu et al. 2023 (arXiv:2308.09543): HMM over seed trajectories, "detour" states slow convergence.
- Ootani 2026 (arXiv:2607.05104); Lu 2026 (arXiv:2609.25634): grokking outcomes near the boundary flip with
  floating-point environment or repeated runs of one seed. **Contrast:** there, tiny perturbations matter; on our
  plateaus, whole new data orders do not. Different regime (grokking near a coverage boundary vs a plateau); worth
  one sentence and a check that replay reproduces timing.

## 3. Converging mechanistic evidence (our E7 result fits, and adds the causal step)

- Howe 2026: the precursor is the **layer-0** previous-token head (correlational). Our E7 B: re-initialising the
  **first attention layer** erases the run's timing (ρ 0.01) while resetting Adam does not (ρ 0.99). Causal
  support for "the clock lives in the first layer".
- Gopalani & Hu 2025 (arXiv:2506.13688): slow learning of the attention map is the bottleneck; intervening on
  attention changes plateau length. Consistent.
- Singh et al. 2024 (arXiv:2404.07129): subcircuits that must "go right"; Fu et al. 2023 (arXiv:2309.06054):
  plateaus tied to the "weights component". Consistent.
- Zhu et al. 2026 (arXiv:2605.10504): slowing upper-layer Q/K early improves pretraining. Layer-specific learning
  rates matter; motivates a layer-specific version of our LR bump.
- Resets and plasticity (Nikishin et al. 2022, arXiv:2205.07802; Frati et al. 2023, arXiv:2310.07996): resets help
  when a network has lost plasticity. Ours: resetting layer 1 *replaces* the run's clock with a fresh, roughly
  constant one (1,200–1,700 steps); helps only the slowest runs. Frame as "a reset restarts the clock", not "a reset
  fixes the run".

## 4. Data does matter, but structured data, not random reshuffles (scope our claim)

- Kotte 2026 (arXiv:2612.13412): curricula delay grokking through the *support* of recent data; replaying the whole
  set restores it. LeDoux 2026 (arXiv:2603.25047): fixed structured orders change grokking dramatically.
- Kim et al. 2024 (arXiv:2410.05448): task diversity shortens ICL plateaus (changed from the start).
- Aoyama et al. 2026 (arXiv:2511.16893): batch and context size predict induction timing; bigram statistics matter.
- **Wen et al. 2026 (arXiv:2609.33150), OLMo-3 32B:** abilities "mode-hop" during pretraining; they *hypothesise*
  "the data in each pre-training window may decide which circuits win". Tested only by continued pretraining on
  selected data subsets, not by forking on random data.
- **Our scope:** random reorders of the same distribution do not move the clock. Whether *targeted* data does is
  open, and is where our work meets Paper I's earlier targeted-repair studies (Stage E: acceleration did not
  replicate). This is the most useful next question.

## 5. Loss spikes (E9)

- Practice: rewind and skip batches (PaLM, arXiv:2204.02311); proxies at small scale (Wortsman et al. 2023,
  arXiv:2309.14322).
- Bai et al. 2025 (arXiv:2506.04805): spikes come from Adam's second-moment estimate decoupling from gradients,
  i.e. optimiser state, not data. Wang et al. 2025 (AdaGC, arXiv:2502.11034): many causes; contamination of both moments.
- **E9 adjudicates directly:** replay vs skip vs optimiser-reset children from the same pre-spike state. If Bai is
  right, skipping data does not help and the optimiser reset does. Nobody found runs this comparison.

## 6. Paper I's own field (binding)

Wu, Geiger & Millière 2025 (arXiv:2505.20896): variable binding learned in three phases with a shallow heuristic
stage; Gur-Arieh, Geva & Geiger 2025 (arXiv:2510.06182): binding mechanisms in pretrained LMs; Denning et al. 2025
(arXiv:2504.16884): thematic roles in attention heads. Role binding (E3) stays the primary task; induction is the
second, well-studied task that shows the result is not specific to binding.

## Our space, in one line

Seed studies say emergence timing is random; branching studies say runs settle early but only look at where they
end. **We show, by forking mid-plateau, that the timing is already fixed by the run's state, that it is carried by
the first attention layer and not the optimiser, and that a short learning-rate increase runs the same clock faster.**
Open, and ours to take next: does *targeted* data move the clock when random data cannot (meets Wen 2026, Kotte
2026, and Paper I's repair studies); which part of layer 1 carries it (meets Howe 2026, Gopalani & Hu 2025); and is
rewind-and-skip justified at spikes (meets Bai 2025, PaLM).

## Claims to avoid

- "We introduce forking" (Frankle 2020; Sevetlidis & Pavlidis 2026).
- "Data never matters" (Kotte 2026; LeDoux 2026; Kim 2024): say "random reshuffles of the same distribution".
- "Timing is predictable" as our contribution (Howe 2026 owns forecasting; ours is the causal source).

## Check of 25 Dec 2026 (Firecrawl paper search: fork / state vs data; seed timing; data order and early training)
Re-found everything already listed; no paper copies a stuck run into children with new data orders and tests the
escape order. Two new ones, neither a threat:
- Yu, Guo & Zhao 2026 (arXiv:2610.00394), "Forking: sudden overfitting under replay": a different phenomenon that
  uses the same word (train/validation gap at epoch boundaries under data replay). Name clash: say "fork test" and
  define it early; consider citing to avoid confusion.
- Guo, Yang & Sun 2026 (arXiv:2612.36159): theory; two data orders with identical subsequence counts can still lead to
  different limiting risk. Supports, in theory, that history beyond data statistics can matter; tangential.

## External review check (ChatGPT, pasted by Joel 25 Dec 2026), each citation verified against paper search
All six cited papers exist and say what was claimed. New to our notes:
- Chan, Zhang, Shang, Zhang & Yang 2026 (arXiv:2608.01833), "Tunneling the loss landscape". **Closest method so far.**
  Verified from the methods: train to a waiting time t_w, spawn replicas, evolve them under perturbation; full-batch
  Adam(W), no dropout, so replicas are identical without noise; probe = Gaussian parameter noise (sigma 1e-5);
  readout = Pearson correlation of replica parameters over time (glass-like ageing), not when each replica groks.
  Our distinction: future *data order* as the only source of difference (minibatch SGD), and the outcome is each
  child's escape time, ranked across parents (rank-ICC), plus interventions that change rate but keep order.
- Khanh, Hoa, Trung & Duc 2026 (arXiv:2605.18845): grokking delay as a first-passage time of the squared weight norm
  under AdamW; calibrated law, 17.7% MAPE on 26 held-out runs. Also their arXiv:2603.13331 (norm-separation delay
  law). Distinction: deterministic prediction from norm dynamics vs our conditional spread of escape time given an
  identical state. Our E10-E11 interventions do not test the norm; a reviewer may ask whether weight norm at the
  fork predicts our ranks (cheap check on saved states: no training).
- Shapira (Harvard; unpublished PDF on personal site, no venue): loss barrier between branches sharing k1 steps;
  cite as prior use of branching with a controlled shared history, outcome = connectivity.
ChatGPT did not list Howe 2026 (arXiv:2609.19000; already in NOVELTY.md): previous-token head formation time
forecasts per-seed induction-head emergence at rho 0.977. Still the main reviewer point against our layer-1 claim;
our E11 diagnostic (every parent already has a strong previous-token head at the fork) is the answer to it.
Proposed wording (from the review, which we accept): "Once a model is stuck, how much of its remaining waiting time
is set by its current training state, and how much by the examples it sees next?"
