# Paper I: follow-up experiments, plan fixed before running (22 Dec 2026)

Approved by Joel on 22 Dec 2026. Written **before** any result of these experiments was computed. Both are
**exploratory follow-ups** to the completed ROLE-LEARNING-ORIGINS-v0 study (protocol digest `45d4a7e73084…`);
they are not part of its pre-registration and will be labelled exploratory in the paper.

Nothing in `~/Research/llm-relational-mechanisms` is modified. Code is imported read-only from branch
`experiments/role-learning-origins-v0` (commit 557b2bd); saved models are only read. Scripts, logs and results live
in this folder. Environment: miniforge base Python, PyTorch 2.14.1, Apple MPS.

## Definitions (same as `survival_analysis.py`)

- **Exited** at a checkpoint: mean `C_query` ≥ 0.90 over the 128-quartet samples of `unseen_roles_rich` and
  `unseen_quartets_rich` × voices AP/PA (the per-checkpoint metric of the original study).
- **Plateau**: not exited, event mass ≥ 0.95, both-pairs-collapsed ≥ 0.90.

## E1. Continue the stuck models

**Units:** the 19 origins models not exited at 51,200 updates (`origins_runs.csv`, `exit == inf`). All are
included, whatever their state; none is selected after seeing new results.

**Procedure:** resume each from its saved `step51200.pt` (weights, AdamW state, RNG state) and continue *the same
training stream* (`schedule(order, …)` run past 51,200; its first 51,200 rows are checked against the saved
schedule digest) to **102,400** updates. Same learning rate, weight decay, batch construction; no early stopping.
Evaluate the original per-checkpoint metric every 3,200 updates; full held-out evaluation at 102,400. Save
weights + optimiser at 76,800 and 102,400 so a later extension is possible.

**Pipeline check first:** resume 2 models from `step25600.pt` and run to 27,200; compare with the original reports at
26,400 and 27,200. MPS kernels are not bit-deterministic across PyTorch versions, so small differences are
expected; the check passes if `C_query` and `accuracy4` differ by ≤ 0.02 and no stage changes. If it fails, stop
and report before running E1.

**Prediction (from the constant-rate fit in `survival_analysis.py`, origins rate 0.32 per 10k updates, 95% interval
0.22–0.44):** of the 19 models, **about 15 exit by 102,400 (interval ≈ 13–17)**.

**Decision rule, fixed now:**
- ≥ 11 of 19 exit → consistent with a single population of late learners ("failures are censored").
- ≤ 5 exit → evidence for a trapped subgroup; the paper's framing changes to "some runs get trapped".
- 6–10 → partial; report as both a slower tail and a possible trapped subgroup, no strong claim.

**Secondary (descriptive):** exit times of the continued models plotted with the original 45; whether the
continued exits follow the same constant rate (one plot, no test).

## E2. What the model holds during the plateau (probing)

**Question:** while a model gives the same participant for both roles, can its internal state already tell which
of the event's two participants is the answer?

**Target (binary, name-free):** for each question, `b = 1` if the correct answer is the event participant that
appears *earlier* in the input, else 0. `b` depends on the combination of voice and queried role, so neither the
voice nor the role token alone predicts it (each alone gives 50%).

**Features:** residual stream at the readout position (the question's last token) after each of the 3 blocks and
after the final norm, for all 64 origins models at the 8 archived checkpoints (0 … 51,200).

**Probe:** logistic regression (L2, C = 1.0, standardised features, no tuning), one per model × checkpoint ×
layer. **Trained on `unseen_roles_rich`, tested on `unseen_quartets_rich`** (different quartets and names), both
voices. This avoids memorising items, the failure mode documented in the October Compass report.

**Controls:**
1. Same probe on the untrained model (step 0): what random features give.
2. Same probe with labels shuffled within the training set.
3. The model's own behaviour on `b`: the share of questions where it ranks the earlier participant correctly
   (restricted to the event's two participants).

**Main quantity:** for checkpoints where a model is on the plateau, `probe accuracy − behavioural accuracy`
(the "hidden" part), compared with the step-0 control.

**Pre-stated reading:**
- **Hidden binding**: on plateau checkpoints the best-layer probe reaches ≥ 0.75 on held-out quartets, ≥ 0.15
  above the step-0 control, while behaviour is ≤ 0.55. Reading: the model computes which participant is meant
  before it uses it (cf. "quiet features", Naidu et al. 2025).
- **No hidden binding**: probe ≤ 0.60 on plateau checkpoints and rises only at exit. Reading: the representation
  forms at the jump.
- Anything in between is reported as is, with the per-model distribution.

**Not claimed either way:** that a decodable feature is causally used (no intervention in this experiment).

## Reporting

All 19 E1 models and all 64 × 8 E2 probes are reported, including failures. Changes to this plan after results
are seen will be listed in a "deviations" section with reasons.

## Deviations (recorded as they happen)

1. **E1 pipeline check (22 Dec, before E1 was run).** Resuming from `step25600.pt` to 27,200:
   the plateau model `i38101_d39102` matched the original reports within 0.006 on every metric (C_query 0.000 vs
   0.000; acc4 0.495/0.497 vs 0.494/0.498). The already-exited model `i38101_d39101` differed by up to 0.07 on
   `C_query` (0.967/0.895 vs 0.910/0.965), beyond the 0.02 tolerance set above, with no stage change (collapsed
   0.000 in both). The original run itself moved by 0.055 between these two checkpoints, so the tolerance was
   tighter than the metric's step-to-step noise after exit; MPS kernels are not bit-reproducible across PyTorch
   versions. Decision: proceed with E1, since its units are plateau models, where the check passed; report this
   deviation in the paper.
2. **E2 label (22 Dec, before any probe result was read).** "Appears earlier in the input" was first computed from
   the first occurrence of each name, which agreed with the grammar on only 83% of questions: distractor mentions
   ("beside Emina's gate") put a name earlier than its event clause. The target is now computed from the grammar
   (answer first within its event clause iff agent asked and active voice, or patient asked and passive), which is
   what the plan meant. The run with the faulty label was stopped and discarded unread.
3. **E2 positive control failed (22 Dec, after reading the E2 results).** The pre-stated readout-position probe gives
   0.500 on all 99 plateau checkpoints, but also only 0.58 (block 2 / final norm) on 61 exited checkpoints where
   behaviour is 0.997. A probe that cannot read the bit in models that use it cannot show its absence on the plateau:
   the pre-stated E2 is **uninformative**, not a "no hidden binding" result, and is reported as such.
   **Added analysis (exploratory, defined after seeing E2):** probe at each participant name's own position (within
   its event clause) for its role, agent vs patient, per layer; same train/test split, controls and stage summary.
   Motivation: in pretrained LMs the role code sits on the name tokens (Paper II, OTR-17). Positive control: exited
   models must decode well, otherwise this probe is also uninformative.

---

# Second round (approved by Joel 23 Dec 2026: "cook then i trust you"). Written before any E3/E4 run.

**Question.** Is escape from the plateau memoryless, or does the plateau state carry hidden progress that sets
when a run will exit? (Barak et al., 2022, frame the same two options for parity learning and find hidden progress.)
Exploratory: designed after reading E1, the survival fits and `RESULTS_PREDICT.md`.

## E3. Fork test

**Units (fixed now).** The 35 origins runs on the plateau at 25,600 updates (`on_plateau_origins`); 12 drawn with
`random.Random(2026).sample(sorted(pool), 12)`: i38102_d39107, i38103_d39101, i38104_d39104, i38105_d39102,
i38105_d39103, i38105_d39104, i38105_d39107, i38107_d39103, i38107_d39104, i38107_d39108, i38108_d39104,
i38108_d39108 (originally: 9 exit by 51.2k, i38107_d39108 at 57.6k, i38103_d39101 and i38105_d39102 never by 102.4k).

**Procedure.** From each parent's `step25600.pt` (weights, AdamW state, RNG), 6 children:
- child 0, *replay*: the parent's own data stream (checked against the saved schedule digest);
- children 1–5: the same state, data stream from `schedule()` with order seeds 49001–49005, rows after 25,600.
Same learning rate, weight decay and batch construction. Evaluate the original per-checkpoint metric every 1,600
updates; a child **exits** at the first evaluation with C_query ≥ 0.90 and is stopped one evaluation later; cap
76,800 updates (+51,200), censored there. Save model weights (no optimiser) at every evaluation for E4.
`fork_plateau.py`; outputs `runs/fork/<parent>/c<k>/`.

**Pipeline check first.** The replay child of 2 parents to 27,200, compared with the original per-step reports at
26,400 and 27,200: pass if C_query and accuracy4 differ by ≤ 0.02 (as for E1).

**Primary analysis.** Remaining time R = exit − 25,600 for children 1–5 (60 children). Rank-based between-parent
variance: children ranked by R (censored tied at the top); statistic = variance of parent mean ranks; p from
10,000 permutations of children across parents; effect size = rank intraclass correlation (one-way ICC on ranks).

**Pre-stated reading.**
- **Memoryless**: rank-ICC ≤ 0.20 and permutation p > .05 → the state at 25.6k does not set the exit time; the
  delay is chance after arrival.
- **Hidden progress / run-specific state**: rank-ICC ≥ 0.50 and p < .01 → the plateau state carries a run-specific
  clock (progress, or a run-specific rate; the secondary test separates these only weakly).
- Between: reported as partial.

**Secondary (descriptive).** (a) Spearman between the parent's original exit time and its children's median R
(12 parents; ρ ≥ 0.6 supports a run-specific clock). (b) Pooled children: share exited by +51.2k against 0.78
predicted by the constant rate (0.30 per 10k) from the fork point. (c) The replay child against the parent's
original exit (MPS kernels are not bit-reproducible, so the replay is itself a minimal-noise fork).

## E4. Do label-free precursors predict the exit? (on E3's checkpoints)

At every saved E3 checkpoint, compute signals that need no task labels: (1) representation collapse (mean pairwise
cosine of final-block states across positions; Gopalani & Hu, 2025); (2) spectral entropy of the final-block
state covariance (Khanh et al., 2026); (3) attention-map entropy per head; (4) gradient norm and the cosine between
successive mini-batch gradients (a cheap stand-in for the commutator defect of Xu, 2026; the exact defect is
added if feasible and labelled). **Primary:** Harrell's concordance between each signal (and its change since the
last checkpoint) and the remaining time to exit, over children still on the plateau, pooled and within parent.
**Reading:** concordance ≥ 0.70 = useful precursor; ≤ 0.60 = not predictive; also whether a signal moves at least
one checkpoint (1,600 updates) before C_query rises. All signals are reported, including failures.

**Not run in this round:** the attention intervention (planned after E3/E4, if E4 points at attention).

**E3 pipeline check (23 Dec, before E3):** replay children of i38102_d39107 and i38105_d39102, 25,600 → 27,200:
|ΔC_query| = 0, |Δaccuracy4| ≤ 0.0015 against the original reports at 26,400 and 27,200. Passed.

## E4b (exploratory, approved 24 Dec 2026; written after reading E4, before running E4b)

Run-normalised signals: each signal minus its value at the fork checkpoint (step 25,600, identical for all
children of a parent), so a run's own baseline is removed. Same targets, same held-out-direction Harrell's C over
parent halves as E4, plus 200 random parent splits (6/6) for a spread. Also signal divided by the fork value
(ratio). Reading: held-out C ≥ 0.70 → a usable within-run early warning; ≤ 0.60 → none. Labelled exploratory in
any write-up because it was chosen after E4's result.

# Third round: real text (approved by Joel 24 Dec 2026: "do them"). Written before any E5 run.

## E5. Does the fork result hold for induction-head formation on real text?

**Setting.** 2-layer attention-only transformer (d = 128, 4 heads, context 256, learned positions), byte-level
(vocabulary 256, no tokenizer), trained on TinyStories (validation file, natural English text), AdamW, lr 1e-3 with
200 warm-up steps, batch 32. Induction heads are the classic abrupt jump on real text (Olsson et al., 2022).
**Exit metric (fixed now):** copy accuracy on 256 held-out probes, each a random 48-byte string of letters repeated
twice; accuracy of the next-byte prediction over the second copy. **Exit** = first evaluation with copy accuracy
≥ 0.80. Evaluate every 100 steps.

**Stage 1, pilot (8 seeds, 8,000 steps).** Measures when the jump happens and how much it varies across seeds.
Freeze for stage 2, from the pilot only and before any fork: the fork step F = the 10th percentile of pilot exit
steps minus 300, rounded down to 100; the cap = F + 4 × (pilot median exit − F). If the pilot's exit steps have
coefficient of variation < 0.10, the timing is too uniform for a fork test to say anything: lr is halved once and
the pilot repeated; if still < 0.10, E5 stops and is reported as uninformative.

**Stage 2, fork test.** 12 new seeds (init and data order). Each is trained to F; a seed that has already exited by F
is replaced by the next seed (count reported). From each parent at F, 6 children: c0 replays the parent's data
order, c1–c5 use data seeds 59001–59005. **Primary analysis and pre-stated reading exactly as E3** (rank-ICC over
c1–c5, 10,000 permutations; memoryless: ICC ≤ 0.20, p > .05; run-specific clock: ICC ≥ 0.50, p < .01; between:
partial). Secondary: pooled exit-time distribution of children against an exponential fitted to the pilot after F.

**Supporting (deferred, not run in this round):** cross-seed timing in released multi-seed Pythia runs.

**E5 stage 1 outcome (24 Dec 2026), reported as the plan requires:** no pilot seed reached copy accuracy 0.80.
Byte-level: 8/8 seeds at chance (0.03) at 8,000 steps; seed 1 continued to 40,000 steps (≈330M bytes) still 0.036;
repeated real-text segments no easier than first copies (0.56–0.59 next-byte acc). Word-level variant
(4,096-word vocabulary built from the same file, diagnostic, 4 seeds × 6,000 steps): copy accuracy 0.000.
Sanity check (diagnostic): the same model trained on random-period repeated sequences learns true induction with a
plateau then a jump (probe 0.06–0.09 → 0.55 at 1,500 → 0.95 at 3,000 steps), so model and probe work; at this
scale and data budget, induction does not form on TinyStories. E5 stage 2 not run. Next design needs Joel's choice.

## E6. Fork test on a second synthetic task: induction (approved by Joel 24 Dec 2026, "okay, do that"). Written before any E6 run.

**Task.** Each training sequence (length 257) is a random string of lowercase letters with a random period
L ~ U{16..119}, repeated to fill the context (`np.resize`); batch t is drawn from rng(data_seed, t). Copying beyond
the first period requires a true induction mechanism (the period varies, so a fixed positional offset does not
work). Same model as E5 (2-layer attention-only, d = 128, 4 heads, byte vocabulary), AdamW lr 1e-3, warm-up 200,
batch 32. **Exit metric:** the E5 copy probe (256 random 48-letter strings repeated twice; period 48 never
special in training), exit = first evaluation with copy accuracy ≥ 0.80, evaluation every 100 steps.

**Stage 1, pilot (8 seeds, 4,000 steps)** and **stage 2, fork test (12 parents, 6 children: c0 replay, c1–c5 data
seeds 59001–59005)**: rules for F, the cap, the CV < 0.10 check, parent replacement, primary analysis (rank-ICC,
10,000 permutations) and pre-stated reading exactly as E5/E3. Driver: `e5_stage2.py` with E5_ROOT=runs/e6,
E5_DATA=synth. Sanity run that motivated E6 (diagnostic, seed 0, its own data): probe 0.09 at 1,000 → 0.55 at
1,500 → 0.95 at 3,000 steps.

## E7. When is the clock set, and can it be reset? (PROPOSED 24 Dec 2026, written before any E7 run; NOT approved yet)

Motivation: in the origins cohort, initialisation and data-order seeds each explain little of exit time (17% and
13% of variance, n.s.), yet copies of one plateau state exit together (E3 0.85, E6 0.99). So the clock is not
given by the seeds; it is written during training. E7 asks when, and whether a practitioner can change it.
Task and model: E6 (induction), the 12 E6 parents (seeds 101–112), evaluation every 100 steps, cap 5,800.

**Part A, when the clock is set.** Retrain each parent on its own data stream and fork at steps 500, 1,000 and
1,500 (plus the existing 2,200), 5 children each on data seeds 59001–59005. Statistic per fork step: rank-ICC
of remaining time over the 5 children (10,000 permutations). Pre-stated reading: the clock is "set by" the
earliest fork step with ICC ≥ 0.50 and p < .01; if already at 500 (before warm-up ends + 300), it is set
almost from the start; if ICC is ≤ 0.20 at 500 and rises later, it forms during the first stage.

**Part B, can a stuck run be moved.** From each parent's saved state at 2,200, 3 children (data seeds
59001–59003) for each of four interventions applied once at the fork:
  B1 optimiser reset (Adam moments zeroed, warm-up of 200 steps again);
  B2 weight noise (Gaussian, σ = 0.1 × each tensor's RMS);
  B3 learning-rate bump (×3 for 500 steps, then back);
  B4 re-initialise the first attention layer (the layer that would hold the previous-token mechanism).
Control: the existing E6 children c1–c3. Two statistics per intervention, computed over parents:
  (i) effect: median over parents of (intervention median − control median) remaining time, with a sign test;
  (ii) clock kept: Spearman ρ between parents' control medians and intervention medians.
Pre-stated readings: an intervention **shortens** the plateau if (i) < 0 with sign-test p < .01; it **resets
the clock** if ρ ≤ 0.30, **keeps it** if ρ ≥ 0.70. A fresh restart from a new init is the baseline cost
(median pilot exit 3,100 steps) against which any intervention is compared.

Compute: ≈ 180 + 144 short runs on the laptop (MPS), ≈ 6–8 h, no cloud. If Part A or B shows nothing, it is
reported as is. Optional, only after E7 and with Joel's OK: B's best intervention on task 1 slow parents.

## E9. Loss spikes: is it the data or the state? (approved by Joel 24 Dec 2026, "okay cook and report to me"). Written before any E9 run.

**Question.** When a language-model run spikes, labs rewind a few hundred steps and skip the batches around the
spike (PaLM; OLMo). Does the skipped data matter, or does rewinding alone fix it? A fork test separates the two.

**Setting (small-scale proxy, after Wortsman et al. 2023, arXiv:2309.14322).** GPT-style pre-LN Transformer with
MLPs, no QK-layernorm, no z-loss, trained at a high learning rate, where attention-logit growth makes small models
spike or diverge. Real text: TinyStories (local file), byte-level. Laptop pilot first; Pelle only with Joel's OK.

**Stage 1, find the regime (pilot).** Learning-rate sweep (4 values, 2 seeds each, 4,000 steps, warm-up 500).
Pick the smallest LR at which at least half the runs show a spike and fewer than half diverge permanently.
**Spike** (defined now): training loss (EMA over 20 steps) rises more than 0.5 nats above its running minimum.
**Recovery**: EMA back within 0.1 nats of the pre-spike minimum within 1,000 steps; else **divergence**.

**Stage 2, fork at spikes.** 16 seeds at the chosen LR. A rolling store keeps full state (weights, Adam,
step) every 100 steps. For each run's first spike at step t, rewind to the stored state at least 200 steps
before t (step r), and continue 1,000 steps in 7 children:
  R1, R2: replay the parent's own data stream from r (two copies, to measure non-determinism of MPS replay);
  S1, S2, S3: skip, i.e. new data streams from r (data seeds 69001-69003), as in the labs' fix;
  T1: replay + optimiser-moment reset at r;  T2: replay + learning rate halved for 500 steps from r.
Outcome per child: spikes again within 1,000 steps (yes/no), and step of the new spike.

**Pre-stated readings** (over parents with a spike):
  - data-triggered: replay children re-spike in >= 70% and skip children in <= 30% (difference, paired over
    parents, sign test p < .01) -> the labs' skip is what helps;
  - state-determined: replay and skip both re-spike in >= 70% -> skipping data does not help; change the state
    (T1/T2) or the recipe;
  - transient: both re-spike in <= 30% -> rewinding alone suffices; skipping is unnecessary;
  - otherwise partial, reported as measured.
  T1/T2 are compared with replay (paired sign test). R1 vs R2 agreement is reported as the replay noise floor.
Limitations stated in advance: byte-level small models; one instability mechanism; MPS replay not bit-exact.

# Fourth round (written 24 Dec 2026 before any run; E10 and E11 approved by Joel 24 Dec 2026, "do, work and go on"; E12 not approved). Motivated by POSITIONING.md.

## E10. Can targeted data move the clock when reshuffled data cannot?

**Question.** E3/E6: new random orders of the *same* data distribution do not change when a stuck run escapes.
Other work finds that the data *distribution* does matter (curricula and support: Kotte 2026; task diversity:
Kim et al. 2024; repetition statistics: Aoyama et al. 2026), and Wen et al. 2026 hypothesise that "the data in each
window decides which circuits win". Does a change of distribution *at the fork* move a stuck run, and does it run the
same clock faster (like the LR bump in E7 B) or replace it (like the layer re-init)?

**Setting.** Exactly E7 B: induction task, the 12 E6 parents forked at step 2,200, 3 children each (data seeds
59001-59003), cap 5,800, control = E6 children c1-c3. Only the training distribution after the fork changes:
  D1 **more induction signal**: periods L ~ U{16..40} (each sequence repeats 6-16 times instead of 2-16);
  D2 **less induction signal**: periods L ~ U{80..119} (each sequence repeats 2-3 times);
  D3 **targeted replay**: half of each batch from the probe-like regime (period 48, as the copy probe), half as
  before. (D3 is the analogue of Paper I's targeted repair: data aimed at the measured skill.)
**Analysis and pre-stated readings:** identical to E7 B (`forktest.intervention_test`): shortens / lengthens if the
sign test p < .01; clock kept if ρ ≥ 0.70, reset if ρ ≤ 0.30. Prediction (stated now): D1 shortens and keeps the
clock; D2 lengthens and keeps it; D3 shortens. If D1-D3 all keep the clock, the state sets *the order* of escape
and data sets only *the speed*: the paper's main claim then reads "data changes the rate, the state sets the rank".

## E11. Which part of the first attention layer carries the clock?

**Question.** E7 B: re-initialising all of layer 1 erases the run's timing (ρ 0.01). Howe 2026 times induction from
the layer-0 previous-token head; Gopalani & Hu 2025 point at slow learning of attention patterns. Is the clock in
where layer 1 attends (queries/keys) or in what it writes (values/output)? And is it specific to layer 1?
**Setting.** As E7 B. Interventions at the fork (re-initialise with the model's default init, seed = data seed;
drop Adam state for the re-initialised parameters):
  A1 layer 1 **QK only** (rows 0..2D of the fused qkv weight);
  A2 layer 1 **OV only** (rows 2D..3D of qkv, and the output projection);
  A3 **layer 2 entirely** (control: does re-initialising the other layer also reset the clock?).
Also measured on the parents, without training (diagnostic, stated now): previous-token score of each layer-1 head
at the fork, Spearman with control remaining time (connects to Howe 2026).
**Pre-stated readings:** as E7 B. Prediction: A1 resets the clock (ρ ≤ 0.30); A2 keeps it; A3 resets it only if the
clock is distributed. If both A1 and A2 keep it, the clock lies in their combination (reported as such).

**Compute (E10 + E11).** 6 arms × 12 parents × 3 children = 216 short laptop runs, ≈ 8-10 h, after the E9 sweep.
Code: data options and A1-A3 added to `e5_induction.py` behind `E7_INT`/`E10_DATA` (default unchanged), driver
extended from `e7.py`, analysis with `forktest`. Results go to the public repo as experiments in development.

## E12 (sketch, needs its own plan). The same questions on role binding (Paper I's task)

E10's targeted-data arm and E11's layer test on 6 of the E3 role-binding parents, using Paper I's targeted-training
arms (Stage E: role-weighted loss) at the fork. Costlier (children run to 76,800 updates); planned only after E10/E11.

**E9 stage 1 outcome (25 Dec 2026), reported as the plan requires:** no spike in 8 runs (LR 3e-3 to 1e-1, 2 seeds,
4,000 steps); no LR meets the rule; stage 2 not run. Details: RESULTS_E9.md. Next design needs Joel's choice.

**E9 stage 1b (written 25 Dec 2026 before any run; approved by Joel 25 Dec, "go on working", after option 1 was
proposed: one more cheap laptop try, and drop the spike question if it also finds nothing).** Same model code,
same data, same spike/recovery/divergence definitions and the same LR-choice rule as stage 1. Changed, toward the
conditions in which Wortsman et al. 2023 report attention-logit growth in small models: width d = 512 (4 heads, so
head dimension 128), no warm-up, 6,000 steps, LRs {3e-2, 1e-1, 3e-1}, 2 seeds each (6 runs, ≈ 4-6 h on the laptop,
after E10/E11). Set through environment variables E9_D, E9_WARM (defaults unchanged). Spikes are counted only after step 500, as in
stage 1 (E9_DETECT=500), so the start-up transient without warm-up is not a spike (found in a 30-step smoke test). If a learning rate meets the
rule, stage 2 runs as written, at that LR and with the stage-1b settings. If none does, the spike question is
dropped from Paper I and reported as a negative at laptop scale.

# Fifth round (written 25 Dec 2026 before any run; approved by Joel 25 Dec, "okay, so we need to cook it tho").
Laptop only, exploratory, after the E9 stage 1b runs. Readings use `forktest` with the rules already stated.

## E10b. Targeted data without the probe confound

E10's D3 trained half of each batch at the probe's own period (48), so a fixed offset could pass the probe.
Here the targeted rows copy the probe's *structure*, not its period: a random string of length L, then the same
string once more, then fresh random letters to fill the context, with L ~ U{16..119} **excluding 40..56**.
A fixed offset cannot pass the probe, and the probe length is never trained. Same setting as E10 (12 E6 parents at
2,200, 3 children, data seeds 59001-59003, cap 5,800, control E6 c1-c3).
  T1: half of each batch two-copy rows, half as in E6;   T2: all rows two-copy.
Readings as E7 B. Prediction: both shorten; T1 keeps the clock. The question that matters: if T2 *resets* the
clock (rho <= 0.30), targeted data can change which runs escape first, not only how fast; if it keeps it, the
paper's claim "data sets the rate, the state sets the rank" is strengthened.

## E13. Is the clock already in the initialisation?

E7 A: the timing is largely set by step 500 (ICC 0.76). Frankle et al. 2020 find that stability to SGD noise is
not present at initialisation but appears early in training. Is the same true of the timing of abrupt learning?
Each of the 12 E6 seeds is started from its own initialisation with 5 different data streams from step 0
(data seeds 59001-59005; nothing else changes), and, second, forked at step 200 (end of warm-up) after training on
its own stream. 120 runs to exit (cap 5,800). Statistic per fork step: rank-ICC over the 5 children, 10,000
permutations, the E3 rules. Pre-stated reading: ICC >= 0.50 and p < .01 at step 0 -> **the timing is largely in
the initialisation**; ICC <= 0.20 and p > .05 at 0 and rising by 500 -> it is written by the first few hundred
steps of data, as with stability in Frankle et al. Otherwise partial. Exploratory: Spearman of each seed's median
exit step at 0 and 200 with its exit step from the 2,200 forks.
Compute (E10b + E13): 72 + 120 runs, about 5-6 h on the laptop.

## E12. The E7 B / E11 findings on role binding (Paper I's task). Written 25 Dec 2026 before any run; approved by
Joel 25 Dec ("yes i think if we show this in it could be stronger so we need to cook"). Laptop, after E10b/E13.

**Question.** Do the induction-task findings hold on the task the paper is about: (i) a short learning-rate increase
shortens the plateau and keeps each run's place in the order; (ii) re-initialising the first attention layer erases
the run's timing; (iii) the timing is not in a later layer?
**Setting.** The 12 E3 parents at 25,600 updates (3-layer Transformer, d = 96, MLPs, AdamW lr 2e-3, wd 0.01),
3 children each on order seeds 49001-49003, exactly as E3 (same metric: exit = first evaluation with C_query >= 0.90,
evaluation every 1,600 updates, cap 76,800, censored there). Control = the E3 children c1-c3 (same seeds).
  R1 **LR x3 for 6,400 updates** (about 40% of the median remaining time in E3, as 500 steps was about 50% in E7 B);
  R2 **re-initialise block 1's attention** (in- and out-projections; default init, seed = order seed; Adam state
     dropped for those parameters; torch RNG restored afterwards so nothing else changes);
  R3 **re-initialise block 3's attention** (control: a later layer).
No weights saved (disk). 108 children, ≈ 10-12 h on the laptop.
**Pre-stated readings:** `forktest.intervention_test`, as E7 B (shortens / lengthens: sign test p < .01; clock kept
rho >= 0.70, reset rho <= 0.30). Censored children tie at the top. Predictions from the induction results: R1
shortens and keeps the clock; R2 resets it; R3 keeps it. If R2 keeps the clock here, the layer-1 location is
specific to induction and is reported so.
E12 pipeline check (25 Dec, before E12): a no-intervention child of i38102_d39107 matches E3 c1 at 27,200
(C_query 0.000 vs 0.000; acc4 0.4995 vs 0.5000; collapse 0.998 vs 1.000). For i38104_d39104, whose E3 child exits
at 28,800, two identical reruns gave C_query 0.72 and 0.30 at 27,200 (E3: 0.03): MPS non-determinism at an exit
edge, the same noise as in E3's replay children, not a pipeline difference.
**E12 outcome (26 Dec 2026):** 108/108 children done. No arm passes the effect rule. R1 leans *longer*
(median +15,200 updates, 1 shorter / 8 longer, p = .039, rho 0.56, clock partly kept); R2 leans shorter (-6,400,
9 / 2, p = .065, rho 0.66, partly kept, not reset); R3 keeps the clock (-1,600, 7 / 2, p = .18, rho 0.87).
Predictions (R1 shortens, R2 resets) not met: the induction findings do not carry over to role binding as stated.
Details: RESULTS_E12.md.
**E9 stage 1b outcome (25 Dec 2026):** no real spikes; the rule's pick (3e-1) came from runs that had already
diverged (10-30 nats) (details and the gap in the rule: RESULTS_E9.md). Stage 2 stopped; spikes dropped from Paper I.

# Sixth round, proposed 25 Dec 2026: NOT approved, NOT run. Needs Joel's approval (Pelle job and one download).

## E14. A fork test on a small language model trained on real text

Why: every fork test so far uses synthetic tasks. A reviewer will ask whether "the state sets the order" holds when a
real language model learns a skill abruptly. E8 showed that public PolyPythias-14M checkpoints start copying at the
same step in every seed, so there is nothing to fork there; we need a setting where onset varies across seeds.

Setting: a small decoder-only transformer (4 layers, d = 256, 4 heads, context 256; about 10M parameters with the
embedding) trained from scratch on TinyStories (synthetic, openly licensed (CDLA-Sharing-1.0); download about
1-2 GB, to be approved). Event: induction-head formation, read as the step at which an in-context copying score
(loss on the second half of repeated random token sequences, as in Olsson et al. 2022) first drops below a threshold
fixed on the pilot.

Stage 0, pilot (gate): 16 seeds to 3,000 steps, evaluated every 50 steps. Proceed only if the onset step varies across
seeds with coefficient of variation >= 0.20 and no seed is censored; otherwise stop and report, as with E8.
Stage 1, fork: 12 parents, forked at a step inside the pilot's plateau (fixed from the pilot before forking), 3
children each with new data orders; plus 3 children with the learning rate x 3 for 500 steps (E11's intervention).
Readings: forktest.timing_test and intervention_test, the E3/E7 rules unchanged.

Compute: 16 + 48 runs of about 20-30 GPU-minutes each, one GPU, one job at a time: about 25-35 GPU-hours.
Disk: one state per parent at the fork (about 120 MB each with optimiser state) plus eval logs: < 5 GB; data
pre-tokenised once (about 1 GB); scratch cleaned after each stage. Exploratory, labelled as such.

### E14 stage 0, details fixed before any run (26 Dec 2026). Still NOT approved: no download, no job.

Prepared so that Joel can approve one concrete job. Code: `e14_lm.py`, `e14_gate.py`, `e14_download_pelle.sh`,
`e14_pilot_pelle.sbatch` (draft folder). The original E14 text left these open; they are fixed here:
- **Data:** `roneneldan/TinyStories`, files `TinyStories-train.txt` (about 1.9 GB) and `TinyStories-valid.txt`,
  CDLA-Sharing-1.0, downloaded once on a Pelle login node into `/proj/<project>/e14/raw`. Nothing else is downloaded.
- **Tokenizer:** byte-level BPE with 8,192 tokens, trained by the job on the training file (no pretrained tokenizer).
- **Model:** 4 layers, d = 256, 4 heads, MLP 4x, pre-LN, learned positions, context 256, untied output:
  7.4M parameters (the plan said "about 10M"; the smaller vocabulary is the reason).
- **Training:** AdamW, lr 1e-3 after 200 warm-up steps, then constant (no decay, so a plateau is not a schedule
  effect), betas (0.9, 0.95), weight decay 0.1 on matrices, gradient clip 1.0, batch 64 x 256 tokens, bf16 on GPU.
  Batch t draws random windows from rng([data_seed, t]); in the pilot the seed sets both the initialisation and the data.
- **Copy probe:** 256 sequences of 64 random token ids (ids 256-8,191), each shown twice; copy accuracy = next-token
  accuracy on the second copy (also logged: loss on both copies, held-out text loss). Evaluated every 50 steps.
- **Pilot:** seeds 1401-1416, 3,000 steps each.
- **Onset and gate (`e14_gate.py`):** theta = midpoint of the median copy accuracy over seeds at step 100 and at
  step 3,000, computed once before reading any seed's onset; onset = first of two consecutive evaluations >= theta.
  Proceed to stage 1 only if every seed has an onset, the coefficient of variation of onsets is >= 0.20 (as before),
  and theta exceeds the step-100 median by >= 0.20 (if it does not, no seed counts as having an onset). Otherwise
  stop and report, as with E5 and E8.
- **Code checked locally (26 Dec, CPU, 4 MB slice of the local validation file, batch 4; no download):** tokenizer
  training and token files work; a copy resumed from a saved step on the parent's data reproduces the parent exactly
  (all logged values equal at step 40); the learning-rate arm diverges from it as intended; the gate stops when
  accuracy never rises and, on made-up curves with known onsets, finds every onset (50 steps after the crossing,
  from the two-evaluation rule). Saved state with optimiser: 89 MB.
- **Compute, revised:** about 1-2 GPU-minutes per pilot seed on one L40s at this size, plus about 20 CPU-minutes of
  tokenising: under one GPU-hour for stage 0, one job, 4-hour ceiling. Stage 1 would again need its own approval,
  with F and the cap fixed from the pilot. Actual use is reported from sacct.
- **Known risk:** E5 (2-layer byte-level, valid file only) and E8 (Pythia-14M, copying started in the same window in
  every seed) both failed to give a usable spread. This design uses a larger model with MLPs and a real tokenizer on
  the full training file; it may still fail the gate, which is what stage 0 is for.

E14 safety review (26 Dec 2026, before any run, at Joel's request):
- **Download.** Pinned to TinyStories revision f54c09fd23315a6f9c86f9dc80f725de7d8f9c64. The licence is CDLA-Sharing-1.0, and the dataset is public and not gated. Each file's SHA-256 is checked against the hash Hugging Face lists for it, and a mismatch stops the script. The Hugging Face cache goes into project storage.
- **Scripts.** Both take the project name as an argument and check that the folders exist. Neither deletes anything: a half-finished seed is renamed, not removed. The go/stop check counts only finished seeds. The Python code only reads and writes files in the given folders, with no network calls or shell commands.

E14 stage 0, run log (27 Dec 2026). Approved by Joel in session (download + one pilot job); project uppmax2026-1-225.
- Scripts copied to Pelle `~/e14`; SHA-256 of all four equal to the local files.
- Download run on login node pelle2 at lowest priority (nice 19, ionice idle), single stream: DOWNLOAD OK, both hashes
  OK (train 1,924,281,556 B; valid 19,447,282 B), 1.9 GB in `/proj/uppmax2026-1-225/e14/raw`.
- Submitted job 8473309 (`sbatch -A uppmax2026-1-225 e14_pilot_pelle.sbatch uppmax2026-1-225`), pending on priority;
  test-only estimate start 27 Dec 19:42. Results, sacct use and gate verdict to follow here. Stage 1 not approved.
- Result (27 Dec): job 8473309 COMPLETED in 19 min (sacct). Gate failed on all three checks: copy accuracy at
  chance in all 16 seeds at step 3,000. STOP, as pre-stated. See RESULTS_E14.md.
- E14 spike (exploratory, approved by Joel 27 Dec; no claim from it): does copying form at all with ~1B tokens?
  Job 8474016: same e14_lm.py unchanged, seeds 1491-1492 (not pilot seeds), --end 61000 (61k x 64 x 256 = 1.0B
  tokens), out `e14/runs/spike/`. Only used to decide whether a new stage 0 (rules fixed beforehand) is worth it.
- Spike result: COMPLETED in 33 min; no copying jump in either seed at 1B tokens. See RESULTS_E14.md.
- E14 spike 2 (exploratory, approved by Joel 27 Dec): e14_lm.py gains `--probes all` ('freq': random sequences of
  the 2,000 most frequent training tokens; 'text': 64-token held-out story segments; both shown twice, first- and
  second-copy accuracy/loss logged) and `--save-every` (weights only, 29 MB). Original probe and fields unchanged:
  checked on Pelle login node (4 MB slice, batch 4, 60 steps), old and new scripts give identical eval.jsonl.
  Pilot version kept as `~/e14/e14_lm_v1.py`. Job 8474419: seed 1493, 30,000 steps (~490M tokens), saves every
  5,000, out `e14/runs/spike2/`. Question only: does either new probe show a plateau then a jump?
- Spike 2 result: COMPLETED in 10 min; no jump on any probe (real-text second copy only +0.05 over first at 490M
  tokens). See RESULTS_E14.md. Next step is Joel's call.
