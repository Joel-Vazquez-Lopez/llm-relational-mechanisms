# FREEZE_TEST2: confirming the exploratory analyses on test set 2

**Status:** frozen when this file is committed. It is committed before any job touches test set 2. Runners: `scripts/otr17_role_direction.py`, `scripts/otr03_code_transplant.py` (current versions at this commit) and `scripts/otr21_faithfulness.py` (with `--split`, added in a later commit before its test2 jobs; development behaviour unchanged). Scorer: `scripts/otr_t2_score.py`, implementing exactly the rules below.

Test set 2 has not been opened by any experiment (no result file with split `test2` exists in `results/`). It is opened once, for the three blocks below. Test set 3 stays sealed. This is an addendum: it changes no earlier claim, layer, head list or result (FREEZE.md, FREEZE_XL.md, FREEZE_70B.md, FREEZE_FULLSENTENCE.md, FREEZE_KNOCKOUT.md).

## Why
Three analyses in the paper are exploratory and development-only: the role/order direction swaps (OTR-17), the selective retention of the frozen heads (OTR-21) and the slot audit (when a name acquires role information, c2_slot_audit on OTR-03 transplants). We predict their main patterns from development data and test them on unseen name pairings.

## Statistics (all blocks)
95% percentile intervals, 2,000 bootstrap resamples over name-pair families, seed 2026, paired by item where two quantities are compared. A claim passes only if its rule holds; every outcome is reported, failures included. No correction for multiple comparisons (as in all earlier freezes).

## Block D — role and order directions (OTR-17, all seven models)
**Design.** The development procedure, unchanged, applied to test set 2: at each model's frozen role layer (Gemma 28, Qwen3.8 29, phi-4 15, OLMo 18, Granite 37, Llama 70B 34, Qwen2.5 72B 48), role and order directions are fitted on a seeded half of the test-set-2 name-pair families and evaluated on the other half (`otr17_role_direction.py --split test2`, seed 2026, same layers and flags as `otr17_dev_submit.sh`). Movement measured as a share of the whole-state (role-swapped sentence) reference movement. Random directions: same as development (seed 2026).

Development basis (share of reference movement, role direction k=1):

| Model | Passives+clefts (lo) | Plain actives | Order swap, actives |
|---|---|---|---|
| Gemma | .87 (.81) | .00 | 1.16 |
| Qwen3.8 | .79 (.74) | .03 | −.07 |
| phi-4 | .79 (.73) | .08 | 1.18 |
| OLMo | .67 (.61) | .04 | .72 |
| Granite | .86 (.81) | .02 | 2.03 |
| Llama 70B | .92 (.83) | .03 | 3.60 |
| Qwen2.5 72B | .70 (.63) | .02 | .54 |

| Claim | Pass rule | Claimed for |
|---|---|---|
| **D1** role direction carries most of the effect in passives and clefts | share (passives+clefts), lower bound ≥ .50 | all seven |
| **D2** the role-direction effect is construction-dependent | share(passives+clefts) − share(plain actives), interval above 0 | all seven |
| **D3** in plain actives, the order direction moves the answer | order-swap share (actives), interval above 0 | Gemma, phi-4, OLMo, Granite, Llama 70B, Qwen2.5 72B (not Qwen3.8) |
| **D4** random directions do nothing | mean absolute random share < .05 | all seven |

## Block R — selective retention of the frozen heads (OTR-21)
**Design.** Each model's frozen top-20 heads (FREEZE.md §4, FREEZE_70B.md §2). Mean-ablation means are taken from **development** items (folds 0–2, as in the dev run); evaluation on test set 2 items (32 per construction, four constructions, seed 2026). Two scopes as in development: `from_first` (all heads from the first selected-head layer to the end) and `head_layers`. F = (M_keep − M_none)/(M_full − M_none). Gate: an estimate is interpretable only if ablating all heads in the scope removes ≥ .50 of the margin.

Development basis (working question, F_top [95% CI]; share removed by all-head ablation):

| Model | from_first | head_layers |
|---|---|---|
| Gemma | .84 [.80, .89]; .99 | 1.08; .91 |
| phi-4 | 1.07 [.93, 1.19]; .94 | 1.35; .74 |
| Granite | 1.10 [.91, 1.31]; .95 | not interpretable (.30) |
| Llama 70B | .94 [.84, 1.04]; .78 | not interpretable |
| Qwen2.5 72B | .19 [.16, .22]; 1.01 | .87 [.81, .94]; .60 |
| Qwen3.8 | not interpretable (.22) | not interpretable |
| OLMo | not interpretable (.33) | not interpretable |

| Claim | Pass rule | Claimed for |
|---|---|---|
| **R1** the heads alone recover most of the working-question margin lost to all-head ablation | `from_first`, working: gate passes, F_top lower bound ≥ .70, and F_top − F_random interval above 0 | Gemma, phi-4, Granite, Llama 70B |
| **R2** the same for the working–failing gap | `from_first`, gap: gate passes, F_top lower bound ≥ .50, F_top − F_random above 0 | Gemma, phi-4, Granite, Llama 70B |
| **R3** retention in Qwen2.5 72B is scope-dependent | `head_layers` working F_top lower bound ≥ .70 **and** `from_first` working F_top upper bound ≤ .40 | Qwen2.5 72B |
| **R4** all-head ablation leaves most of the margin in Qwen3.8 and OLMo (estimates not interpretable) | share removed (from_first, working) < .50 | Qwen3.8, OLMo |

## Block S — when a name acquires role information (OTR-03 transplants → slot audit; five core models, core stimuli)
**Design.** OTR-03 transplants on test set 2 at each model's frozen role layer (Gemma 28, Qwen3.8 29, phi-4 15, OLMo 18, Granite 37), same settings as the development run; then `c2_slot_audit.py` on those files. Measures as in the development audit: role coefficient at the first name and at the second name (logits).

Development basis (role coefficient): first name .02–.15 (upper bounds ≤ .22); second name 1.04–2.02 (lower bounds ≥ .93).

| Claim | Pass rule | Claimed for |
|---|---|---|
| **S1** names carry role information at the second name | second-name role coefficient, lower bound ≥ .50 | five core models |
| **S2** role information is stronger at the second name than the first | second − first, interval above 0 | five core models |
| **S3** little role information at the first name | first-name role coefficient, upper bound ≤ .50 | five core models |

## Pre-run checklist (must all hold before submission)
1. This document is committed and pushed. OTR-21 test2 jobs start only after its `--split` support is committed (development output unchanged).
2. `ls results | grep test2` is empty.
3. Dry run of every submit script printed and checked.
4. Job IDs logged in `docs/order_to_role/test2_attempts.md`.

## Scoring (12 Dec 2026)

The rules and pre-run record above are preserved unchanged. Scored with
[`scripts/otr_t2_score.py`](../../scripts/otr_t2_score.py) at commit
[`39ff675`](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/commit/39ff675).
Raw results: blocks D and S in
[`0044cda`](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/commit/0044cda);
block R in [`9093212`](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/commit/9093212).

```bash
python scripts/otr_t2_score.py --results results --out papers/order-to-role/results/confirmatory/test2_score.json
```

**All 53 claimed checks passed (0 FAIL, 24 not claimed, no scoring errors); this freeze was made after earlier test results were available, but before these test2 runs.** Test set 3 remains sealed.

The full scorer output, including input SHA-256 checksums, is
[`test2_score.json`](../../papers/order-to-role/results/confirmatory/test2_score.json).
[`test2_summary.csv`](../../papers/order-to-role/results/tables/test2_summary.csv)
contains one row per model and claim, including every “not claimed” cell, with
unrounded estimates and intervals. Job IDs and completion status are in
[`test2_attempts.md`](test2_attempts.md). No model was rerun for this scoring.

### Reading the tables

Intervals are the frozen 95% family-bootstrap intervals (2,000 resamples,
seed 2026); contrasts use paired resamples. Displayed values are rounded to
four decimal places; verdicts use unrounded values. D4 and R4 have point-estimate
pass rules, so the scorer supplies no confidence interval for them; “CI not
used” records that explicitly. “Not claimed” cells are not counted as passes.

- **D1:** role-direction share in passives and clefts. **D2:** that share minus
  its share in actives. **D3:** order-direction share in actives. **D4:** mean
  absolute share over the rank-one random directions. Shares use the whole-state
  reference movement; they are not accuracies.
- **R1/R2:** top-head faithfulness F in the `from_first` scope, for the working
  margin / working–failing gap. The additional column gives the paired
  F_top − F_random contrast and the share removed by all-head ablation (the
  interpretability gate). **R3:** F in `head_layers`, with `from_first` F and
  both gates alongside it. **R4:** share removed in `from_first`, working;
  passing R4 means that the interpretability gate does **not** pass.
- **S1:** second-name role coefficient. **S2:** second minus first. **S3:**
  first-name role coefficient. Coefficients are in logits, from the frozen
  within-slot regression; only the five core models are claimed.

### Block D — role and order directions

| Model | Claim | Estimate [95% CI] | Additional frozen checks | Outcome |
|:--|:--|:--|:--|:--|
| Gemma | D1 | 0.8982 [0.8524, 0.9447] | — | PASS |
| Gemma | D2 | 0.8972 [0.8505, 0.9439] | — | PASS |
| Gemma | D3 | 1.1904 [0.9785, 1.4361] | — | PASS |
| Gemma | D4 | 0.0010 (CI not used) | — | PASS |
| Qwen3.8 | D1 | 0.7490 [0.7021, 0.7969] | — | PASS |
| Qwen3.8 | D2 | 0.7277 [0.6778, 0.7785] | — | PASS |
| Qwen3.8 | D3 | — | — | not claimed |
| Qwen3.8 | D4 | 0.0010 (CI not used) | — | PASS |
| phi-4 | D1 | 0.7667 [0.7364, 0.8024] | — | PASS |
| phi-4 | D2 | 0.6855 [0.6500, 0.7241] | — | PASS |
| phi-4 | D3 | 1.4545 [1.3203, 1.6233] | — | PASS |
| phi-4 | D4 | 0.0008 (CI not used) | — | PASS |
| OLMo | D1 | 0.7314 [0.6903, 0.7732] | — | PASS |
| OLMo | D2 | 0.6886 [0.6428, 0.7345] | — | PASS |
| OLMo | D3 | 0.7983 [0.7133, 0.8897] | — | PASS |
| OLMo | D4 | 0.0010 (CI not used) | — | PASS |
| Granite | D1 | 1.0208 [0.9763, 1.0743] | — | PASS |
| Granite | D2 | 1.0134 [0.9686, 1.0644] | — | PASS |
| Granite | D3 | 2.2225 [2.0074, 2.4680] | — | PASS |
| Granite | D4 | 0.0012 (CI not used) | — | PASS |
| Llama 70B | D1 | 0.9197 [0.8722, 0.9764] | — | PASS |
| Llama 70B | D2 | 0.8911 [0.8437, 0.9476] | — | PASS |
| Llama 70B | D3 | 4.2150 [3.8044, 4.7144] | — | PASS |
| Llama 70B | D4 | 0.0011 (CI not used) | — | PASS |
| Qwen2.5 72B | D1 | 0.7489 [0.7052, 0.7906] | — | PASS |
| Qwen2.5 72B | D2 | 0.7264 [0.6823, 0.7700] | — | PASS |
| Qwen2.5 72B | D3 | 0.5574 [0.5067, 0.6194] | — | PASS |
| Qwen2.5 72B | D4 | 0.0005 (CI not used) | — | PASS |

### Block R — selective retention

| Model | Claim | Estimate [95% CI] | Additional frozen checks | Outcome |
|:--|:--|:--|:--|:--|
| Gemma | R1 | 0.8265 [0.7987, 0.8559] | F_top − F_random: 0.8068 [0.7767, 0.8392]; removed: 0.9928; gate passes | PASS |
| Gemma | R2 | 0.8277 [0.7834, 0.8726] | F_top − F_random: 0.8122 [0.7689, 0.8565]; removed: 1.0081; gate passes | PASS |
| Gemma | R3 | — | — | not claimed |
| Gemma | R4 | — | — | not claimed |
| Qwen3.8 | R1 | — | — | not claimed |
| Qwen3.8 | R2 | — | — | not claimed |
| Qwen3.8 | R3 | — | — | not claimed |
| Qwen3.8 | R4 | 0.2014 (CI not used) | gate does not pass (as predicted) | PASS |
| phi-4 | R1 | 1.1053 [1.0224, 1.2022] | F_top − F_random: 1.1000 [1.0135, 1.1988]; removed: 0.9379; gate passes | PASS |
| phi-4 | R2 | 1.2090 [1.1394, 1.2778] | F_top − F_random: 1.1976 [1.1267, 1.2674]; removed: 0.9713; gate passes | PASS |
| phi-4 | R3 | — | — | not claimed |
| phi-4 | R4 | — | — | not claimed |
| OLMo | R1 | — | — | not claimed |
| OLMo | R2 | — | — | not claimed |
| OLMo | R3 | — | — | not claimed |
| OLMo | R4 | 0.3046 (CI not used) | gate does not pass (as predicted) | PASS |
| Granite | R1 | 1.2457 [1.1063, 1.4093] | F_top − F_random: 1.1981 [1.0549, 1.3655]; removed: 0.9504; gate passes | PASS |
| Granite | R2 | 0.9502 [0.8352, 1.0632] | F_top − F_random: 0.9233 [0.8123, 1.0325]; removed: 1.0192; gate passes | PASS |
| Granite | R3 | — | — | not claimed |
| Granite | R4 | — | — | not claimed |
| Llama 70B | R1 | 0.9134 [0.8647, 0.9686] | F_top − F_random: 0.9022 [0.8546, 0.9559]; removed: 0.7636; gate passes | PASS |
| Llama 70B | R2 | 0.7964 [0.7282, 0.8650] | F_top − F_random: 0.7867 [0.7198, 0.8551]; removed: 0.8006; gate passes | PASS |
| Llama 70B | R3 | — | — | not claimed |
| Llama 70B | R4 | — | — | not claimed |
| Qwen2.5 72B | R1 | — | — | not claimed |
| Qwen2.5 72B | R2 | — | — | not claimed |
| Qwen2.5 72B | R3 | head_layers: 0.8946 [0.8439, 0.9506] | from_first: 0.2301 [0.1974, 0.2668]; removed head_layers / from_first: 0.5885 / 0.9688; both gates pass | PASS |
| Qwen2.5 72B | R4 | — | — | not claimed |

### Block S — name-slot role information

| Model | Claim | Estimate [95% CI] | Additional frozen checks | Outcome |
|:--|:--|:--|:--|:--|
| Gemma | S1 | 2.5012 [2.2397, 2.7369] | — | PASS |
| Gemma | S2 | 2.2727 [2.0220, 2.5125] | — | PASS |
| Gemma | S3 | 0.2285 [0.1772, 0.2858] | — | PASS |
| Qwen3.8 | S1 | 1.1033 [1.0280, 1.1841] | — | PASS |
| Qwen3.8 | S2 | 1.0707 [0.9949, 1.1526] | — | PASS |
| Qwen3.8 | S3 | 0.0326 [0.0147, 0.0489] | — | PASS |
| phi-4 | S1 | 0.8867 [0.7821, 0.9937] | — | PASS |
| phi-4 | S2 | 0.9657 [0.8638, 1.0692] | — | PASS |
| phi-4 | S3 | -0.0790 [-0.0947, -0.0638] | — | PASS |
| OLMo | S1 | 1.0379 [0.9584, 1.1207] | — | PASS |
| OLMo | S2 | 1.1036 [1.0124, 1.1985] | — | PASS |
| OLMo | S3 | -0.0657 [-0.0847, -0.0477] | — | PASS |
| Granite | S1 | 1.1593 [1.0304, 1.2904] | — | PASS |
| Granite | S2 | 1.1268 [1.0044, 1.2594] | — | PASS |
| Granite | S3 | 0.0325 [0.0116, 0.0529] | — | PASS |
| Llama 70B | S1 | — | — | not claimed |
| Llama 70B | S2 | — | — | not claimed |
| Llama 70B | S3 | — | — | not claimed |
| Qwen2.5 72B | S1 | — | — | not claimed |
| Qwen2.5 72B | S2 | — | — | not claimed |
| Qwen2.5 72B | S3 | — | — | not claimed |
