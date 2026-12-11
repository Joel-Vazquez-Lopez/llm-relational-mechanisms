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
