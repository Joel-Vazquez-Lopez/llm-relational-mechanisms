# FREEZE_KNOCKOUT: are the frozen answer-position heads needed? (OTR-19, test set 1)

**Status:** frozen. This document, the scorer `scripts/otr19_score.py` (v1.1.0) and the runner `scripts/otr19_head_knockout.py` (v1.0.0) are committed **before** any OTR-19 run on test set 1. Test set 1 has not been opened by any experiment: no result file with split `test1` exists in `results/`. It is opened once, for OTR-19 only. Test sets 2 and 3 stay sealed.

This is an addendum to the frozen evaluation (FREEZE.md, FREEZE_XL.md, FREEZE_70B.md, FREEZE_FULLSENTENCE.md). It does not change any earlier claim, layer, head list or result.

## Why

C5 shows that patching each model's frozen top-20 heads at the answer position repairs the failing question, which is sufficiency. OTR-19 tests the converse on questions the models normally answer correctly. It asks whether the models need these heads: does replacing their outputs with their mean weaken the preference for the correct name more than replacing 20 random heads from the same layers?

## What the development run showed

The development run was made on 7 Dec 2026, exploratory, with 102 evaluation items per model (`results/knockout_dev/`, `papers/order-to-role/results/tables/knockout_dev.csv`).

| Model | Working-question margin kept, top-20 ablated | … random-20 ablated | Working-question accuracy: baseline → top-20 ablated |
|---|---|---|---|
| Gemma 4 31B | .37 | 1.01 | 1.00 → .99 |
| Qwen3.8 27B | .44 | 1.11 | 1.00 → .92 |
| phi-4 | .20 | 1.02 | .89 → .78 |
| OLMo 3.1 32B | .86 | 1.00 | 1.00 → 1.00 |
| Granite 4.2 30B | .54 | 1.02 | 1.00 → 1.00 |
| Llama 3.3 70B | .56 | 1.00 | 1.00 → 1.00 |
| Qwen2.5 72B | .64 | 1.01 | 1.00 → 1.00 |

- In every model, the margin effect of top-20 against random-20 had a 95% interval above zero, on all three questions.
- The accuracy effect on the working question excluded zero only in phi-4 and Qwen3.8.
- The claims below follow from these results.

## Design

**Models, heads and files.** The heads are each model's frozen top-20 (`head_scan.top20` of the dev OTR-09 file named in FREEZE.md §4 and FREEZE_70B.md §2), in the frozen order.

| Model | `--rank-from` (in `results/`) | sha256 |
|---|---|---|
| google/gemma-4-31B-it | otr09_google__gemma-4-31B-it_dev_20261118T164326.json | dd5f25396b4469c83f8abd8d3349616d0c3d20f0f5fe066e3ec5d34bd3a3fb12 |
| Qwen/Qwen3.8-27B | otr09_Qwen__Qwen3.8-27B_dev_20261118T162630.json | 14a1d74520fcf831be3e01a870885a02386869b5218ec2dcd833e1f602c6f00f |
| microsoft/phi-4 | otr09_microsoft__phi-4_dev_20261119T093535.json | f3b5f8b2ede822f71a00812da47fe0ef685d103503c5d448483ff251f2e99470 |
| allenai/Olmo-3.1-32B-Instruct | otr09_allenai__Olmo-3.1-32B-Instruct_dev_20261119T095922.json | ef2575fc78656adc9b0b8ebeecd34facd0bcace0a2d8847180c3ea08692ab56f |
| ibm-granite/granite-4.2-30b | otr09_ibm-granite__granite-4.2-30b_dev_20261119T140015.json | e4a882a7b7c056cc501e4c9f070b0a87fcbb9b2f8abb11f93c118398f2600494 |
| meta-llama/Llama-3.3-70B-Instruct | otr09_meta-llama__Llama-3.3-70B-Instruct_dev_20261127T121453.json | 7a35e9297427145edc3c606c2003c5f7bddde56e0ed8f3eb115b02ccdb90d7d6 |
| Qwen/Qwen2.5-72B-Instruct | otr09_Qwen__Qwen2.5-72B-Instruct_dev_20261127T121538.json | 395708088197a7f813858a33c9b5badb6aa689ad8ea7e04c85389e910a6188b7 |

**Items.**

- Core OTR stimuli, four constructions (active, object cleft, passive, by-cleft), test set 1, 32 items per construction, seed 2026.
- Items whose two names share a first token are excluded, as in every OTR intervention.
- Each item is asked three questions:
  - working: *Who was the V-ing done by?*, correct name the agent;
  - ordinary agent: *Who V-ed someone?*, correct name the agent;
  - patient: *Who did someone V?*, correct name the patient.

**Intervention.**

- At the answer position (last prompt token), the outputs of the heads are replaced by their means.
- The means are taken over the same question on development items (32 per construction), so test-set 1 never informs its own ablation.
- Conditions:
  - baseline;
  - the frozen top-20 heads ablated;
  - 20 random heads from the layers of the frozen heads ablated, excluding the frozen heads, 5 draws, seed 2026.

**Outcome.** The margin m = logit(correct name) − logit(other name) at the answer position, the first answer token. "Correct" means m > 0, the next-token preference.

**Settings.** Chat template, instruction *Reply with one name only.*, bfloat16, `--no-thinking` for Qwen3.8 and Granite, and `--device-map auto` on 2 × H100 for the 70B models. Run by `scripts/slurm/otr19_submit.sh test1 --submit`.

## Claims and pass rules

**Statistics.** All intervals are 95% percentile intervals from 2,000 bootstrap resamples over name-pair families, seed 2026, paired by item.

**Measures.**

- **Margin effect:** d = m(random, averaged over the 5 draws) − m(top).
- **Accuracy effect:** [m_base > 0] − [m_top > 0] − mean_j([m_base > 0] − [m_random_j > 0]).

| Claim | What it tests | Pass rule | Claimed for |
|---|---|---|---|
| **K1** | Removing the frozen heads weakens the preference for the agent on the working question more than removing random heads | margin effect, interval above 0 | all seven models |
| **K2** | The same on the ordinary agent question | margin effect, interval above 0 | all seven models |
| **K3** | Removing the frozen heads lowers working-question accuracy more than removing random heads | accuracy effect, interval above 0 | phi-4 and Qwen3.8 only |
| **K4** | The heads are not the only route: most working-question answers survive their removal | correct share with the top-20 ablated ≥ .50 | all seven models |
| **K5** | The heads matter for the patient question too: they retrieve the answer name, not only the agent | margin effect on the patient question, interval above 0 | all seven models |

**K0, a check and not a claim.** Random ablation changes working-question accuracy by at most .05. It is reported for every model. If it fails, K1–K5 are still scored, and the failure is reported next to them.

**Reporting.**

- Every verdict is reported per model, including failures and the descriptive values.
- These include the margin kept with the top and with the random heads, the accuracies, and the accuracy effects for models without a K3 claim.
- No correction for multiple comparisons, as in the other freezes.
- The scorer output goes to `papers/order-to-role/results/tables/knockout_test1.csv` and `knockout_test1_verdicts.json`.
- A failed or crashed job may be rerun with the same command. Every attempt is logged in `docs/order_to_role/knockout_attempts.md`, and only the first complete output per model is scored.

## What these claims would not show

- **Not a complete or unique pathway.** K4 explicitly predicts that most answers survive.
- **Not role-specific heads.** K5 predicts the opposite: the heads retrieve whichever name the question asks for.
- **Not necessity at other positions.** The ablation acts at the answer position only.
- **Not exact recovery of a native computation.** Mean ablation can move the model off its usual range of activations. The random-head control bounds that effect.
