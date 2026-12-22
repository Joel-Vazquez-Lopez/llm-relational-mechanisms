[← Order-to-Role](README.md) · [Results](RESULTS.md) · [Methods](METHODS.md)

# Evidence ledger

Every claim of the study is listed here with its status: confirmed on held-out data, exploratory, failed, inconclusive, dropped or ongoing. Negative results stay on the record.

**Original test0 snapshot:** code `9c43792`, results `25c6914` (27 November 2026). Those confirmatory tables are the frozen scorer's output on the archived test0 files. They were produced for this page by [`analysis/build_results.py`](analysis/build_results.py), which calls `scripts/otr_freeze_score.py` v1.1.0 unchanged; that rebuild ran no model and opened no further test set. Later frozen evaluations retain separate records. The test2 outcome was added on 12 December 2026, below.

---

## 1. Confirmatory results (test set 0)

**English:** 37 of 38 checks pass (1 fail, 2 cells with no claim). **BX replication:** 15 of 15. **Spanish:** 29 of 30. **Galician:** 30 of 30. **70B addendum (Llama 3.3 70B, Qwen2.5 72B):** 16 of 16, BX 6 of 6.

Each cell gives the verdict, the frozen primary estimate and its 95% family-bootstrap interval (2,000 resamples, seed 2026). Pass rules: [FREEZE.md §3](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/blob/9c437928f61351a72e8d7be4cac6d3a964844a7e/docs/order_to_role/FREEZE.md) and [FREEZE_XL.md §3](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/blob/9c437928f61351a72e8d7be4cac6d3a964844a7e/docs/order_to_role/FREEZE_XL.md). C5's verdict also depends on the controls, and C2 also requires role > function in English. Machine-readable: [`confirmatory_test0.csv`](results/tables/confirmatory_test0.csv); full scorer output with input checksums: [`results/confirmatory/`](results/confirmatory/).

#### English core

| Claim | Gemma | Qwen3.8 | phi-4 | OLMo | Granite |
|:--|--|--|--|--|--|
| C1 failing question fails selectively (working − failing) | ✅ 0.28 [0.23, 0.33] | ✅ 0.47 [0.44, 0.51] | ✅ 0.77 [0.73, 0.81] | ✅ 0.36 [0.32, 0.39] | ✅ 0.16 [0.13, 0.20] |
| C2 role on the names (role coefficient) | ✅ 1.42 [1.27, 1.57] | ✅ 0.62 [0.58, 0.67] | ✅ 0.45 [0.40, 0.50] | ✅ 0.49 [0.45, 0.54] | ✅ 0.60 [0.54, 0.66] |
| C3 read-out weaker on wrong items (C2 − C3) | ✅ 1.53 [1.32, 1.72] | ✅ 0.82 [0.75, 0.90] | ✅ 1.15 [1.06, 1.23] | ✅ 0.68 [0.59, 0.77] | ✅ 0.45 [0.35, 0.53] |
| C4 handover at the frozen layer (first crossing) | ✅ L40 | ✅ L54 | ✅ L22 | ✅ L26 | ✅ L52 |
| C5 frozen heads beat random (top − random) | ✅ 0.75 [0.74, 0.77] | ✅ 0.36 [0.34, 0.39] | ❌ 0.72 [0.70, 0.74] | ✅ 0.39 [0.36, 0.41] | ✅ 0.54 [0.50, 0.58] |
| C6 “by” carries the failure (damage) | ✅ 0.76 [0.25, 1.57] | ✅ 0.57 [0.45, 0.67] | ✅ 0.41 [0.32, 0.49] | ✅ 1.27 [1.02, 1.55] | ✅ 1.33 [1.00, 1.75] |
| C7 knows but answers wrong (agent share) | ✅ 1.00 [1.00, 1.00] | ✅ 0.82 [0.80, 0.84] | no claim | no claim | ✅ 0.84 [0.78, 0.90] |
| C8 patient-question “by” damages (damage) | ✅ 0.16 [0.07, 0.28] | ✅ 0.61 [0.51, 0.71] | ✅ 0.33 [0.22, 0.42] | ✅ 1.06 [0.81, 1.32] | ✅ 0.98 [0.68, 1.37] |

#### English BX replication

| Claim | Gemma | Qwen3.8 | phi-4 | OLMo | Granite |
|:--|--|--|--|--|--|
| C2 role on the names (role coefficient) | ✅ 1.19 [1.05, 1.32] | ✅ 0.67 [0.61, 0.72] | ✅ 0.53 [0.46, 0.59] | ✅ 0.54 [0.49, 0.60] | ✅ 0.73 [0.65, 0.81] |
| C3 read-out weaker on wrong items (C2 − C3) | ✅ 1.05 [0.87, 1.23] | ✅ 0.84 [0.75, 0.95] | ✅ 1.31 [1.17, 1.44] | ✅ 0.85 [0.70, 0.98] | ✅ 0.51 [0.42, 0.59] |
| C5 frozen heads beat random (top − random) | ✅ 0.71 [0.70, 0.73] | ✅ 0.34 [0.31, 0.36] | ✅ 0.72 [0.70, 0.74] | ✅ 0.33 [0.29, 0.36] | ✅ 0.49 [0.45, 0.53] |

#### Spanish (XL addendum, primary)

| Claim | Gemma | Qwen3.8 | phi-4 | OLMo | Granite |
|:--|--|--|--|--|--|
| XL-C1 failing question fails selectively (working − failing) | ✅ 0.30 [0.25, 0.35] | ✅ 0.32 [0.26, 0.38] | ✅ 0.80 [0.75, 0.85] | ✅ 0.68 [0.62, 0.74] | ✅ 0.50 [0.43, 0.57] |
| XL-C2 role on the names (role coefficient) | ✅ 0.67 [0.57, 0.77] | ✅ 0.74 [0.67, 0.80] | ✅ 0.35 [0.31, 0.39] | ✅ 0.41 [0.35, 0.48] | ✅ 0.50 [0.45, 0.55] |
| XL-C3 read-out weaker on wrong items (C2 − C3) | ❌ 0.11 [-0.01, 0.23] | ✅ 0.69 [0.61, 0.77] | ✅ 0.67 [0.60, 0.74] | ✅ 0.65 [0.55, 0.75] | ✅ 0.56 [0.48, 0.63] |
| XL-C4 handover at the frozen layer (first crossing) | ✅ L48 | ✅ L50 | ✅ L22 | ✅ L24 | ✅ L52 |
| XL-C5 frozen heads beat random (top − random) | ✅ 0.71 [0.69, 0.73] | ✅ 0.31 [0.30, 0.33] | ✅ 0.62 [0.61, 0.64] | ✅ 0.42 [0.41, 0.44] | ✅ 0.55 [0.54, 0.57] |
| XL-C5b repair is item-specific (own − other working) | ✅ 4.08 [3.12, 5.05] | ✅ 0.62 [0.55, 0.71] | ✅ 0.47 [0.44, 0.50] | ✅ 0.39 [0.34, 0.44] | ✅ 0.49 [0.43, 0.56] |

#### Galician (XL addendum, secondary)

| Claim | Gemma | Qwen3.8 | phi-4 | OLMo | Granite |
|:--|--|--|--|--|--|
| XL-C1 failing question fails selectively (working − failing) | ✅ 0.50 [0.44, 0.55] | ✅ 0.39 [0.32, 0.46] | ✅ 0.49 [0.41, 0.57] | ✅ 0.53 [0.46, 0.60] | ✅ 0.38 [0.31, 0.46] |
| XL-C2 role on the names (role coefficient) | ✅ 0.90 [0.80, 0.99] | ✅ 0.75 [0.69, 0.82] | ✅ 0.35 [0.32, 0.39] | ✅ 0.19 [0.15, 0.22] | ✅ 0.45 [0.40, 0.49] |
| XL-C3 read-out weaker on wrong items (C2 − C3) | ✅ 1.47 [1.32, 1.63] | ✅ 0.73 [0.66, 0.81] | ✅ 0.52 [0.47, 0.58] | ✅ 0.27 [0.22, 0.31] | ✅ 0.30 [0.24, 0.34] |
| XL-C4 handover at the frozen layer (first crossing) | ✅ L48 | ✅ L50 | ✅ L22 | ✅ L26 | ✅ L52 |
| XL-C5 frozen heads beat random (top − random) | ✅ 0.74 [0.72, 0.75] | ✅ 0.29 [0.28, 0.31] | ✅ 0.60 [0.57, 0.63] | ✅ 0.37 [0.35, 0.39] | ✅ 0.56 [0.53, 0.58] |
| XL-C5b repair is item-specific (own − other working) | ✅ 2.73 [2.00, 3.53] | ✅ 0.43 [0.37, 0.50] | ✅ 0.61 [0.49, 0.74] | ✅ 0.34 [0.29, 0.38] | ✅ 0.69 [0.55, 0.83] |

#### 70B addendum (separate block, not merged into the core 37/38)

Frozen in [FREEZE_70B.md](../../docs/order_to_role/FREEZE_70B.md) (`b44987b`, 28 Nov) from the 70B dev runs only, before any 70B test command; scored on 1 Dec 2026 with the unchanged frozen scorer v1.2.0 (`--set 70b`). **English core: 16 of 16. BX replication: 6 of 6.**

| Claim | Llama 3.3 70B | Qwen2.5 72B |
|:--|--|--|
| C1 failing question fails selectively (working − failing) | ✅ 0.31 [0.27, 0.35] | ✅ 0.28 [0.24, 0.31] |
| C2 role on the names (role coefficient) | ✅ 1.56 [1.43, 1.70] | ✅ 1.93 [1.81, 2.04] |
| C3 read-out weaker on wrong items (C2 − C3) | ✅ 2.46 [2.22, 2.70] | ✅ 2.36 [2.19, 2.51] |
| C4 handover at the frozen layer (first crossing) | ✅ L38 | ✅ L58 |
| C5 frozen heads beat random (top − random) | ✅ 0.47 [0.45, 0.50] | ✅ 0.38 [0.35, 0.40] |
| C6 “by” carries the failure (damage) | ✅ 0.89 [0.74, 1.03] | ✅ 0.84 [0.76, 0.94] |
| C7 knows but answers wrong (agent share) | ✅ 0.85 [0.79, 0.91] | ✅ 0.99 [0.98, 1.00] |
| C8 patient-question “by” damages (damage) | ✅ 0.96 [0.83, 1.09] | ✅ 1.04 [0.91, 1.20] |

| Claim | Llama 3.3 70B | Qwen2.5 72B |
|:--|--|--|
| C2 role on the names (role coefficient) | ✅ 1.61 [1.46, 1.77] | ✅ 2.06 [1.91, 2.22] |
| C3 read-out weaker on wrong items (C2 − C3) | ✅ 2.74 [2.34, 3.18] | ✅ 2.64 [2.36, 2.97] |
| C5 frozen heads beat random (top − random) | ✅ 0.48 [0.46, 0.51] | ✅ 0.37 [0.35, 0.38] |

C5 controls (frozen in FREEZE.md, scored as there): head outputs from another item's failing run give -0.20 (Llama) and -0.63 (Qwen2.5), a norm-matched random nudge -0.00 and -0.00; both are below the frozen .10 limit. FREEZE_70B §4 had flagged Llama's C4 as fragile (dev plateau just above .5); on test0 the first crossing is at the frozen layer 38. Scorer output: [`test0_70b_core.json`](results/confirmatory/test0_70b_core.json), [`test0_70b_bx-transitive.json`](results/confirmatory/test0_70b_bx-transitive.json).

### Notes on the confirmatory results

<a id="phi-4-c5"></a>**phi-4 fails C5 on a control, not on repair.** Its frozen heads repair .72 against .01 for random heads. C5 also required the `other_failing` control (head outputs from another item's failing run) to stay at or below .10. In phi-4 it repaired .26. Replacing the heads' outputs with any other item's output removes their own wrong-way push, so this control does not test item-specific content. The Spanish/Galician addendum therefore scores a different content control (C5b: own working-run output vs another item's), which phi-4 passes in both languages. FREEZE.md stays as it was, and the English failure stands.

**Gemma fails XL-C3 in Spanish.** Its read-out under the failing question is weaker than under ordinary questions by +0.11, but the interval includes zero. The addendum had written this down in advance from development data (C2 − C3 = .08 on development).

**Secondary sign predictions held.** FREEZE.md predicted the C3 role coefficient on wrong items would be negative for Qwen3.8, phi-4 and OLMo, near zero for Gemma and weakened but positive for Granite. Test0 gives −0.20, −0.70, −0.19, −0.11 (interval includes zero) and +0.15.

**Scale caveat for XL-C5b in Gemma.** The values 4.08 (Spanish) and 2.73 (Galician) are large because another item's working-run output pushes Gemma's answer strongly the wrong way (`other_failing` −3.36 and −1.93). The verdicts are valid, but the magnitudes are not comparable across models.

**Provenance.** The canonical attempt logs are in `results/` on `main` (`results/test0_attempts_pelle.md`, with `results/test0_attempts.md`), imported byte for byte from the results branch. They list 48 English submissions at the freeze commit `f6ea0e1` (26 Nov, 10:10) and 40 Spanish/Galician submissions at `c40a1f7` (26 Nov, 19:11). `c40a1f7` only adds the native-speaker check that the addendum requires before submitting. No reruns are recorded. `docs/order_to_role/test0_attempts.md` is the empty template that the submit script was meant to fill.

## Test2 confirmation (12 Dec 2026)

**53 PASS, 0 FAIL, 24 not claimed, no scoring errors.** The follow-up freeze [FREEZE_TEST2.md](../../docs/order_to_role/FREEZE_TEST2.md) was committed at `67115e1` after earlier test results were available, but before these test2 runs. Its D/R/S claims stay separate from C1–C8, the full-sentence predictions and the [test1 knockout block](GUIDE.md#latest-saved-results). Test set 3 was used later ([below](#test3-confirmation)).

| Block | Claim | Models claimed | PASS | FAIL | Not claimed |
|:--|:--|:--|--:|--:|--:|
| D | D1: role-direction share in passives/clefts, lower bound ≥ .50 | All seven | 7 | 0 | 0 |
| D | D2: passive/cleft role share minus active role share, paired interval above 0 | All seven | 7 | 0 | 0 |
| D | D3: order share in actives, interval above 0 | All except Qwen3.8 | 6 | 0 | 1 |
| D | D4: mean absolute random share < .05 | All seven | 7 | 0 | 0 |
| R | R1: working-margin retention in `from_first`, including gate and random comparison | Gemma, phi-4, Granite, Llama 70B | 4 | 0 | 3 |
| R | R2: working–failing-gap retention in `from_first`, including gate and random comparison | Gemma, phi-4, Granite, Llama 70B | 4 | 0 | 3 |
| R | R3: high `head_layers` retention, low `from_first` retention; both gates pass | Qwen2.5 72B | 1 | 0 | 6 |
| R | R4: share removed in `from_first`, working < .50; retention not interpretable | Qwen3.8, OLMo | 2 | 0 | 5 |
| S | S1: second-name coefficient, lower bound ≥ .50 | Five core models | 5 | 0 | 2 |
| S | S2: second minus first coefficient, paired interval above 0 | Five core models | 5 | 0 | 2 |
| S | S3: first-name coefficient, upper bound ≤ .50 | Five core models | 5 | 0 | 2 |

Scored without changing [`otr_t2_score.py`](../../scripts/otr_t2_score.py) at `39ff675`. Raw outputs were committed in `0044cda` (D/S) and `9093212` (R). The [scoring record](../../docs/order_to_role/FREEZE_TEST2.md#scoring-12-dec-2026) lists every model–claim estimate and 95% family-bootstrap interval, plus all retention gates and paired random comparisons. D4 and R4 use frozen point-estimate rules, with no interval supplied by the scorer. Full precision and input checksums: [`test2_score.json`](results/confirmatory/test2_score.json); one row per model and claim: [`test2_summary.csv`](results/tables/test2_summary.csv). [Completed jobs](../../docs/order_to_role/test2_attempts.md). No model was rerun for this record; no multiplicity correction is applied.

## Test3 confirmation

**All predictions pass.** [FREEZE_TEST3.md](../../docs/order_to_role/FREEZE_TEST3.md) (revision 3) was committed before any test3 run, after all earlier results were available; revision 3 changed only the interpretation of Y1, after the development control-head scan and before test3 was opened. The control heads were fixed on development data by the freeze's rule and committed first. Blocks X and Y stay separate from C1–C8 and from the test1 and test2 blocks. All four test sets have now been used.

| Block | Prediction | Models | PASS | FAIL |
|:--|:--|:--|--:|--:|
| X | X1: role swap, fitted on actives/passives, tested on clefts, interval below 0 (rule: ≥ 5 of 7) | seven | 7 | 0 |
| X | X2: the reverse direction (rule: ≥ 5 of 7) | seven | 7 | 0 |
| X | X3: random one-direction swaps < 1/5 of the role swap, wherever X1/X2 holds | 14 model–directions | 14 | 0 |
| X | X4: share of the whole-state effect ≥ .30, actives/passives → clefts (rule: ≥ 4 of 7) | seven | 6 | 1 (Qwen2.5 72B, .27) |
| X | X5: random edits of equal size < 1/2 of the role swap (rule: ≥ 5 of 7 per direction) | seven × 2 | 12 | 2 (Gemma, both directions) |
| Y | Y1: frozen top-20 repair minus control-20 repair, paired interval above 0 (rule: ≥ 5 of 7) | seven | 7 | 0 |

The per-model misses in X4 and X5 are within the block rules, so every prediction passes; they are reported, not counted away. Sources: [`test3_transfer.csv`](results/tables/test3_transfer.csv), [`test3_head_baseline.csv`](results/tables/test3_head_baseline.csv), [`test3_head_removal.csv`](results/tables/test3_head_removal.csv), built by [`followup_tables.py`](analysis/followup_tables.py) from the raw outputs in `results/otr22_test3/` and `results/headbase_test3/`. [Job log](../../docs/order_to_role/test3_attempts.md). No multiplicity correction is applied.

## 2. Exploratory findings (development measurements)

These measurements shaped the frozen claims or extend them. Later held-out checks are noted separately; they do not turn every development analysis into a confirmatory result.

| Finding | Evidence | Where |
|:--|:--|:--|
| Role is the largest transplant coefficient in all five models; order/focus carries a smaller signal in Gemma, phi-4 and Granite | OTR-03 core and BX | [Results §2](RESULTS.md#2-the-names-carry-their-thematic-role) |
| The role effect sits on name positions whose preceding text determines the role: about 0 on first names, largest on second names after the verb, clear on second names before the verb in clefts | C2 slot audit (re-analysis of dev OTR-03, 3 Dec); the three frozen core slot-coefficient predictions S1–S3 later pass on test2, above. The full contrast breakdown and BX analysis remain development results. | [Results §2](RESULTS.md#2-the-names-carry-their-thematic-role) |
| Psych verbs: the code follows the experiencer, not the subject | OTR-03 BX psych (results log) | [Results §2](RESULTS.md#2-the-names-carry-their-thematic-role) |
| The "by" effect passes mainly through the frozen heads in Gemma and phi-4 (about .8), half in OLMo; not interpretable in Qwen3.8 (no single-layer "by" effect at its frozen layer) | OTR-16 (dev, 1 Dec) | [Results §5](RESULTS.md#5-stored-correctly-retrieved-wrongly) |
| Same layer order in every model: role and "by" peaks before the handover | OTR-03, OTR-13, OTR-09, OTR-14 | [Layers](LAYERS.md) |
| Whole-question swap stops repairing exactly where answer-position patching starts | OTR-14 | [Layers](LAYERS.md) |
| Heads frozen on templates repair BX, UD and Wikipedia sentences; 13–19 of 20 overlap with freshly ranked heads | OTR-09 transfer | [Generality](TRANSFER.md) |
| The failing question fails on natural text too; real and neutral names agree | OTR-09 on UD and WIKI-ROLES | [Generality](TRANSFER.md) |
| Ditransitive and psych blocks also fail under the stranded "by" question | Generation, BX | [Generality](TRANSFER.md) |
| Knockout of the selected heads and an averaged role vector | OTR-12 | [Answers and interventions](INTERVENTIONS.md) |
| Prompt-format robustness of the generation effect | OTR-15 | [Answers and interventions](INTERVENTIONS.md) |
| Llama 3.3 70B and Qwen2.5 72B show a handover and repairing heads | OTR-03, OTR-09 (dev, 27 Nov) | [Results §8](RESULTS.md#8-larger-models) |
| Over all failing-question items, the role coefficient is below its ordinary value in all seven models; reliably negative in four | Re-analysis of stored test0 transplants | [Results §9](RESULTS.md#9-follow-up-analyses-development-exploratory) |
| The failing question is often rewritten as a patient question (3–62%); a patient rewrite predicts errors in four to five models; many errors follow a correct rewrite | OTR-25 rephrase probe | [Results §9](RESULTS.md#9-follow-up-analyses-development-exploratory) |
| Putting the question before the sentence lowers failing-question accuracy in six models; handover and heads largely unchanged | OTR-24 | [Results §9](RESULTS.md#9-follow-up-analyses-development-exploratory) |
| 10–19 of the frozen top-20 heads are also top heads for the ordinary agent-vs-patient question | OTR-23 stage A | [Results §7](RESULTS.md#test3-confirmation) |
| A head search from 30% depth finds stronger earlier heads in OLMo and Llama 70B; the other models get the same heads | OTR-26 | [Results §9](RESULTS.md#9-follow-up-analyses-development-exploratory) |

## 3. Failed predictions and negative results

| What was expected or claimed | What happened | Consequence |
|:--|:--|:--|
| Models would pass a strict behavioural gate on all constructions | Qwen2.5 1.5B/7B (base and instruct) failed (.55–.65 overall); gpt-oss-20b missed the inclusion gate | Model set changed; gpt-oss reported descriptively only |
| Forced-choice scoring reveals a human-like subject–object asymmetry | It was an artefact of chat models restating the sentence | Claim dropped; generation scoring adopted ([Results §1](RESULTS.md#1-behaviour-one-question-wording-fails-and-scoring-matters)) |
| A staged order → function → role conversion across layers (the original "order-to-role" hypothesis) | Not seen. In Qwen2.5-7B base, transplants were dominated by name identity (role ≈ 0.02 logits); capable models encode role directly in the middle layers | Hypothesis dropped; the study's name is historical |
| Information about the answer at the verb, "was", "by" or the period (OTR-02, Qwen2.5) | None at any layer; the answer was read late from the name's own position | Led to the transplant and answer-position designs |
| The verb would carry the question's instruction (OTR-13) | The state at "by" carries it; the verb carries little (phi-4 on BX is an exception) | Claim C6 written about "by" |
| The first neutral-prefix test (prefix naming the patient) shows the model knows the agent | The patient's name in the prefix could do the work | Replaced by "Someone was V-ed by"; C7 restricted to Gemma, Qwen3.8 and Granite |
| phi-4 C5 control ≤ .10 | .26 [test0] | Reported as a fail; control replaced in the addendum |
| Gemma Spanish XL-C3 | Interval includes zero [test0] | Reported as a fail (predicted from development) |

## 4. Inconclusive or open

- **Order versus focus.** In the four main constructions the first-mentioned name is also the focused one, so the order coefficient cannot be split further.
- **The end of the question carries part of the failure.** "by" is the main entry point, not the only one, and with a second working question Gemma's difference moves to "?" (development).
- **Which questions fail, in general.** The study characterises one family of failing questions. The question battery (development, 25–26 Nov, 256 items per cell; [`battery_dev.csv`](results/tables/battery_dev.csv)) narrows it down. Naming the patient removes the failure: "Who was Mary chased by?" scores 1.00 in all five models, with the "by" still stranded. Fronting the preposition with the placeholder ("By whom was someone chased?") helps but does not remove it (.72–.96, against .10–.80 for the failing question). The active placeholder question "Who chased someone?" is near ceiling (.83–1.00). The failing ingredient is therefore the passive "someone … by" question with no named patient, not stranding as such; the Spanish and Galician questions point the same way ([Generality §3](TRANSFER.md#3-the-failure-appears-outside-the-templates)). Other unnamed-patient wordings were not tested.

| Question | Gemma | Granite | Qwen3.8 | OLMo | phi-4 |
|:--|--:|--:|--:|--:|--:|
| Who was someone V-ed by? *(failing)* | .69 | .80 | .52 | .68 | .10 |
| By whom was someone V-ed? | .93 | .96 | .72 | .76 | .74 |
| Who was Mary V-ed by? | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| By whom was Mary V-ed? | .99 | 1.00 | 1.00 | 1.00 | 1.00 |
| Who V-ed someone? | 1.00 | .83 | .88 | .96 | .84 |
| Who V-ed Mary? | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Who was the V-ing done by? *(working)* | 1.00 | .99 | .97 | 1.00 | .90 |
| Who did John V? *(patient asked)* | 1.00 | .94 | 1.00 | 1.00 | 1.00 |
| Who was V-ed by John? *(patient asked)* | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

*Generation accuracy; "Mary"/"John" stand for the item's own patient/agent. Family-bootstrap intervals in the CSV, built by [`analysis/extra_tables.py`](analysis/extra_tables.py).*
- **BX `long_object_cleft` anomaly.** Several models score low on ordinary questions for this construction but high under the failing question. Raw outputs still need to be inspected before the construction is used.
- **Qwen3.8's random-head baseline** is the highest among the models (.11 on held-out development items), and negative on several transfer sets.
- **Specificity of the role direction in Gemma.** On test3, random edits of the same size as the role swap move Gemma's answers as much as the role swap (X5), so its direction is not shown to be specific.
- **Reading versus selecting.** The rewrite probe (OTR-25) separates the two only behaviourally, in a separate generation. A forced-choice probe was also run and is not interpreted, because its patient option repeats the failing question's wording and Qwen3.8 prefers the first option.
- **A complete native pathway.** Interventions show sufficiency under patching. Knockout (OTR-12, development) shows partial necessity: 51–82% of the agent margin is lost in four models (16% in OLMo), but most answers survive. A later search from 30% depth finds heads in OLMo whose removal keeps only .31 of the margin (OTR-26, development). Exclusivity is not tested.

## 5. Ongoing

- **70B-class extension.** Test0 is scored (above, 16/16 and 6/6). Mechanism follow-ups on these models (OTR-16 mediation) are development only.
- **Swedish.** Excluded until a native speaker completes the [check sheet](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/blob/9c437928f61351a72e8d7be4cac6d3a964844a7e/docs/order_to_role/swedish_check_sheet.md).
- **A normative Galician variant** (without the prepositional accusative), possibly as an exploratory run.
- **Development intervals.** Added 1 Dec by [`analysis/dev_intervals.py`](analysis/dev_intervals.py): behaviour, OTR-03 role/function/order (core and BX) with a bootstrap interval for the role-peak layer, and OTR-16. Still without intervals, because the archived files keep only means: OTR-09 head repair and the handover layer, OTR-13 "by" damage (a rerun with per-item output would be needed).
- **Split status.** Test1 was used for the separately frozen knockout study, test2 for D/R/S and test3 for blocks X and Y, all recorded above. No test set remains sealed; later analyses use development data.

## 6. Corrections and disclosures

- **Donor leak in development OTR-03.** Development donor name pairs were drawn from all pairs, including test families; donors are counterbalanced and no donor-level result was inspected. Test runs draw donors from their own split only and abort on a leak (FREEZE.md §0).
- **The Spanish/Galician addendum was frozen after English test0 had been seen**, but before any Spanish or Galician test run. Its values come from development es/gl runs, listed with checksums.
- **The test2 addendum was frozen after earlier test results were available**, but before its own D/R/S runs. Its 53 passing checks are follow-up confirmations under their own rules, not additional successes in the original C1–C8 count.
- **The test3 freeze was written after all earlier results were available**, but before any test3 run. Its revision 3 reworded the interpretation of Y1 after the development control-head scan, with the prediction unchanged and test3 still unopened.
- **Some 16 November results were committed to the stimuli branch by mistake** (commits `91e66ca`, `e1bff8c`, `e725b8f`); their final versions are identical to copies on `main`, and the earlier versions (including the reverted 16 November run) remain in `main`'s history through the PR #19 merge.
- **Repair is a conditional estimand.** It is computed on items with a working–failing gap above 1 logit, and is not an accuracy.
- **No multiplicity correction** is applied to the replication criteria, as stated in the freeze.
- **This ledger replaces an earlier statement** in the shared research guide that test0 scoring had not been audited.
