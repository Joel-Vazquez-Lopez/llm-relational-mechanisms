[← Order-to-Role](README.md) · [Methods](METHODS.md) · [Evidence ledger](EVIDENCE.md)

# Results

The findings below are presented in the order of the argument: what the models do, what the names encode, how a question reads it out, why that read-out can fail, how far it generalises, and what held on held-out data.

**Development and frozen evaluations are kept apart throughout:**

- **Development (exploratory).** Results on the development split (15% of name-pair families). All layers, heads and hypotheses were chosen here. Tables named `*_dev.csv`.
- **Confirmatory (test set 0).** Eight claims frozen in a public commit ([`f6ea0e1`](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/commit/f6ea0e1), 26 Nov), tested once on 59 held-out name-pair families with the frozen scorer. Spanish and Galician followed under a separate addendum ([`3811d7c`](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/commit/3811d7c)). Marked **[test0]**.
- **Later frozen evaluations.** Head removal uses test1 under [FREEZE_KNOCKOUT.md](../../docs/order_to_role/FREEZE_KNOCKOUT.md). Role directions, selective head retention and the name-slot audit use test2 under [FREEZE_TEST2.md](../../docs/order_to_role/FREEZE_TEST2.md). Each has its own claims and scorer; their counts stay separate from C1–C8. The test2 outcome is [recorded below](#test2-confirmation-12-dec-2026). Test set 3 was used once, for the last frozen block (role-direction transfer and a stronger head baseline, [FREEZE_TEST3.md](../../docs/order_to_role/FREEZE_TEST3.md); [recorded below](#test3-confirmation)). Analyses added after that use development data and are [kept in their own section](#9-follow-up-analyses-development-exploratory).

The original tables come from [`analysis/build_results.py`](analysis/build_results.py) run on results snapshot `25c6914`; later blocks name their own sources below. The tables are in [`results/tables/`](results/tables/), the scorer outputs in [`results/confirmatory/`](results/confirmatory/), and the original input checksums in [`results/MANIFEST.json`](results/MANIFEST.json). The 38 development files the original freeze was built from match the checksums recorded in [`freeze_inputs.sha256`](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/blob/9c437928f61351a72e8d7be4cac6d3a964844a7e/docs/order_to_role/freeze_inputs.sha256) (38 of 38).

---

## 1. Behaviour: one question wording fails, and scoring matters

**Measuring behaviour in chat models needed a correction first.** Early runs scored the first answer token as a choice between the two names. Instruction-tuned models often restate the sentence before answering, so this "forced choice" mostly recorded which name the reply started with. On development items it produced an apparent subject–object asymmetry that free generation does not show. Qwen2.5-14B-Instruct, for example, went from .71 under forced choice to .96 when generating with the instruction "Reply with one name only" ([review package, table t1](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/blob/9c437928f61351a72e8d7be4cac6d3a964844a7e/docs/order_to_role/review_2026-11/tables/t1_forced_choice_vs_generation.csv); different item samples). The artefact is not uniform: OLMo-2-13B moved the other way (.88 → .81). From then on, behaviour was scored on generated answers with a rule-based extractor ([details](INTERVENTIONS.md#1-measuring-the-answer)).

**With generation scoring, the five study models answer ordinary questions well, but one wording fails.** "Who was someone V-ed by?" asks for the agent, exactly like "Who was the V-ing done by?". The models nevertheless often name the patient:

<p align="center"><img src="results/figures/fig1_failing_question.svg" alt="Grouped bars per model: ordinary questions 88 to 99 percent correct; the failing question 86 (Gemma), 85 (Granite), 61 (Qwen3.8), 41 (OLMo), 13 (phi-4) percent." width="80%"></p>

*Broader English development set (BX transitive: new names, verbs and 18 constructions; 1,440 prompts per condition per model). Source: [`behaviour_dev.csv`](results/tables/behaviour_dev.csv).*

| Model | Core set: working question | Core set: failing question | BX: ordinary questions | BX: failing question |
|:--|--:|--:|--:|--:|
| Gemma 4 31B | 1.00 | .69 | .99 | .86 |
| Granite 4.2 30B | .99 | .80 | .90 | .85 |
| Qwen3.8 27B | .97 | .52 | .90 | .61 |
| OLMo 3.1 32B | 1.00 | .68 | .88 | .41 |
| phi-4 14B | .89 | .11 | .90 | .13 |

The selective failure is confirmed on held-out names in every model (C1, working minus failing: .16 to .77, all intervals above zero) **[test0]**. The errors are not random: the wrong answer is the patient.

## 2. The names carry their thematic role

**Method in one sentence.** We copy the hidden state of a single name from a source sentence into a base sentence at one layer, and measure how much the answer moves towards that name. A regression within each base sentence and slot then separates the effect of the source name's order, grammatical function and thematic role ([METHODS §4](METHODS.md#4-name-state-transplantation-otr-03)).

<p align="center"><img src="results/figures/fig2_role_code_by_layer.svg" alt="Five panels, one per model: the thematic-role coefficient rises in the middle layers and falls near the output; grammatical function stays near zero or negative; order or focus is smaller than role and absent in Qwen." width="100%"></p>

*Transplant coefficients across relative depth, core development set; dashed line = frozen role layer. Source: [`role_code_dev.csv`](results/tables/role_code_dev.csv), [`layer_curves_dev.json`](results/tables/layer_curves_dev.json).*

At the frozen role layer (development peak), coefficients in logits of the name's answer margin:

| Model | Role layer (depth) | Thematic role [95% CI] | Grammatical function | Order / focus | Role, BX transitive |
|:--|:--|:--|--:|--:|--:|
| Gemma 4 31B | 28 (.47) | **1.08** [0.92, 1.21] | 0.09 | 0.45 | 1.13 |
| Granite 4.2 30B | 37 (.58) | **0.75** [0.64, 0.84] | −0.08 | 0.24 | 0.80 |
| phi-4 14B | 15 (.38) | **0.59** [0.53, 0.65] | −0.20 | 0.38 | 0.50 |
| Qwen3.8 27B | 29 (.45) | **0.58** [0.54, 0.62] | −0.01 | −0.18 | 0.65 |
| OLMo 3.1 32B | 18 (.28) | **0.53** [0.46, 0.58] | −0.28 | 0.08 | 0.49 |

- **Role is the largest coefficient in every model**, and it replicates on new names, verbs and constructions (BX).
- **Grammatical function is near zero or negative** on the core set. On BX it is small and positive in Gemma (0.34) and Granite (0.29).
- **Order or focus is not zero everywhere.** It carries a smaller but real signal in Gemma (0.45), phi-4 (0.38) and Granite (0.24); on BX in Granite it is 0.61. In the four main constructions "order" coincides with focus (the clefted name comes first), so this signal cannot be split into position and focus here. The paper therefore claims that role exceeds function, not that order is absent.
- **The validity check is exactly zero in every model and layer.** Transplants from active and passive sources share their left context. In this check the role slope must vanish, and it does.
- **Held-out confirmation:** role > 0 and role > function in all five models (C2) **[test0]**, and on the BX replication **[test0]**.

**Where the role effect comes from (development, exploratory).** The transplanted state is the hidden state at the donor name's last sub-token, so it reflects only the text up to that name. Breaking C2 down by donor position (re-analysis of the same runs, no new models, no test data) shows that the effect sits where the preceding text has already determined the role. With mention position and subjecthood held fixed, agent donors minus patient donors:

| Model | 1st name, subject (same prefix) | 1st name, non-subject (after "by") | 2nd name, non-subject (after the verb) | 2nd name, subject (before the verb) |
|:--|--:|--:|--:|--:|
| Gemma 4 31B | 0.00 | 0.30 | 2.88 | 1.15 |
| Qwen3.8 27B | 0.00 | 0.18 | 1.65 | 0.48 |
| phi-4 14B | 0.00 | 0.14 | 1.61 | 0.63 |
| OLMo 3.1 32B | 0.00 | 0.03 | 1.57 | 0.51 |
| Granite 4.2 30B | 0.00 | 0.21 | 1.71 | 1.08 |

- **First names carry almost no role information** (within-slot role coefficient 0.02–0.15). Active and passive first names share every token up to the patched one, and their difference is exactly zero, as it must be.
- **Second names carry most of it** (1.04–2.02), including before the verb when the cleft or *by*-frame fixes the role (last column, subjecthood held fixed).
- The same pattern holds on BX, which uses the same four constructions with new names and verbs.
- So the supported claim is that **name positions carry role information once the context has determined it**, not that every name carries its role. A full-state transplant shows that the state carries information that identifies the role; whether that is a single, isolated role variable is the question of OTR-17.

<p align="center"><img src="results/figures/fig9_c2_slot_audit.svg" alt="Grouped bars per model for four role contrasts: same-prefix first names at zero, first names after 'by' small, second names after the verb largest, second names before the verb clearly positive." width="80%"></p>

*Family-bootstrap intervals, 2,000 resamples. Source: [`c2_slot_audit_dev.csv`](results/tables/c2_slot_audit_dev.csv), script [`analysis/c2_slot_audit.py`](analysis/c2_slot_audit.py).*

**[test2]** The later, frozen core-stimulus slot audit passes S1–S3 in all five core models: the second-name coefficient exceeds .50 at its lower bound, exceeds the first-name coefficient in the paired comparison, and the first-name upper bound stays at or below .50. This confirms those three predictions, not every contrast in the development breakdown above. [Full test2 results](#test2-confirmation-12-dec-2026).

**Thematic rather than subject (development).** Psych verbs separate thematic role from subjecthood ("Mia fears the storm" vs "The storm frightens Mia"). The development log reports a stimulus–experiencer coefficient of +0.65 to +1.01 in the fear class, where the experiencer is the subject, in all five models ([results log, 20 Nov](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/blob/9c437928f61351a72e8d7be4cac6d3a964844a7e/docs/order_to_role/state_2026-11-25/results_log.md)). This is transcribed from the log, not recomputed by this page's script. It is exploratory.

## 3. From storage to answer: the layer pipeline

Three interventions trace a candidate question-to-answer pathway across depth. It is an account that the interventions support, not a uniquely established mechanism (see §9). All three are development results, plotted on each model's own relative depth:

- **Swap the whole question.** Replace all question tokens of the failing run with those of the working run, at one layer, from that layer up. Early on this repairs the answer; it stops working at the depth where the question's contribution has already been passed to the answer position (OTR-14).
- **Patch the answer position.** Copy the residual stream at the answer position from the working run. This starts to repair the answer at the same depth (OTR-09, OTR-14).
- **The "by" token.** Swap only the state of "by" from the failing into the working question and measure the damage (OTR-13).

<p align="center"><img src="results/figures/fig3_question_to_answer.svg" alt="Five panels: whole-question swap repairs early and middle layers and drops to zero at a model-specific depth where answer-position patching rises; the 'by' damage curve peaks before that depth." width="100%"></p>

*Development data, 64 items per model with family-bootstrap bands for the two swap curves. Dashed line = frozen handover layer. Source: [`layer_curves_dev.json`](results/tables/layer_curves_dev.json).*

The same order holds in all five models: **role peak and "by" peak first, answer handover later**. The depths differ widely, from 41% of the network in OLMo to 84% in Qwen3.8:

<p align="center"><img src="results/figures/fig4_layer_order.svg" alt="Dumbbell chart: for each model, the 'by' peak and role peak lie before the answer handover; handover at layer 40 of 60 (Gemma), 54 of 64 (Qwen3.8), 52 of 64 (Granite), 22 of 40 (phi-4), 26 of 64 (OLMo)." width="80%"></p>

| Model | Layers | Role peak | "by" peak | Handover (first repair ≥ .5) |
|:--|--:|--:|--:|--:|
| Gemma 4 31B | 60 | 28 | 28 | 40 |
| Qwen3.8 27B | 64 | 29 | 30 | 54 |
| Granite 4.2 30B | 64 | 37 | 28 | 52 |
| phi-4 14B | 40 | 15 | 8 | 22 |
| OLMo 3.1 32B | 64 | 18 | 8 | 26 |

These are the frozen development layers ([FREEZE.md §4](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/blob/9c437928f61351a72e8d7be4cac6d3a964844a7e/docs/order_to_role/FREEZE.md)); the script recomputes the handover and "by" layers from the raw curves and gets the same values. **The handover layer reappeared exactly on held-out names in all five models (C4) [test0]**, and on Wikipedia sentences in Gemma, Granite and phi-4 (OLMo 2–4 layers earlier; development). The temporal ordering is a description, not a proof of a serial causal chain; the per-token interventions are tested separately ([LAYERS](LAYERS.md)).

## 4. Twenty heads repair a substantial, model-dependent share of the error

Ranking single attention heads by how much they repair the failing answer, on one part of the development families, gives a top-20 set per model. On the remaining development families:

| Model | Top-20 heads: repair | 20 random heads, same layers | Items flipped to the correct name |
|:--|--:|--:|--:|
| Gemma 4 31B | .82 | .05 | 100% |
| phi-4 14B | .75 | .05 | 100% |
| Granite 4.2 30B | .50 | .01 | 100% |
| OLMo 3.1 32B | .42 | .00 | 88% |
| Qwen3.8 27B | .36 | .11 | 95% |

*Repair = share of the working–failing margin restored, per item. Source: [`layers_and_heads_dev.csv`](results/tables/layers_and_heads_dev.csv).*

**[test0]** The frozen heads beat random heads from the same layers in all five models (C5: top − random .36 to .75, all intervals above zero). phi-4 **fails C5** on its second frozen control. Replacing the heads' outputs with those from another item's failing run repaired .26 on its own, against a frozen limit of .10. This control turned out not to test item-specific content, so the Spanish/Galician addendum replaced it (C5b); [details](EVIDENCE.md#phi-4-c5).

<p align="center"><img src="results/figures/fig8_head_repair.svg" alt="Dumbbell chart: for each of seven models, the frozen top-20 heads repair .39 to .80 of the failing answer on held-out names, random heads near zero; Spanish, Galician and BX repair sits close to the English value." width="75%"></p>

*Held-out names (test0): frozen top-20 heads vs 20 random heads from the same layers; open markers = the same English heads on BX, Spanish and Galician test0. Source: [`results/confirmatory/`](results/confirmatory/).*

**Are the heads also needed? (development, exploratory).** Mean-ablating the same top-20 heads in correctly answered questions removes 51–82% of the agent margin in phi-4, Gemma, Qwen3.8 and Granite, and 16% in OLMo, whose head scan started after its handover. Twenty random heads from the same layers remove none of it. Most answers still name the agent (65–100%), so the heads carry much of the read-out but not all of it ([Interventions §4](INTERVENTIONS.md#4-knockout-and-steering-otr-12)). A later head search starting at 30% depth finds earlier heads in OLMo and Llama 70B that repair and remove considerably more ([§9](#9-follow-up-analyses-development-exploratory)); the frozen heads are kept as preregistered.

## 5. Stored correctly, retrieved wrongly

This is the study's sharpest result. **The models attend only to earlier tokens and the sentence comes before the question, so the hidden states of the names are identical under the working and the failing question, at every layer.** Whatever goes wrong happens when the question retrieves them, that is, when the question is read and a participant is selected. A follow-up shows both parts: the failing question is often read as a patient question, and errors also occur when it is read correctly ([§9](#9-follow-up-analyses-development-exploratory)).

- **The read-out weakens or reverses.** On items the model gets wrong under the failing question, the role coefficient falls well below its value under ordinary questions in every model (C3, C2 − C3 from .45 to 1.53) **[test0]**. In Qwen3.8, phi-4 and OLMo it changes sign (−0.19 to −0.70); in Gemma it drops to about zero and in Granite to +0.15 (test0 estimates).
- **The failure enters at "by".** Swapping only the state of "by" from the failing question into the working one damages the working answer: Granite 1.55, OLMo 1.12, Gemma .78, Qwen3.8 .59 and phi-4 .35 of the gap, at the "by" peak (development; C6 passes in all five models **[test0]**). "by" taken from a patient question ("Who was praised by someone?") damages the working answer too (C8, all five **[test0]**). The end of the question carries part of the difference as well, so "by" is the main entry point, not the only one.
- **The "by" signal reaches the answer through the heads (development, exploratory; OTR-16).** Patching the working question's "by" state into the failing run at the frozen "by" layer, and then letting only the 20 frozen heads see the change, reproduces most of that repair in Gemma (.81 [.78, .85]) and phi-4 (.82 [.78, .86]); holding the heads at their failing outputs while "by" is patched removes .83 [.80, .86] and .70 [.67, .74] of it. In OLMo the heads carry about half (.45 [.42, .48]; blocked .52 [.49, .55]). Twenty random heads from the same layers carry none (−.04 to .01). The single-layer "by" patch itself repairs only part of the gap in Gemma (0.17) and phi-4 (0.38), against 0.78 in OLMo, so this traces what the "by" signal does, not the whole error. In Qwen3.8 the patch at its frozen layer does not move the answer (median 0.00 logits; 20/124 items qualify), so its shares are not interpreted. Source: [`dev_otr16_ci.csv`](results/tables/dev_otr16_ci.csv), [figure](results/figures/fig6_otr16_mediation.svg).
- **The model still knows.** After the neutral prefix "Someone was V-ed by", the next-token prediction names the agent on 100% of Gemma's wrong items, 82% of Qwen3.8's and 84% of Granite's (C7 **[test0]**). For OLMo (.59) and phi-4 (.29) this holds only partly on development data, so no claim was made for them.

## 6. Beyond the templates: new words, languages and natural text

The 20 heads frozen on the English template sentences were applied, unchanged, to other materials:

<p align="center"><img src="results/figures/fig5_head_transfer.svg" alt="Dot plot: top-20 head repair per model across seven datasets stays roughly constant within each model (Gemma about .75 to .83, phi-4 .62 to .75, Granite .42 to .62, OLMo .35 to .45, Qwen3.8 .33 to .42), while random heads stay near zero." width="100%"></p>

| Model | BX English | Spanish | Galician | UD sentences | Wikipedia, real names | Wikipedia, neutral names | Random 20 (range) |
|:--|--:|--:|--:|--:|--:|--:|:--|
| Gemma 4 31B | .78 | .73 | .76 | .81 | .77 | .83 | .06 – .10 |
| phi-4 14B | .74 | .69 | .62 | .67 | .67 | .71 | .08 – .11 |
| Granite 4.2 30B | .50 | .59 | .62 | .52 | .42 | .46 | −.04 – .01 |
| OLMo 3.1 32B | .35 | .44 | .39 | .39 | .37 | .45 | −.01 – .00 |
| Qwen3.8 27B | .34 | .36 | .34 | .42 | .33 | .35 | −.15 – −.04 |

*Development data. Source: [`head_transfer_dev.csv`](results/tables/head_transfer_dev.csv), which also gives item counts, the overlap with heads ranked afresh on each set (13–19 of 20) and the handover layer per set. WIKI-ROLES v0.2 (Qwen3.8 now included).*

- **Each model keeps its own level of repair across materials**, so the heads are not fitted to the templates.
- **Real and neutral names agree**, so the effect does not come from what the model knows about real people.
- **Spanish and Galician [test0]:** the English heads repair Spanish and Galician answers in all five models (XL-C5), and the repair carries item-specific content (XL-C5b). The failing question fails in both languages (XL-C1), and the names carry their role (XL-C2). Unlike English, grammatical function is also positive in Spanish (e.g. phi-4: role .35, function .34). Gemma **fails XL-C3 in Spanish**: its read-out difference is +0.11 with an interval that includes zero, as the development data had predicted.

## 7. Held-out confirmation

| Set | Claims | Pass | Fail | Not claimed |
|:--|:--|--:|--:|--:|
| English core, test0 | C1–C8 × 5 models (C7 for 3) | **37** | 1 (phi-4 C5) | 2 |
| English BX replication, test0 | C2, C3, C5 × 5 | **15** | 0 | – |
| Spanish, test0 (primary) | XL-C1–C5b × 5 | **29** | 1 (Gemma XL-C3) | – |
| Galician, test0 (secondary) | XL-C1–C5b × 5 | **30** | 0 | – |
| 70B addendum, English core, test0 | C1–C8 × 2 models | **16** | 0 | – |
| 70B addendum, BX replication, test0 | C2, C3, C5 × 2 | **6** | 0 | – |

<p align="center"><img src="results/figures/fig7_heldout_forest.svg" alt="Small multiples, one per frozen claim: for all seven models the estimate and its 95% interval lie beyond the pass threshold, except phi-4 on C5, which fails a control." width="100%"></p>

*Every frozen claim on held-out names (test0), seven models; dashed line = pass threshold. The 70B models are the separate addendum. Source: [`results/confirmatory/`](results/confirmatory/).*

Scored with the frozen scorer `otr_freeze_score.py` v1.1.0 (2,000 family-bootstrap resamples, seed 2026) on the archived test0 outputs. No multiple-comparison correction is applied, as stated in the freeze. The 70B rows come from a separate addendum ([FREEZE_70B.md](../../docs/order_to_role/FREEZE_70B.md), frozen 28 Nov from 70B dev runs only) and are scored with scorer v1.2.0 (`--set 70b`, 1 Dec); they are reported as their own block, not added to the core count. Full matrices with estimates and intervals: [Evidence ledger §1](EVIDENCE.md#1-confirmatory-results-test-set-0). Raw scorer output: [`results/confirmatory/`](results/confirmatory/). This scoring was produced for this page from the archived outputs, without rerunning any model or opening test sets 1–3.

### Test2 confirmation (12 Dec 2026)

Three development analyses were subsequently tested under [FREEZE_TEST2.md](../../docs/order_to_role/FREEZE_TEST2.md), committed at `67115e1` before the test2 runs. **All 53 claimed checks pass: 0 FAIL, 24 not claimed, no scoring errors.** The freeze was made after earlier test results were available. These are separate follow-up claims, not additions to the original C1–C8 count. Test set 3 was used later, for the block below.

| Block | Frozen question | PASS | FAIL | Not claimed |
|:--|:--|--:|--:|--:|
| D: OTR-17, seven models | Role-direction share in passives/clefts; its contrast with actives; order share in actives; random-direction control | 27 | 0 | 1 |
| R: OTR-21, seven models | Selective retention of the frozen heads, with the frozen scope and interpretability predictions | 11 | 0 | 17 |
| S: OTR-03 slot audit, five core models | Second-name role coefficient; second minus first; first-name upper bound | 15 | 0 | 6 |

**Role directions (D).** The rank-one role direction carries at least half the whole-state reference movement in passives and clefts at the lower confidence bound in all seven models. Its share is larger there than in actives. The active order-swap prediction passes in the six models for which it was claimed; Qwen3.8 remains “not claimed.” The mean absolute random-direction share stays below .05 in every model. As in development, directions are fitted on half the test2 families and evaluated on the other half; these are English core-stimulus tests.

**Selective retention (R).** Keeping the frozen heads while mean-ablating the other heads in `from_first` meets both working-margin and working–failing-gap rules in Gemma, phi-4, Granite and Llama 70B, including the paired comparison with random heads. Qwen2.5 72B passes its scope-dependent prediction: retention is high in `head_layers` and low in `from_first`, with both gates passing. Qwen3.8 and OLMo pass the prediction that all-head ablation removes less than half the working margin; their retention estimates are therefore not interpreted. Ablation means still come from development folds 0–2; evaluation uses 32 test2 items per construction, seed 2026.

**Name slots (S).** All three coefficient predictions hold in each of the five core models. The frozen test confirms more role information at the second name than the first, with subjecthood controlled by the within-slot regression. It does not claim that every name position carries its role.

Scorer: [`otr_t2_score.py`](../../scripts/otr_t2_score.py) at `39ff675`, unchanged. Raw results: `0044cda` (D/S), `9093212` (R). The [append-only scoring record](../../docs/order_to_role/FREEZE_TEST2.md#scoring-12-dec-2026) gives every model–claim estimate, interval and gate. Machine-readable sources are [`test2_score.json`](results/confirmatory/test2_score.json), including input checksums, and [`test2_summary.csv`](results/tables/test2_summary.csv), with one row per model and claim. Intervals use 2,000 family resamples, seed 2026, paired for contrasts; D4 and R4 use point-estimate rules without intervals. No multiplicity correction is applied. [Job log](../../docs/order_to_role/test2_attempts.md).

### Test3 confirmation

Two development analyses were tested once on test set 3 under [FREEZE_TEST3.md](../../docs/order_to_role/FREEZE_TEST3.md). The freeze was committed before any test3 run and written after all earlier results were available. Its third revision, also before test3 was opened, reworded only how Y1 is interpreted, after the development control-head scan; the predictions did not change. The 20 control heads per model were chosen on development data by the freeze's fixed rule and committed before test3 was opened. **Every prediction passes.**

| Block | Prediction | Rule | Result |
|:--|:--|:--|:--|
| X: OTR-22 role-direction transfer | X1: fitted on actives and passives, tested on clefts | role-swap shift towards the other name, interval below 0, in ≥ 5 of 7 models | **7/7** |
| | X2: fitted on clefts, tested on actives and passives | same | **7/7** |
| | X3: random one-direction swaps | mean size < 1/5 of the role swap wherever X1/X2 holds | **14/14** |
| | X4: share of the whole-state effect, actives/passives → clefts | ≥ .30 in ≥ 4 of 7 | **6/7** |
| | X5: random edits of the same size as the role swap | mean size < 1/2 of the role swap in ≥ 5 of 7, per direction | **6/7** in each direction |
| Y: OTR-23 head baseline | Y1: repair by the frozen top-20 minus repair by 20 control heads | paired interval above 0 in ≥ 5 of 7 | **7/7** |

**Transfer (X).** The role direction carries across construction families in both directions, but asymmetrically: it moves .27–.51 of the whole-state effect from actives/passives to clefts, and .05–.14 the other way. In Gemma, random edits of the same size move the answer as much as the role swap or more, in both directions, so Gemma's direction is not specific by this test. Source: [`test3_transfer.csv`](results/tables/test3_transfer.csv).

**Head baseline (Y).** The control heads are the 20 best heads for the ordinary agent-versus-patient question that are not in the frozen set; on development data 10–19 of the frozen top-20 are also among the best heads for that ordinary question ([`dev_control_head_overlap.csv`](results/tables/dev_control_head_overlap.csv)).

| Model | Frozen top-20 | Control 20 | Random 20 | Frozen − control [95% CI] |
|:--|--:|--:|--:|:--|
| Gemma 4 31B | .79 | .30 | .02 | .49 [.46, .52] |
| phi-4 14B | .74 | .29 | .04 | .45 [.43, .46] |
| Llama 3.3 70B | .48 | .09 | .00 | .39 [.37, .42] |
| OLMo 3.1 32B | .40 | .07 | .00 | .32 [.28, .36] |
| Qwen3.8 27B | .37 | .05 | .02 | .32 [.29, .35] |
| Granite 4.2 30B | .54 | .25 | .01 | .29 [.26, .32] |
| Qwen2.5 72B | .43 | .23 | .00 | .20 [.18, .21] |

*Repair of the failing answer, test3; paired over items, 2,000 family resamples, seed 2026. Source: [`test3_head_baseline.csv`](results/tables/test3_head_baseline.csv).*

Reported, not claimed: removing the frozen heads keeps .16–.80 of the working-question margin, against .68–1.04 for the control heads and 1.00–1.13 for random heads, with similar patterns for the ordinary agent and patient questions ([`test3_head_removal.csv`](results/tables/test3_head_removal.csv)). The selected heads thus support participant selection in general, and the repair is concentrated in them.

Runners: `otr22_direction_transfer.py` v1.1.0, `otr09_answer_patching.py` and `otr19_head_knockout.py` unchanged. The freeze's rules are applied to the raw outputs by [`followup_tables.py`](analysis/followup_tables.py). [Job log](../../docs/order_to_role/test3_attempts.md).

## 8. Larger models

Two 70B-class models from two further labs were added under their own freeze ([FREEZE_70B.md](../../docs/order_to_role/FREEZE_70B.md)): layers and heads were chosen on development data only, frozen on 28 November, and test0 was then run once.

| Model | Layers | Handover (frozen; test0 first crossing) | Top-20 heads − random, test0 (C5) | Role layer: role coefficient, test0 (C2) | Held-out claims |
|:--|--:|--:|:--|:--|:--|
| Llama 3.3 70B Instruct | 80 | 38; 38 | .47 [.45, .50] | 34: 1.56 [1.43, 1.70] (function .08) | **[test0]** 8/8, BX 3/3 |
| Qwen2.5 72B Instruct | 80 | 58; 58 | .38 [.35, .40] | 48: 1.93 [1.81, 2.04] (function −.37) | **[test0]** 8/8, BX 3/3 |

**[test0]** Every frozen claim holds in both models: the failing question fails selectively, the names carry their role at the frozen layer, the read-out is weaker on wrong items, the handover sits at the frozen layer, the frozen heads repair the answer (with both controls below the limit), "by" carries the failure, and the models know the agent but answer with the patient. The role code on the names is larger than in any of the five core models. Matrices: [Evidence ledger §1](EVIDENCE.md#70b-addendum-separate-block-not-merged-into-the-core-3738). Development profile: [`big_models_dev_exploratory.csv`](results/tables/big_models_dev_exploratory.csv).

## 9. Follow-up analyses (development, exploratory)

These analyses were run after the last frozen block, mostly to test explanations of the failure. None of them was frozen, and none uses a test set except the re-analysis of stored test0 transplants in the first item.

- **The weaker read-out is not only a property of wrong answers.** Over all failing-question items, correct and wrong, the role coefficient stays below its ordinary-question value in all seven models (ordinary minus failing .31 to 2.25, all intervals above zero), and is reliably negative in Qwen3.8, phi-4, OLMo and Llama 70B. Re-analysis of the stored test0 transplants: [`test0_c3_unconditional.csv`](results/tables/test0_c3_unconditional.csv), [`c3_unconditional.py`](analysis/c3_unconditional.py).
- **The failing question is often read as a patient question (OTR-25).** Asked to rewrite the failing question in their own words, the models turn it into a patient question ("Who did Maria blame?") in 3% (Llama 70B) to 62% (phi-4) of items; ordinary agent and patient questions are rewritten the wrong way in at most 3%. In Gemma, Qwen3.8, OLMo, Granite and Qwen2.5, answers are more accurate when the rewrite asks for the agent (gap .21 to .56, intervals above zero); the gap holds within construction in all five and within verb in four (Granite: .00). Many errors also follow a correct rewrite (Qwen3.8 64% of errors, Llama 51%, Granite 40%), and phi-4 is wrong whatever its rewrite. The failure thus has two observable parts, reading the question and selecting the participant, in proportions that differ by model. The rewrite is a separate generation from the answer. A forced-choice version of this probe is not interpreted: its patient option repeats the failing question's words, and Qwen3.8 prefers the first option. Sources: [`dev_question_reading.csv`](results/tables/dev_question_reading.csv), [`dev_question_reading_gap.csv`](results/tables/dev_question_reading_gap.csv).
- **Putting the question first does not help (OTR-24).** With the question before the sentence, so that the names are read with the question in view, failing-question accuracy falls in six of seven models (e.g. Gemma .73 → .34, Qwen3.8 .57 → .05, Llama 70B .73 → .24). The handover stays at the same relative depth in four models and moves slightly in three, and 13–19 of the top-20 heads are shared between the two prompt orders. The sentence-first rerun reproduces every frozen top-20 exactly. Source: [`dev_question_first.csv`](results/tables/dev_question_first.csv).
- **Searching for heads from 30% depth (OTR-26).** The frozen head scan started at 55% depth. Started at 30%, it returns the same 20 heads in Gemma, Qwen3.8, Granite and Qwen2.5. In OLMo 16 of the new 20 lie below 55% depth; they repair .80 of the gap (frozen heads .42), and removing them keeps .31 of the working-question margin (frozen .84). Llama 70B: repair .60 vs .47, margin kept .36 vs .55. phi-4: repair .88 vs .75. The frozen results stand as preregistered; the frozen sets understate the head effects in OLMo and Llama 70B. Source: [`dev_head_search_30.csv`](results/tables/dev_head_search_30.csv).

Tables: [`followup_tables.py`](analysis/followup_tables.py) (OTR-22 to OTR-26) and [`c3_unconditional.py`](analysis/c3_unconditional.py).

## 10. What these results do not show

- **They do not show a complete or unique native pathway.** Interventions show that information at a layer or head is sufficient to change the answer. Knockout reduces much of the margin and changes some answers, while most answers survive (development only). The layer order is descriptive.
- **They do not show that models "have" thematic roles in a theoretical sense.** The states are organised by role, and psych verbs point to thematic rather than subject coding (development only).
- **The repair numbers are not accuracies.** They are per-item shares of a logit-margin gap, computed on items with a large enough gap.
- **The natural-text sets (UD, WIKI-ROLES) have no held-out split.** They are validation, not confirmation.
- **Swedish is excluded** until a native speaker checks the materials. The Spanish and Galician materials were checked by one native speaker, who is an author. Galician uses a widespread but non-normative prepositional accusative ([FREEZE_XL §6](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/blob/9c437928f61351a72e8d7be4cac6d3a964844a7e/docs/order_to_role/FREEZE_XL.md)).
- **Transfer of the role direction is asymmetric,** and in Gemma it is not specific by the equal-size control (test3, above).
- **Reading and selection are separated only behaviourally.** The rewrite probe shows how a model can read the question, in a separate generation, not how it read it while answering.
- **One family of failing questions.** We locate where it enters ("by", the end of the question), but do not give a general account of which questions fail.

See the [evidence ledger](EVIDENCE.md) for all failed, inconclusive, dropped and ongoing analyses.

## Development summary

Moved from the Paper II front page on 1 December 2026; the front page now shows the held-out (test0) values.

| Model | Failing / working question, dev | Role coefficient at role layer, dev [95% CI] | Handover layer | 20 frozen heads vs 20 random, held-out dev | Test set 0: English · BX · Spanish · Galician |
|:--|:--|:--|:--|:--|:--|
| Gemma 4 31B | 69% / 100% | 1.08 [0.92, 1.21] | 40 of 60 | .82 vs .05 | 8/8 · 3/3 · 5/6 · 6/6 |
| Qwen3.8 27B | 52% / 97% | 0.58 [0.54, 0.62] | 54 of 64 | .36 vs .11 | 8/8 · 3/3 · 6/6 · 6/6 |
| phi-4 14B | 11% / 89% | 0.59 [0.53, 0.65] | 22 of 40 | .75 vs .05 | 6/7 · 3/3 · 6/6 · 6/6 |
| OLMo 3.1 32B | 68% / 100% | 0.53 [0.46, 0.58] | 26 of 64 | .42 vs .00 | 7/7 · 3/3 · 6/6 · 6/6 |
| Granite 4.2 30B | 80% / 99% | 0.75 [0.64, 0.84] | 52 of 64 | .50 vs .01 | 8/8 · 3/3 · 6/6 · 6/6 |

Failing question: *"Who was someone V-ed by?"*; working question: *"Who was the V-ing done by?"* (generation, "Reply with one name only."). Test-set counts are claims passed out of claims made (C7 is not claimed for phi-4 or OLMo). The two failures are phi-4 C5 (its control heads also repair, .26 against a .10 limit) and Gemma Spanish C3 (CI [−0.01, 0.23]); both are kept and explained in the [evidence ledger](EVIDENCE.md#notes-on-the-confirmatory-results). Sources: [`behaviour_dev.csv`](results/tables/behaviour_dev.csv), [`role_code_dev.csv`](results/tables/role_code_dev.csv), [`layers_and_heads_dev.csv`](results/tables/layers_and_heads_dev.csv), [`confirmatory_test0.csv`](results/tables/confirmatory_test0.csv).
