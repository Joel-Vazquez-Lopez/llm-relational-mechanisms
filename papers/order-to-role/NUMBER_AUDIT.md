# Manuscript number audit

Snapshot SHA-256: `1f92af936b3d8ad1609fc39324481ba7720e09fc49cd4ab95ebc09f3f5d9f0f3`. Audited against main `05936bb` and the live Overleaf source on 7 December 2026. The read-only browser capture matched the local snapshot (69,567 characters; matching independent whole-text fingerprints). No manuscript text was changed.

Scope: abstract, introduction, results and discussion, including figure captions and both numerical tables embedded in Results. Each occurrence has a reviewed source-field mapping; repeated numbers are recorded separately. Model version identifiers (for example phi-4 and Qwen3.8), citation keys, reference/label identifiers and LaTeX layout dimensions are excluded. Explicit parameter ranges and counts are included. Positional words first/second and temporal once are not treated as empirical quantities. DESIGN denotes a methodological count or threshold; DOCUMENTED denotes a stated release/model size rather than a new independent measurement.

Re-run with `python papers/order-to-role/analysis/number_audit.py --manuscript /path/to/acl_latex.tex`. The script rejects a changed manuscript hash rather than silently reusing this map. The full machine-readable occurrence ledger is [number_audit.csv](results/tables/number_audit.csv).

Coverage: **323 numeric occurrences**; **1 MISSING**, **1 MISMATCH**, **3 NEEDS_QUALIFIER**. A matching rounded value verifies the reported number, not the strength of the surrounding scientific interpretation.

## Missing, mismatching or qualified occurrences

- **NEEDS_QUALIFIER 1.6**, Abstract, source line 26: `five` vs source `6`. The manuscript says five; six point estimates are negative. Five intervals are wholly negative. Source: `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json` — `count(C3.role_failing_wrong < 0)`.
- **MISSING 3.1**, Introduction, source line 33: `1B` vs source `None`. No primary-paper model-size table was checked in this repository audit. Source: `MISSING` — `Introduction citation aljaafari-etal-2026-emergence: approximate model-size ceiling`.
- **NEEDS_QUALIFIER 8.3**, Introduction, source line 44: `five` vs source `6`. The manuscript says five; six point estimates are negative. Five intervals are wholly negative. Source: `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json` — `count(C3.role_failing_wrong < 0)`.
- **MISMATCH 24.9**, Results, source line 229: `fifth` vs source `3`. P3 failed; P5 passed. P3 is a >=.90 in >=6/7 criterion, not a strict active-sentence necessity claim. Source: `papers/order-to-role/results/tables/sp_battery_predictions.json` — `failed prediction ID`.
- **NEEDS_QUALIFIER 27.2**, Results, source line 238: `five` vs source `6`. The manuscript says five; six point estimates are negative. Five intervals are wholly negative. Source: `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json` — `count(C3.role_failing_wrong < 0)`.

## Additional interpretation and currency notes

- The C3 point estimate is negative in six models; the interval is wholly below zero in five. The five-model reversal wording needs to state that confidence-interval criterion. Gemma is the additional negative point estimate.
- The question-family battery failed P3, not P5. P3 predicted >=.90 on passive sentences in at least six of seven models; five met it. P5 concerns the hardest preposition frame and passed.
- The older knockout paragraph describes OTR-12 development results, correctly matching that older table. It does not report the separately frozen OTR-19 test1 result. New OTR-19 TeX exports are provided separately; OTR-20 is also absent from this manuscript snapshot.
- Outside the requested four sections, the Methods claim that test sets 1–3 remain unopened is stale: OTR-19 used test1 under FREEZE_KNOCKOUT.md. This audit does not edit that sentence.
- The mediation statement that random heads carry “none” is an approximation: Granite through_random=.0278, with interval [.0112,.0434] in dev_otr16_ci.csv. Preserve the conditional by-effect denominator and the Qwen3.8 low-coverage exclusion.
- C5 switching percentages use the frozen transfer k=20 all_items/random_same_layers comparison. They are conditional next-token switching rates, not generated-answer accuracies.
- WIKI-ROLES 7,923 is the documented released count after loader exclusions, not the raw extraction kept total. The item file was not downloaded again in this audit.

## Occurrence ledger

| ID | Section / source line | Reported | Stored / derived | Status | Source and field |
|:--|:--|:--|:--|:--|:--|
| 1.1 | Abstract:26 | one | 1 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 1.2 | Abstract:26 | seven | 7 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(unique table model keys)` |
| 1.3 | Abstract:26 | 14B | 14 | DOCUMENTED | `papers/order-to-role/analysis/build_results.py — MODELS labels: phi-4 14B` |
| 1.4 | Abstract:26 | 72B | 72 | DOCUMENTED | `papers/order-to-role/analysis/build_results.py — large-model labels: Qwen2.5 72B` |
| 1.5 | Abstract:26 | single | 1 | DESIGN | `results/otr17_google__gemma-4-31B-it_dev_20261204T142544.json — results[role_layer].summary.swap_role_k1: rank-one edit` |
| 1.6 | Abstract:26 | five | 6 | NEEDS_QUALIFIER | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(C3.role_failing_wrong < 0)` |
| 1.7 | Abstract:26 | 20 | 20 | VERIFIED | `results/otr09_google__gemma-4-31B-it_dev_20261118T164326.json — len(head_scan.top20); lists frozen separately by model` |
| 1.8 | Abstract:26 | Twenty | 20 | VERIFIED | `results/otr09_google__gemma-4-31B-it_dev_20261118T164326.json — len(head_scan.top20); lists frozen separately by model` |
| 1.9 | Abstract:26 | two | 2 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_*.json — count(FAIL over six named blocks)` |
| 1.10 | Abstract:26 | seven | 7 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(unique table model keys)` |
| 1.11 | Abstract:26 | three | 3 | DESIGN | `docs/order_to_role/FREEZE.md + FREEZE_XL.md — English, Spanish, Galician; language count` |
| 1.12 | Abstract:26 | five | 5 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — count(prediction not none); each fs1_matches_prediction=True` |
| 1.13 | Abstract:26 | 7,923 | 7923 | DOCUMENTED | `src/relational_lab/experiments/THIRD_PARTY_DATA.md:20 — released v0.2 item count = 8,145 extracted - 222 loader exclusions` |
| 2.1 | Introduction:31 | one | 1 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 2.2 | Introduction:31 | two | 2 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 3.1 | Introduction:33 | 1B | — | MISSING | `MISSING — Introduction citation aljaafari-etal-2026-emergence: approximate model-size ceiling` |
| 4.1 | Introduction:35 | two | 2 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 5.1 | Introduction:37 | three | 3 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 5.2 | Introduction:37 | four | 4 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 5.3 | Introduction:37 | one | 1 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 5.4 | Introduction:37 | three | 3 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 5.5 | Introduction:37 | seven | 7 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(unique table model keys)` |
| 5.6 | Introduction:37 | six | 6 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(distinct model-ID provider prefixes)` |
| 6.1 | Introduction:39 | four | 4 | DESIGN | `manuscript snapshot — Introduction: count of contribution list items` |
| 7.1 | Introduction:41 | seven | 7 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(unique table model keys)` |
| 7.2 | Introduction:41 | single | 1 | DESIGN | `results/otr17_google__gemma-4-31B-it_dev_20261204T142544.json — results[role_layer].summary.swap_role_k1: rank-one edit` |
| 8.1 | Introduction:44 | six | 6 | VERIFIED | `papers/order-to-role/results/tables/prompt_formats_dev.csv — count(unique format)` |
| 8.2 | Introduction:44 | seven | 7 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(unique table model keys)` |
| 8.3 | Introduction:44 | five | 6 | NEEDS_QUALIFIER | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(C3.role_failing_wrong < 0)` |
| 8.4 | Introduction:44 | five | 5 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — count(prediction not none); each fs1_matches_prediction=True` |
| 8.5 | Introduction:44 | five | 5 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — count(prediction not none); each fs1_matches_prediction=True` |
| 9.1 | Introduction:46 | half | 0.5 | DESIGN | `docs/order_to_role/FREEZE.md — C4 handover: residual repair >= .5` |
| 9.2 | Introduction:46 | two | 2 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 9.3 | Introduction:46 | 41 | 40.625 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — 100 * frozen[allenai/Olmo-3.1-32B-Instruct].handover / n_layers` |
| 9.4 | Introduction:46 | 84 | 84.375 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — 100 * frozen[Qwen/Qwen3.8-27B].handover / n_layers` |
| 9.5 | Introduction:46 | seven | 7 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(unique table model keys)` |
| 10.1 | Introduction:48 | 20 | 20 | VERIFIED | `results/otr09_google__gemma-4-31B-it_dev_20261118T164326.json — len(head_scan.top20); lists frozen separately by model` |
| 10.2 | Introduction:48 | .39 | 0.3882 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — min(value); row model=Qwen/Qwen3.8-27B, C5.top` |
| 10.3 | Introduction:48 | .80 | 0.803 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — max(value); row model=google/gemma-4-31B-it, C5.top` |
| 10.4 | Introduction:48 | two | 2 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 10.5 | Introduction:48 | .05 | 0.048 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — max(value); row model=google/gemma-4-31B-it, C5.random` |
| 10.6 | Introduction:48 | 82 | 82.22 | VERIFIED | `papers/order-to-role/results/tables/test0_head_flips.csv — min(100*top20_flip_to_correct), set=core; model=OLMo` |
| 10.7 | Introduction:48 | 100 | 100 | VERIFIED | `papers/order-to-role/results/tables/test0_head_flips.csv — max(100*top20_flip_to_correct), set=core; model=Gemma` |
| 10.8 | Introduction:48 | 1 | 1.33 | VERIFIED | `papers/order-to-role/results/tables/test0_head_flips.csv — min(100*random20_flip_to_correct), set=core; model=OLMo` |
| 10.9 | Introduction:48 | 10 | 10 | VERIFIED | `papers/order-to-role/results/tables/test0_head_flips.csv — max(100*random20_flip_to_correct), set=core; model=Gemma` |
| 11.1 | Introduction:51 | two | 2 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_*.json — count(FAIL over six named blocks)` |
| 11.2 | Introduction:51 | two | 2 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_*.json — count(FAIL over six named blocks)` |
| 12.1 | Results:141 | two | 2 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 13.1 | Results:149 | 2,000 | 2000 | VERIFIED | `results/otr17_google__gemma-4-31B-it_dev_20261204T142544.json — n_boot` |
| 14.1 | Results:156 | five | 5 | VERIFIED | `papers/order-to-role/results/tables/otr18_compass_dev.csv — count(unique layer), model=Gemma` |
| 14.2 | Results:156 | 15 | 15 | VERIFIED | `papers/order-to-role/results/tables/otr18_compass_dev.csv — min(100*rel_depth), model=Gemma` |
| 14.3 | Results:156 | 75 | 75 | VERIFIED | `papers/order-to-role/results/tables/otr18_compass_dev.csv — max(100*rel_depth), model=Gemma` |
| 14.4 | Results:156 | seven | 7 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(unique table model keys)` |
| 15.1 | Results:160 | one | 1 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 15.2 | Results:160 | single | 1 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 15.3 | Results:160 | four | 4 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 15.4 | Results:160 | three | 3 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 16.1 | Results:162 | three | 3 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 16.2 | Results:162 | .45 | 0.4487219 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[microsoft/phi-4].C2.role` |
| 16.3 | Results:162 | 1.93 | 1.9258218 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — table[Qwen/Qwen2.5-72B-Instruct].C2.role` |
| 16.4 | Results:162 | seven | 7 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(unique table model keys)` |
| 16.5 | Results:162 | -.37 | -0.37113425 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — table[Qwen/Qwen2.5-72B-Instruct].C2.function` |
| 16.6 | Results:162 | .36 | 0.36114263 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[ibm-granite/granite-4.2-30b].C2.function` |
| 16.7 | Results:162 | .45 | 0.4499285 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=Gemma, stimuli=core, order` |
| 16.8 | Results:162 | .38 | 0.37502444 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=phi-4, stimuli=core, order` |
| 16.9 | Results:162 | .24 | 0.24039926 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=Granite, stimuli=core, order` |
| 16.10 | Results:162 | .56 | 0.55747386 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=Llama 3.3 70B, stimuli=core, order` |
| 16.11 | Results:162 | one | 1 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 17.1 | Results:164 | .01 | 0.0092656783 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_es.json — table[microsoft/phi-4].C2.role_minus_function` |
| 17.2 | Results:164 | .39 | 0.39004731 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_es.json — table[google/gemma-4-31B-it].C2.role_minus_function` |
| 17.3 | Results:164 | .24 | 0.23876135 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[ibm-granite/granite-4.2-30b].C2.role_minus_function` |
| 17.4 | Results:164 | 1.25 | 1.2527695 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[google/gemma-4-31B-it].C2.role_minus_function` |
| 17.5 | Results:164 | five | 5 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — count(table model keys)` |
| 18.1 | Results:166 | .03 | 0.0328 | VERIFIED | `papers/order-to-role/results/tables/c2_slot_audit_dev.csv — min(contrast_first_nonsubj); row model=OLMo, stimuli=core` |
| 18.2 | Results:166 | .30 | 0.2992 | VERIFIED | `papers/order-to-role/results/tables/c2_slot_audit_dev.csv — max(contrast_first_nonsubj); row model=Gemma, stimuli=core` |
| 18.3 | Results:166 | 1.57 | 1.5677 | VERIFIED | `papers/order-to-role/results/tables/c2_slot_audit_dev.csv — min(contrast_second_nonsubj); row model=OLMo, stimuli=core` |
| 18.4 | Results:166 | 2.88 | 2.8831 | VERIFIED | `papers/order-to-role/results/tables/c2_slot_audit_dev.csv — max(contrast_second_nonsubj); row model=Gemma, stimuli=core` |
| 18.5 | Results:166 | .48 | 0.4757 | VERIFIED | `papers/order-to-role/results/tables/c2_slot_audit_dev.csv — min(contrast_second_subj); row model=Qwen3.8, stimuli=core` |
| 18.6 | Results:166 | 1.15 | 1.1508 | VERIFIED | `papers/order-to-role/results/tables/c2_slot_audit_dev.csv — max(contrast_second_subj); row model=Gemma, stimuli=core` |
| 18.7 | Results:166 | five | 5 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — count(table model keys)` |
| 19.1 | Results:171 | 95 | 95 | DESIGN | `scripts/otr_freeze_score.py — 95% percentile intervals (2.5th,97.5th percentiles)` |
| 20.1 | Results:196 | one | 1 | DESIGN | `results/otr17_google__gemma-4-31B-it_dev_20261204T142544.json — results[role_layer].summary.swap_role_k1: rank-one edit` |
| 20.2 | Results:196 | two | 2 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 20.3 | Results:196 | .50 | 0.5025 | VERIFIED | `papers/order-to-role/results/tables/otr17_summary_dev.csv — min(share_role_k1); row model=OLMo, ` |
| 20.4 | Results:196 | .80 | 0.803 | VERIFIED | `papers/order-to-role/results/tables/otr17_summary_dev.csv — max(share_role_k1); row model=Llama 70B, ` |
| 20.5 | Results:196 | .67 | 0.67276757 | VERIFIED | `papers/order-to-role/results/tables/otr17_by_construction_dev.csv — min(share); row model=OLMo, group=Passives and clefts; swap_role_k1.movement / reference.movement` |
| 20.6 | Results:196 | .92 | 0.92097381 | VERIFIED | `papers/order-to-role/results/tables/otr17_by_construction_dev.csv — max(share); row model=Llama 70B, group=Passives and clefts; swap_role_k1.movement / reference.movement` |
| 20.7 | Results:196 | six | 6 | VERIFIED | `papers/order-to-role/results/tables/otr17_by_construction_dev.csv — count(group=Plain actives, edit=swap_order, movement>0)` |
| 20.8 | Results:196 | seven | 7 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(unique table model keys)` |
| 21.1 | Results:199 | two | 2 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 21.2 | Results:199 | seven | 7 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(unique table model keys)` |
| 22.1 | Results:225 | seven | 7 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(unique table model keys)` |
| 22.2 | Results:225 | one | 1 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 22.3 | Results:225 | .83 | 0.828125 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[ibm-granite/granite-4.2-30b].C1.failing` |
| 22.4 | Results:225 | .13 | 0.13476562 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[microsoft/phi-4].C1.failing` |
| 22.5 | Results:225 | .13 | 0.1319 | VERIFIED | `papers/order-to-role/results/tables/dev_behaviour_ci.csv — min(bx_failing); row model=phi-4, ` |
| 22.6 | Results:225 | .86 | 0.8597 | VERIFIED | `papers/order-to-role/results/tables/dev_behaviour_ci.csv — max(bx_failing); row model=Gemma, ` |
| 22.7 | Results:225 | .88 | 0.8826 | VERIFIED | `papers/order-to-role/results/tables/dev_behaviour_ci.csv — min(bx_ordinary); row model=OLMo, ` |
| 23.1 | Results:227 | .72 | 0.71875 | VERIFIED | `results/otrgen_Qwen__Qwen3.8-27B_dev_q-by-whom-was-someone-past_20261126T074509.json — generation_accuracy; question=By whom was someone {past}?` |
| 23.2 | Results:227 | .96 | 0.95703125 | VERIFIED | `results/otrgen_ibm-granite__granite-4.2-30b_dev_q-by-whom-was-someone-past_20261126T080532.json — generation_accuracy; question=By whom was someone {past}?` |
| 23.3 | Results:227 | .11 | 0.10546875 | VERIFIED | `results/otrgen_microsoft__phi-4_dev_q-who-was-someone-past-by_20261126T065253.json — generation_accuracy; question=Who was someone {past} by?` |
| 23.4 | Results:227 | .80 | 0.796875 | VERIFIED | `results/otrgen_ibm-granite__granite-4.2-30b_dev_q-who-was-someone-past-by_20261126T075442.json — generation_accuracy; question=Who was someone {past} by?` |
| 23.5 | Results:227 | five | 5 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — count(table model keys)` |
| 23.6 | Results:227 | 1.00 | 1 | VERIFIED | `results/otrgen_google__gemma-4-31B-it_dev_q-who-was-patient-past-by_20261126T064805.json — generation_accuracy; question=Who was {patient} {past} by?` |
| 23.7 | Results:227 | .88 | 0.8828125 | VERIFIED | `results/otrgen_Qwen__Qwen3.8-27B_dev_q-who-past-someone_20261126T080318.json — generation_accuracy; question=Who {past} someone?` |
| 23.8 | Results:227 | six | 6 | VERIFIED | `papers/order-to-role/results/tables/prompt_formats_dev.csv — count(unique format)` |
| 23.9 | Results:227 | .91 | 0.914 | VERIFIED | `papers/order-to-role/results/tables/prompt_formats_dev.csv — min(working); row model=phi-4, ` |
| 23.10 | Results:227 | 30 | 30 | VERIFIED | `papers/order-to-role/results/tables/prompt_formats_dev.csv — row count` |
| 24.1 | Results:229 | one | 1 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 24.2 | Results:229 | three | 3 | DESIGN | `src/relational_lab/experiments/stranded_p_stimuli.py — three participant roles in the ditransitive battery` |
| 24.3 | Results:229 | .93 | 0.9251663 | VERIFIED | `papers/order-to-role/results/tables/sp_battery_predictions.json — min(value); row model=OLMo, P1.values` |
| 24.4 | Results:229 | seven | 7 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(unique table model keys)` |
| 24.5 | Results:229 | .50 | 0.49916851 | VERIFIED | `papers/order-to-role/results/tables/sp_battery_predictions.json — min(value); row model=OLMo, P2.values[model][0]` |
| 24.6 | Results:229 | .97 | 0.96812639 | VERIFIED | `papers/order-to-role/results/tables/sp_battery_predictions.json — max(value); row model=Llama 70B, P2.values[model][0]` |
| 24.7 | Results:229 | five | 5 | VERIFIED | `papers/order-to-role/results/tables/sp_battery_predictions.json — count(P1..P5)` |
| 24.8 | Results:229 | four | 4 | VERIFIED | `papers/order-to-role/results/tables/sp_battery_predictions.json — count(held=true)` |
| 24.9 | Results:229 | fifth | 3 | MISMATCH | `papers/order-to-role/results/tables/sp_battery_predictions.json — failed prediction ID` |
| 25.1 | Results:231 | .13 | 0.13476562 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — model=microsoft/phi-4, fs1_one` |
| 25.2 | Results:231 | .91 | 0.91210938 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — model=microsoft/phi-4, fs1_full` |
| 25.3 | Results:231 | .51 | 0.51171875 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — model=Qwen/Qwen3.8-27B, fs1_one` |
| 25.4 | Results:231 | .87 | 0.8671875 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — model=Qwen/Qwen3.8-27B, fs1_full` |
| 25.5 | Results:231 | .72 | 0.72070312 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — model=google/gemma-4-31B-it, fs1_one` |
| 25.6 | Results:231 | 1.00 | 1 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — model=google/gemma-4-31B-it, fs1_full` |
| 25.7 | Results:231 | .64 | 0.640625 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — model=allenai/Olmo-3.1-32B-Instruct, fs1_one` |
| 25.8 | Results:231 | .59 | 0.58984375 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — model=allenai/Olmo-3.1-32B-Instruct, fs1_full` |
| 25.9 | Results:231 | .83 | 0.828125 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — model=ibm-granite/granite-4.2-30b, fs1_one` |
| 25.10 | Results:231 | .76 | 0.76367188 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — model=ibm-granite/granite-4.2-30b, fs1_full` |
| 25.11 | Results:231 | five | 5 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — count(prediction not none); each fs1_matches_prediction=True` |
| 25.12 | Results:231 | .75 | 0.75195312 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — model=allenai/Olmo-3.1-32B-Instruct, sens_full` |
| 25.13 | Results:231 | .72 | 0.72460938 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — model=Qwen/Qwen2.5-72B-Instruct, fs1_one` |
| 25.14 | Results:231 | .96 | 0.95703125 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — model=Qwen/Qwen2.5-72B-Instruct, fs1_full` |
| 26.1 | Results:233 | one | 1 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 27.1 | Results:238 | seven | 7 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(unique table model keys)` |
| 27.2 | Results:238 | five | 6 | NEEDS_QUALIFIER | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(C3.role_failing_wrong < 0)` |
| 27.3 | Results:238 | -0.20 | -0.19634375 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[Qwen/Qwen3.8-27B].C3.role_failing_wrong` |
| 27.4 | Results:238 | -0.70 | -0.69803077 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[microsoft/phi-4].C3.role_failing_wrong` |
| 27.5 | Results:238 | -0.19 | -0.19204359 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[allenai/Olmo-3.1-32B-Instruct].C3.role_failing_wrong` |
| 27.6 | Results:238 | -0.90 | -0.89705882 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — table[meta-llama/Llama-3.3-70B-Instruct].C3.role_failing_wrong` |
| 27.7 | Results:238 | -0.43 | -0.43101165 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — table[Qwen/Qwen2.5-72B-Instruct].C3.role_failing_wrong` |
| 27.8 | Results:238 | -0.11 | -0.1094178 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[google/gemma-4-31B-it].C3.role_failing_wrong` |
| 27.9 | Results:238 | +0.15 | 0.15342134 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[ibm-granite/granite-4.2-30b].C3.role_failing_wrong` |
| 28.1 | Results:240 | .82 | 0.82098765 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — min(value); row model=Qwen/Qwen3.8-27B, C7.share_agent_after_prefix` |
| 28.2 | Results:240 | 1.00 | 1 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — max(value); row model=google/gemma-4-31B-it, C7.share_agent_after_prefix` |
| 28.3 | Results:240 | five | 5 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(frozen[*].c7 == true)` |
| 29.1 | Results:245 | two | 2 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 29.2 | Results:245 | .5 | 0.5 | DESIGN | `docs/order_to_role/FREEZE.md — C4 handover: residual repair >= .5` |
| 29.3 | Results:245 | 41 | 40.625 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — 100 * frozen[allenai/Olmo-3.1-32B-Instruct].handover / n_layers` |
| 29.4 | Results:245 | 84 | 84.375 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — 100 * frozen[Qwen/Qwen3.8-27B].handover / n_layers` |
| 29.5 | Results:245 | seven | 7 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(unique table model keys)` |
| 30.1 | Results:247 | .41 | 0.4088022 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[microsoft/phi-4].C6.damage` |
| 30.2 | Results:247 | 1.33 | 1.3266221 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[ibm-granite/granite-4.2-30b].C6.damage` |
| 30.3 | Results:247 | seven | 7 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(unique table model keys)` |
| 30.4 | Results:247 | one | 1 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 31.1 | Results:252 | 20 | 20 | VERIFIED | `results/otr09_google__gemma-4-31B-it_dev_20261118T164326.json — len(head_scan.top20); lists frozen separately by model` |
| 31.2 | Results:252 | .39 | 0.3882 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — min(value); row model=Qwen/Qwen3.8-27B, C5.top` |
| 31.3 | Results:252 | .80 | 0.803 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — max(value); row model=google/gemma-4-31B-it, C5.top` |
| 31.4 | Results:252 | two | 2 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 31.5 | Results:252 | 20 | 20 | VERIFIED | `results/otr09_google__gemma-4-31B-it_dev_20261118T164326.json — len(head_scan.top20); lists frozen separately by model` |
| 31.6 | Results:252 | .05 | 0.048 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — max(value); row model=google/gemma-4-31B-it, C5.random` |
| 31.7 | Results:252 | 82 | 82.22 | VERIFIED | `papers/order-to-role/results/tables/test0_head_flips.csv — min(100*top20_flip_to_correct), set=core; model=OLMo` |
| 31.8 | Results:252 | 100 | 100 | VERIFIED | `papers/order-to-role/results/tables/test0_head_flips.csv — max(100*top20_flip_to_correct), set=core; model=Gemma` |
| 31.9 | Results:252 | 1 | 1.33 | VERIFIED | `papers/order-to-role/results/tables/test0_head_flips.csv — min(100*random20_flip_to_correct), set=core; model=OLMo` |
| 31.10 | Results:252 | 10 | 10 | VERIFIED | `papers/order-to-role/results/tables/test0_head_flips.csv — max(100*random20_flip_to_correct), set=core; model=Gemma` |
| 31.11 | Results:252 | five | 5 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — count(table model keys)` |
| 32.1 | Results:254 | Two | 2 | DESIGN | `manuscript snapshot — Results/heads: OTR-12 knockout and OTR-16 mediation` |
| 32.2 | Results:254 | 51 | 50.68 | VERIFIED | `papers/order-to-role/results/tables/otr12_knockout_dev.csv — min(100*top_removed), question=working; model=Granite` |
| 32.3 | Results:254 | 82 | 82.05 | VERIFIED | `papers/order-to-role/results/tables/otr12_knockout_dev.csv — max(100*top_removed), question=working; model=phi-4` |
| 32.4 | Results:254 | four | 4 | VERIFIED | `papers/order-to-role/results/tables/otr12_knockout_dev.csv — count(question=working,model!=OLMo)` |
| 32.5 | Results:254 | 16 | 16.3 | VERIFIED | `papers/order-to-role/results/tables/otr12_knockout_dev.csv — 100*top_removed, question=working,model=OLMo` |
| 32.6 | Results:254 | 20 | 20 | VERIFIED | `results/otr09_google__gemma-4-31B-it_dev_20261118T164326.json — len(head_scan.top20); lists frozen separately by model` |
| 32.7 | Results:254 | .45 | 0.4499 | VERIFIED | `papers/order-to-role/results/tables/otr16_mediation_dev.csv — min(through_heads); row model=OLMo, excluding Qwen3.8` |
| 32.8 | Results:254 | .82 | 0.8169 | VERIFIED | `papers/order-to-role/results/tables/otr16_mediation_dev.csv — max(through_heads); row model=phi-4, excluding Qwen3.8` |
| 32.9 | Results:254 | six | 6 | VERIFIED | `papers/order-to-role/results/tables/otr16_mediation_dev.csv — count(rows excluding Qwen3.8 low-coverage shares)` |
| 33.1 | Results:259 | 0 | 0 | IDENTIFIER | `papers/order-to-role/results/confirmatory/test0_core.json — split=test0 identifier` |
| 33.2 | Results:259 | five | 5 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — count(table model keys)` |
| 33.3 | Results:259 | 37 | 37 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — count(table[*].*.verdict=PASS)` |
| 33.4 | Results:259 | 38 | 38 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — count(verdict in {PASS,FAIL})` |
| 33.5 | Results:259 | 15 | 15 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_bx-transitive.json — count(table[*].*.verdict=PASS)` |
| 33.6 | Results:259 | 15 | 15 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_bx-transitive.json — count(verdict in {PASS,FAIL})` |
| 33.7 | Results:259 | 29 | 29 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_es.json — count(table[*].*.verdict=PASS)` |
| 33.8 | Results:259 | 30 | 30 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_es.json — count(verdict in {PASS,FAIL})` |
| 33.9 | Results:259 | 30 | 30 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_gl.json — count(table[*].*.verdict=PASS)` |
| 33.10 | Results:259 | 30 | 30 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_gl.json — count(verdict in {PASS,FAIL})` |
| 33.11 | Results:259 | 70B | 70 | IDENTIFIER | `docs/order_to_role/FREEZE_70B.md — 70B-class addendum label` |
| 33.12 | Results:259 | 16 | 16 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — count(table[*].*.verdict=PASS)` |
| 33.13 | Results:259 | 16 | 16 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — count(verdict in {PASS,FAIL})` |
| 33.14 | Results:259 | 6 | 6 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_bx-transitive.json — count(table[*].*.verdict=PASS)` |
| 33.15 | Results:259 | 6 | 6 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_bx-transitive.json — count(verdict in {PASS,FAIL})` |
| 33.16 | Results:259 | 133 | 133 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_*.json — sum(PASS counts over six named frozen blocks)` |
| 33.17 | Results:259 | 135 | 135 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_*.json — sum(claim counts over six named frozen blocks)` |
| 33.18 | Results:259 | five | 5 | VERIFIED | `papers/order-to-role/results/tables/fullsentence_test0.csv — count(prediction not none); each fs1_matches_prediction=True` |
| 34.1 | Results:261 | .72 | 0.7224 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[microsoft/phi-4].C5.top` |
| 34.2 | Results:261 | one | 1 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 34.3 | Results:261 | two | 2 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 34.4 | Results:261 | .26 | 0.2596 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[microsoft/phi-4].C5.other_failing` |
| 34.5 | Results:261 | .10 | 0.1 | DESIGN | `docs/order_to_role/FREEZE.md — C5 other-failing/random-nudge control limit` |
| 34.6 | Results:261 | one | 1 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 34.7 | Results:261 | 0.11 | 0.10952306 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_es.json — table[google/gemma-4-31B-it].C3.c2_minus_c3` |
| 34.8 | Results:261 | -0.01 | -0.010113224 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_es.json — table[google/gemma-4-31B-it].C3.c2_minus_c3_ci[0]` |
| 34.9 | Results:261 | 0.23 | 0.2267386 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_es.json — table[google/gemma-4-31B-it].C3.c2_minus_c3_ci[1]` |
| 35.1 | Discussion:266 | two | 2 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 35.2 | Discussion:266 | Three | 3 | DESIGN | `manuscript snapshot — Discussion/Storage and retrieval: C8, fronting, question-family battery` |
| 35.3 | Discussion:266 | three | 3 | DESIGN | `src/relational_lab/experiments/stranded_p_stimuli.py — three participant roles in the ditransitive battery` |
| 36.1 | Discussion:269 | one | 1 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 36.2 | Discussion:269 | single | 1 | DESIGN | `results/otr17_google__gemma-4-31B-it_dev_20261204T142544.json — results[role_layer].summary.swap_role_k1: rank-one edit` |
| 36.3 | Discussion:269 | six | 6 | VERIFIED | `papers/order-to-role/results/tables/otr17_by_construction_dev.csv — count(group=Plain actives, edit=swap_order, movement>0)` |
| 36.4 | Discussion:269 | seven | 7 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json + test0_70b_core.json — count(unique table model keys)` |
| 37.1 | Discussion:272 | two | 2 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 37.2 | Discussion:272 | single | 1 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 38.1 | Discussion:275 | Two | 2 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| 38.2 | Discussion:275 | .77 | 0.76757812 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[microsoft/phi-4].C1.estimate` |
| 38.3 | Discussion:275 | two | 2 | DESIGN | `src/relational_lab/experiments/order_role_stimuli.py + scripts/otr03_code_transplant.py — design: one name state / two participants / three contrasts / four constructions` |
| T-summary-Gemma-1 | Results table: summary:183 | 28 | 28 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=google/gemma-4-31B-it; frozen.role` |
| T-summary-Gemma-2 | Results table: summary:183 | .47 | 0.46666667 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=google/gemma-4-31B-it; frozen.role / n_layers` |
| T-summary-Gemma-3 | Results table: summary:183 | 1.08 | 1.0832637 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=google/gemma-4-31B-it; role` |
| T-summary-Gemma-4 | Results table: summary:183 | 0.92 | 0.92488359 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=google/gemma-4-31B-it; role_lo` |
| T-summary-Gemma-5 | Results table: summary:183 | 1.21 | 1.2133035 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=google/gemma-4-31B-it; role_hi` |
| T-summary-Gemma-6 | Results table: summary:183 | 1.42 | 1.4216505 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=google/gemma-4-31B-it; C2.role` |
| T-summary-Gemma-7 | Results table: summary:183 | 0.17 | 0.16888106 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=google/gemma-4-31B-it; C2.function` |
| T-summary-Gemma-8 | Results table: summary:183 | 40 | 40 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=google/gemma-4-31B-it; C4.frozen` |
| T-summary-Gemma-9 | Results table: summary:183 | 60 | 60 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=google/gemma-4-31B-it; frozen.n_layers` |
| T-summary-Gemma-10 | Results table: summary:183 | .80 | 0.803 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=google/gemma-4-31B-it; C5.top` |
| T-summary-Gemma-11 | Results table: summary:183 | .05 | 0.048 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=google/gemma-4-31B-it; C5.random` |
| T-summary-Qwen3.8-1 | Results table: summary:184 | 29 | 29 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=Qwen/Qwen3.8-27B; frozen.role` |
| T-summary-Qwen3.8-2 | Results table: summary:184 | .45 | 0.453125 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=Qwen/Qwen3.8-27B; frozen.role / n_layers` |
| T-summary-Qwen3.8-3 | Results table: summary:184 | 0.58 | 0.57799479 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=Qwen/Qwen3.8-27B; role` |
| T-summary-Qwen3.8-4 | Results table: summary:184 | 0.54 | 0.53745283 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=Qwen/Qwen3.8-27B; role_lo` |
| T-summary-Qwen3.8-5 | Results table: summary:184 | 0.62 | 0.61664436 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=Qwen/Qwen3.8-27B; role_hi` |
| T-summary-Qwen3.8-6 | Results table: summary:184 | 0.62 | 0.6204723 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=Qwen/Qwen3.8-27B; C2.role` |
| T-summary-Qwen3.8-7 | Results table: summary:184 | 0.16 | 0.15589066 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=Qwen/Qwen3.8-27B; C2.function` |
| T-summary-Qwen3.8-8 | Results table: summary:184 | 54 | 54 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=Qwen/Qwen3.8-27B; C4.frozen` |
| T-summary-Qwen3.8-9 | Results table: summary:184 | 64 | 64 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=Qwen/Qwen3.8-27B; frozen.n_layers` |
| T-summary-Qwen3.8-10 | Results table: summary:184 | .39 | 0.3882 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=Qwen/Qwen3.8-27B; C5.top` |
| T-summary-Qwen3.8-11 | Results table: summary:184 | .02 | 0.0232 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=Qwen/Qwen3.8-27B; C5.random` |
| T-summary-phi-4-1 | Results table: summary:185 | 15 | 15 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=microsoft/phi-4; frozen.role` |
| T-summary-phi-4-2 | Results table: summary:185 | .38 | 0.375 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=microsoft/phi-4; frozen.role / n_layers` |
| T-summary-phi-4-3 | Results table: summary:185 | 0.59 | 0.59301904 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=microsoft/phi-4; role` |
| T-summary-phi-4-4 | Results table: summary:185 | 0.53 | 0.52799862 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=microsoft/phi-4; role_lo` |
| T-summary-phi-4-5 | Results table: summary:185 | 0.65 | 0.65179541 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=microsoft/phi-4; role_hi` |
| T-summary-phi-4-6 | Results table: summary:185 | 0.45 | 0.4487219 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=microsoft/phi-4; C2.role` |
| T-summary-phi-4-7 | Results table: summary:185 | -0.01 | -0.012375503 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=microsoft/phi-4; C2.function` |
| T-summary-phi-4-8 | Results table: summary:185 | 22 | 22 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=microsoft/phi-4; C4.frozen` |
| T-summary-phi-4-9 | Results table: summary:185 | 40 | 40 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=microsoft/phi-4; frozen.n_layers` |
| T-summary-phi-4-10 | Results table: summary:185 | .72 | 0.7224 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=microsoft/phi-4; C5.top` |
| T-summary-phi-4-11 | Results table: summary:185 | .01 | 0.0051 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=microsoft/phi-4; C5.random` |
| T-summary-OLMo-1 | Results table: summary:186 | 18 | 18 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=allenai/Olmo-3.1-32B-Instruct; frozen.role` |
| T-summary-OLMo-2 | Results table: summary:186 | .28 | 0.28125 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=allenai/Olmo-3.1-32B-Instruct; frozen.role / n_layers` |
| T-summary-OLMo-3 | Results table: summary:186 | 0.53 | 0.5263861 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=allenai/Olmo-3.1-32B-Instruct; role` |
| T-summary-OLMo-4 | Results table: summary:186 | 0.46 | 0.46346718 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=allenai/Olmo-3.1-32B-Instruct; role_lo` |
| T-summary-OLMo-5 | Results table: summary:186 | 0.58 | 0.57804841 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=allenai/Olmo-3.1-32B-Instruct; role_hi` |
| T-summary-OLMo-6 | Results table: summary:186 | 0.49 | 0.49076746 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=allenai/Olmo-3.1-32B-Instruct; C2.role` |
| T-summary-OLMo-7 | Results table: summary:186 | -0.02 | -0.020289522 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=allenai/Olmo-3.1-32B-Instruct; C2.function` |
| T-summary-OLMo-8 | Results table: summary:186 | 26 | 26 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=allenai/Olmo-3.1-32B-Instruct; C4.frozen` |
| T-summary-OLMo-9 | Results table: summary:186 | 64 | 64 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=allenai/Olmo-3.1-32B-Instruct; frozen.n_layers` |
| T-summary-OLMo-10 | Results table: summary:186 | .39 | 0.3906 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=allenai/Olmo-3.1-32B-Instruct; C5.top` |
| T-summary-OLMo-11 | Results table: summary:186 | .00 | 0.0037 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=allenai/Olmo-3.1-32B-Instruct; C5.random` |
| T-summary-Granite-1 | Results table: summary:187 | 37 | 37 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=ibm-granite/granite-4.2-30b; frozen.role` |
| T-summary-Granite-2 | Results table: summary:187 | .58 | 0.578125 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=ibm-granite/granite-4.2-30b; frozen.role / n_layers` |
| T-summary-Granite-3 | Results table: summary:187 | 0.75 | 0.74940514 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=ibm-granite/granite-4.2-30b; role` |
| T-summary-Granite-4 | Results table: summary:187 | 0.64 | 0.64370947 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=ibm-granite/granite-4.2-30b; role_lo` |
| T-summary-Granite-5 | Results table: summary:187 | 0.84 | 0.84460505 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=ibm-granite/granite-4.2-30b; role_hi` |
| T-summary-Granite-6 | Results table: summary:187 | 0.60 | 0.59990398 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=ibm-granite/granite-4.2-30b; C2.role` |
| T-summary-Granite-7 | Results table: summary:187 | 0.36 | 0.36114263 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=ibm-granite/granite-4.2-30b; C2.function` |
| T-summary-Granite-8 | Results table: summary:187 | 52 | 52 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=ibm-granite/granite-4.2-30b; C4.frozen` |
| T-summary-Granite-9 | Results table: summary:187 | 64 | 64 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=ibm-granite/granite-4.2-30b; frozen.n_layers` |
| T-summary-Granite-10 | Results table: summary:187 | .55 | 0.5523 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=ibm-granite/granite-4.2-30b; C5.top` |
| T-summary-Granite-11 | Results table: summary:187 | .01 | 0.0101 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — model=ibm-granite/granite-4.2-30b; C5.random` |
| T-summary-Llama 70B-1 | Results table: summary:188 | 34 | 34 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — model=meta-llama/Llama-3.3-70B-Instruct; frozen.role` |
| T-summary-Llama 70B-2 | Results table: summary:188 | .42 | 0.425 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — model=meta-llama/Llama-3.3-70B-Instruct; frozen.role / n_layers` |
| T-summary-Llama 70B-3 | Results table: summary:188 | 1.61 | 1.6097211 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=meta-llama/Llama-3.3-70B-Instruct; role` |
| T-summary-Llama 70B-4 | Results table: summary:188 | 1.44 | 1.4446187 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=meta-llama/Llama-3.3-70B-Instruct; role_lo` |
| T-summary-Llama 70B-5 | Results table: summary:188 | 1.78 | 1.7819538 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=meta-llama/Llama-3.3-70B-Instruct; role_hi` |
| T-summary-Llama 70B-6 | Results table: summary:188 | 1.56 | 1.5594538 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — model=meta-llama/Llama-3.3-70B-Instruct; C2.role` |
| T-summary-Llama 70B-7 | Results table: summary:188 | 0.08 | 0.083952225 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — model=meta-llama/Llama-3.3-70B-Instruct; C2.function` |
| T-summary-Llama 70B-8 | Results table: summary:188 | 38 | 38 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — model=meta-llama/Llama-3.3-70B-Instruct; C4.frozen` |
| T-summary-Llama 70B-9 | Results table: summary:188 | 80 | 80 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — model=meta-llama/Llama-3.3-70B-Instruct; frozen.n_layers` |
| T-summary-Llama 70B-10 | Results table: summary:188 | .49 | 0.4898 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — model=meta-llama/Llama-3.3-70B-Instruct; C5.top` |
| T-summary-Llama 70B-11 | Results table: summary:188 | .02 | 0.0167 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — model=meta-llama/Llama-3.3-70B-Instruct; C5.random` |
| T-summary-Qwen2.5 72B-1 | Results table: summary:189 | 48 | 48 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — model=Qwen/Qwen2.5-72B-Instruct; frozen.role` |
| T-summary-Qwen2.5 72B-2 | Results table: summary:189 | .60 | 0.6 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — model=Qwen/Qwen2.5-72B-Instruct; frozen.role / n_layers` |
| T-summary-Qwen2.5 72B-3 | Results table: summary:189 | 1.88 | 1.8783777 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=Qwen/Qwen2.5-72B-Instruct; role` |
| T-summary-Qwen2.5 72B-4 | Results table: summary:189 | 1.70 | 1.6983817 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=Qwen/Qwen2.5-72B-Instruct; role_lo` |
| T-summary-Qwen2.5 72B-5 | Results table: summary:189 | 2.03 | 2.0320988 | VERIFIED | `papers/order-to-role/results/tables/paper_dev_coefficients.csv — model=Qwen/Qwen2.5-72B-Instruct; role_hi` |
| T-summary-Qwen2.5 72B-6 | Results table: summary:189 | 1.93 | 1.9258218 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — model=Qwen/Qwen2.5-72B-Instruct; C2.role` |
| T-summary-Qwen2.5 72B-7 | Results table: summary:189 | -0.37 | -0.37113425 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — model=Qwen/Qwen2.5-72B-Instruct; C2.function` |
| T-summary-Qwen2.5 72B-8 | Results table: summary:189 | 58 | 58 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — model=Qwen/Qwen2.5-72B-Instruct; C4.frozen` |
| T-summary-Qwen2.5 72B-9 | Results table: summary:189 | 80 | 80 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — model=Qwen/Qwen2.5-72B-Instruct; frozen.n_layers` |
| T-summary-Qwen2.5 72B-10 | Results table: summary:189 | .42 | 0.4161 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — model=Qwen/Qwen2.5-72B-Instruct; C5.top` |
| T-summary-Qwen2.5 72B-11 | Results table: summary:189 | .04 | 0.0383 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — model=Qwen/Qwen2.5-72B-Instruct; C5.random` |
| T-behaviour-Gemma-core-failing | Results table: behaviour:212 | .72 | 0.72070312 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[google/gemma-4-31B-it].C1.failing` |
| T-behaviour-Gemma-core-working | Results table: behaviour:212 | 1.00 | 1 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[google/gemma-4-31B-it].C1.working` |
| T-behaviour-Gemma-es-failing | Results table: behaviour:212 | .70 | 0.69918699 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_es.json — table[google/gemma-4-31B-it].C1.failing` |
| T-behaviour-Gemma-es-working | Results table: behaviour:212 | 1.00 | 1 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_es.json — table[google/gemma-4-31B-it].C1.working` |
| T-behaviour-Gemma-gl-failing | Results table: behaviour:212 | .50 | 0.5 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_gl.json — table[google/gemma-4-31B-it].C1.failing` |
| T-behaviour-Gemma-gl-working | Results table: behaviour:212 | 1.00 | 1 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_gl.json — table[google/gemma-4-31B-it].C1.working` |
| T-behaviour-Qwen3.8-core-failing | Results table: behaviour:213 | .51 | 0.51171875 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[Qwen/Qwen3.8-27B].C1.failing` |
| T-behaviour-Qwen3.8-core-working | Results table: behaviour:213 | .98 | 0.98046875 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[Qwen/Qwen3.8-27B].C1.working` |
| T-behaviour-Qwen3.8-es-failing | Results table: behaviour:213 | .68 | 0.67886179 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_es.json — table[Qwen/Qwen3.8-27B].C1.failing` |
| T-behaviour-Qwen3.8-es-working | Results table: behaviour:213 | 1.00 | 1 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_es.json — table[Qwen/Qwen3.8-27B].C1.working` |
| T-behaviour-Qwen3.8-gl-failing | Results table: behaviour:213 | .55 | 0.55487805 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_gl.json — table[Qwen/Qwen3.8-27B].C1.failing` |
| T-behaviour-Qwen3.8-gl-working | Results table: behaviour:213 | .95 | 0.94512195 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_gl.json — table[Qwen/Qwen3.8-27B].C1.working` |
| T-behaviour-phi-4-core-failing | Results table: behaviour:214 | .13 | 0.13476562 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[microsoft/phi-4].C1.failing` |
| T-behaviour-phi-4-core-working | Results table: behaviour:214 | .90 | 0.90234375 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[microsoft/phi-4].C1.working` |
| T-behaviour-phi-4-es-failing | Results table: behaviour:214 | .20 | 0.20325203 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_es.json — table[microsoft/phi-4].C1.failing` |
| T-behaviour-phi-4-es-working | Results table: behaviour:214 | 1.00 | 1 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_es.json — table[microsoft/phi-4].C1.working` |
| T-behaviour-phi-4-gl-failing | Results table: behaviour:214 | .48 | 0.48170732 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_gl.json — table[microsoft/phi-4].C1.failing` |
| T-behaviour-phi-4-gl-working | Results table: behaviour:214 | .98 | 0.97560976 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_gl.json — table[microsoft/phi-4].C1.working` |
| T-behaviour-OLMo-core-failing | Results table: behaviour:215 | .64 | 0.640625 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[allenai/Olmo-3.1-32B-Instruct].C1.failing` |
| T-behaviour-OLMo-core-working | Results table: behaviour:215 | 1.00 | 0.99609375 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[allenai/Olmo-3.1-32B-Instruct].C1.working` |
| T-behaviour-OLMo-es-failing | Results table: behaviour:215 | .28 | 0.27642276 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_es.json — table[allenai/Olmo-3.1-32B-Instruct].C1.failing` |
| T-behaviour-OLMo-es-working | Results table: behaviour:215 | .96 | 0.95934959 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_es.json — table[allenai/Olmo-3.1-32B-Instruct].C1.working` |
| T-behaviour-OLMo-gl-failing | Results table: behaviour:215 | .44 | 0.43902439 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_gl.json — table[allenai/Olmo-3.1-32B-Instruct].C1.failing` |
| T-behaviour-OLMo-gl-working | Results table: behaviour:215 | .97 | 0.9695122 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_gl.json — table[allenai/Olmo-3.1-32B-Instruct].C1.working` |
| T-behaviour-Granite-core-failing | Results table: behaviour:216 | .83 | 0.828125 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[ibm-granite/granite-4.2-30b].C1.failing` |
| T-behaviour-Granite-core-working | Results table: behaviour:216 | .99 | 0.99023438 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_core.json — table[ibm-granite/granite-4.2-30b].C1.working` |
| T-behaviour-Granite-es-failing | Results table: behaviour:216 | .41 | 0.41056911 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_es.json — table[ibm-granite/granite-4.2-30b].C1.failing` |
| T-behaviour-Granite-es-working | Results table: behaviour:216 | .91 | 0.91056911 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_es.json — table[ibm-granite/granite-4.2-30b].C1.working` |
| T-behaviour-Granite-gl-failing | Results table: behaviour:216 | .57 | 0.57317073 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_gl.json — table[ibm-granite/granite-4.2-30b].C1.failing` |
| T-behaviour-Granite-gl-working | Results table: behaviour:216 | .95 | 0.95121951 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_gl.json — table[ibm-granite/granite-4.2-30b].C1.working` |
| T-behaviour-Llama 70B-core-failing | Results table: behaviour:217 | .69 | 0.69335938 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — table[meta-llama/Llama-3.3-70B-Instruct].C1.failing` |
| T-behaviour-Llama 70B-core-working | Results table: behaviour:217 | 1.00 | 1 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — table[meta-llama/Llama-3.3-70B-Instruct].C1.working` |
| T-behaviour-Qwen2.5 72B-core-failing | Results table: behaviour:218 | .72 | 0.72460938 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — table[Qwen/Qwen2.5-72B-Instruct].C1.failing` |
| T-behaviour-Qwen2.5 72B-core-working | Results table: behaviour:218 | 1.00 | 1 | VERIFIED | `papers/order-to-role/results/confirmatory/test0_70b_core.json — table[Qwen/Qwen2.5-72B-Instruct].C1.working` |
