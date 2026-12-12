[← Order-to-Role](README.md) · [Reproduce the analyses](REPRODUCE.md)

# Following the study

Start with [the findings](RESULTS.md) to understand the argument. Use this page when you want to follow a finding back to the experiment and the saved evidence behind it. The experiment numbers describe the order in which the work developed; they are not the order in which the paper needs to be read.

## Where each part lives

The files follow one path:

**Experiment script → saved model output → analysis script → table or figure.**

| Part | Location | What to look for |
|:--|:--|:--|
| Sentences and questions | [`src/relational_lab/experiments/`](../../src/relational_lab/experiments/) | The stimulus generators define the constructions, questions and name-pair splits. |
| Experiments | [`scripts/`](../../scripts/) | Each `otrXX_*.py` runs an experiment. These scripts need models; the analysis scripts below do not. |
| Saved model outputs | [`results/`](../../results/) at the repository root | JSON files contain the recorded measurements and run settings. Slurm logs explain how jobs ran. |
| Claims fixed before testing | [`docs/order_to_role/`](../../docs/order_to_role/) | The `FREEZE*.md` documents specify the claims, settings and pass rules. Keep each frozen evaluation separate. |
| Analyses of saved outputs | [`analysis/`](analysis/README.md) | These scripts turn archived measurements into tables and figures without loading models. |
| Paper tables and figures | [`results/tables/`](results/tables/) and [`results/figures/`](results/figures/) under this folder | These are derived files. Use the analysis scripts to rebuild them. |
| Frozen decisions | [`results/confirmatory/`](results/confirmatory/) | The archived scorer summaries for C1–C8 and the separate `test2_score.json` for D/R/S. Later blocks do not replace the original decisions. |
| Additional evidence | [`supplementary/`](supplementary/README.md) | Longer controls, per-model results and methodological details. |
| Earlier stages | [`DEVELOPMENT.md`](DEVELOPMENT.md), [`archive/`](archive/README.md) and [`INTEGRATION.md`](INTEGRATION.md) | Historical decisions and provenance. Start with the current evidence above. |

There are two folders called `results`. The one at the repository root holds the model outputs. The one here holds the tables and figures made from those outputs. Files ending in `_dev` use development data. `test0` is the original held-out evaluation; `knockout_test1` is the later, separately frozen knockout evaluation. Test2 separately confirms role-direction, head-retention and slot-coefficient predictions; its OTR-17/03 raw files are at the root and OTR-21 files are in [`results/faithfulness_test2/`](../../results/faithfulness_test2/). Test3 remains sealed. WIKI-ROLES is natural-text validation without a held-out split.

Accuracy counts correct answers. Next-token preference compares the scores of the two names at the answer position. Repair measures how far an intervention moves that score difference toward the working question; a repair of .80 does not mean 80% accuracy. The tables keep these measures separate.

## From a paper question to its evidence

All paths in this table are relative to the repository root. The [analysis guide](analysis/README.md) gives the commands and output names.

| Question | Experiment and saved output | Analysis and paper evidence |
|:--|:--|:--|
| Which question makes the model name the wrong participant? | [`otr_generate_check.py`](../../scripts/otr_generate_check.py), `results/otrgen_*.json` | [`build_results.py`](analysis/build_results.py); C1 in the [test0 summaries](results/confirmatory/); `fig1b_failing_question_test0`. |
| Do names carry role rather than just order or subjecthood? | [`otr03_code_transplant.py`](../../scripts/otr03_code_transplant.py), `results/otr03_*.json` | [`build_results.py`](analysis/build_results.py), [`c2_slot_audit.py`](analysis/c2_slot_audit.py); C2/C3 and `c2_slot_audit_dev.csv`. The later [`c3_selection_control.py`](analysis/c3_selection_control.py) compares correct and wrong development items under the same question. |
| When does the question affect the answer? | [`otr09_answer_patching.py`](../../scripts/otr09_answer_patching.py), [`otr13_question_words.py`](../../scripts/otr13_question_words.py), [`otr14_layer_pipeline.py`](../../scripts/otr14_layer_pipeline.py) | C4/C6/C8 in the [test0 summaries](results/confirmatory/); `layer_curves_dev.json` and the question-to-answer and layer-order figures. |
| Can selected heads repair the answer? | [`otr09_answer_patching.py`](../../scripts/otr09_answer_patching.py), `results/otr09_*.json` | C5; [`paper_numbers.py`](analysis/paper_numbers.py) makes `test0_head_flips.csv`. The frozen comparison uses transfer at k=20, `all_items` against `random_same_layers`. Repair is a margin measure; switching is a next-token preference measure. |
| Does the effect of *by* pass through those heads? | [`otr16_by_to_heads.py`](../../scripts/otr16_by_to_heads.py), `results/otr16_*_dev_*.json` | [`paper_numbers.py`](analysis/paper_numbers.py) makes the seven-model `otr16_mediation_dev.csv`; [`dev_intervals.py`](analysis/dev_intervals.py) adds intervals. Exploratory, development data. |
| How much of the transplant effect follows a role direction? | [`otr17_role_direction.py`](../../scripts/otr17_role_direction.py), `results/otr17_*_dev_*.json` and `results/otr17_*_test2_*.json` | Development: [`paper_numbers.py`](analysis/paper_numbers.py), [`fig_otr17_role_direction.py`](analysis/fig_otr17_role_direction.py), `otr17_summary_dev.csv`, `otr17_by_construction_dev.csv` and `fig10`. Frozen follow-up: D1–D4 in [`test2_score.json`](results/confirmatory/test2_score.json). |
| Where do role and order lie in the state space? | [`otr18_role_geometry.py`](../../scripts/otr18_role_geometry.py), `results/otr18_*` and `results/otr18ml_*` | The [geometry, progression and compass scripts](analysis/README.md#later-analyses) make `fig11`–`fig13` and their tables. These illustrate saved states; they are not additional causal tests. |
| Does a full-sentence answer change performance? | `results/fullsentence_test0/` and the original one-name outputs | [`fullsentence_addendum.py`](analysis/fullsentence_addendum.py), `fullsentence_test0.csv`, [`FREEZE_FULLSENTENCE.md`](../../docs/order_to_role/FREEZE_FULLSENTENCE.md). Five predictions were frozen separately. |
| Does the failure extend beyond the original wording? | `results/sp_battery_dev/` | [`sp_battery.py`](analysis/sp_battery.py), `sp_battery_dev.csv` and `sp_battery_predictions.json`. Exploratory development battery; its prediction file records both passes and failures. |
| What happens when the heads are removed? | [`otr19_head_knockout.py`](../../scripts/otr19_head_knockout.py), [`results/knockout_dev/`](../../results/knockout_dev/) and [`results/knockout_test1/`](../../results/knockout_test1/) | [`otr19_score.py`](../../scripts/otr19_score.py), [`FREEZE_KNOCKOUT.md`](../../docs/order_to_role/FREEZE_KNOCKOUT.md), `knockout_test1.csv` and `knockout_test1_verdicts.json`. This is a separate confirmation, not part of C1–C8. |
| What survives when only the frozen heads are kept? | [`otr21_faithfulness.py`](../../scripts/otr21_faithfulness.py), [`results/faithfulness_test2/`](../../results/faithfulness_test2/) | [`otr_t2_score.py`](../../scripts/otr_t2_score.py), R1–R4 under [`FREEZE_TEST2.md`](../../docs/order_to_role/FREEZE_TEST2.md). Evaluation is test2; ablation means remain development folds 0–2. Interpret retention only when the frozen gate passes. |
| Does role information differ between the first and second names? | [`otr03_code_transplant.py`](../../scripts/otr03_code_transplant.py), `results/otr03_*_test2_*.json` | [`c2_slot_audit.py`](analysis/c2_slot_audit.py) reused by [`otr_t2_score.py`](../../scripts/otr_t2_score.py); S1–S3 in [`test2_summary.csv`](results/tables/test2_summary.csv). Five core models, core stimuli, exact frozen role layers. |
| Where do the selected heads attend? | [`otr20_head_attention.py`](../../scripts/otr20_head_attention.py), [`results/attention_dev/`](../../results/attention_dev/) | [`otr20_summary.py`](analysis/otr20_summary.py), [`otr20_attention_dev.csv`](results/tables/otr20_attention_dev.csv) and [`fig16`](results/figures/fig16_otr20_attention.svg). Exploratory attention measurements on development data; no states are patched. |

## Latest saved results

**12 December 2026: test2 scored.** All **53 claimed checks pass**, with **0 FAIL, 24 not claimed and no errors**: D has 27 passes, R 11 and S 15. The [freeze](../../docs/order_to_role/FREEZE_TEST2.md) at `67115e1` followed earlier test results but preceded these test2 runs. Raw results are in `0044cda` (D/S) and `9093212` (R); the unchanged scorer is at `39ff675`. The [scoring record](../../docs/order_to_role/FREEZE_TEST2.md#scoring-12-dec-2026), [`test2_score.json`](results/confirmatory/test2_score.json) and [`test2_summary.csv`](results/tables/test2_summary.csv) retain every estimate, interval where used, gate and unclaimed cell. The [job log](../../docs/order_to_role/test2_attempts.md) marks all 19 jobs completed. These follow-up counts stay separate from the earlier blocks; test3 remains sealed. [Re-score the archived files](REPRODUCE.md#test2-directions-retention-and-name-slots).

Checked against main at `69c4ccd` on 7 December 2026: the OTR-19 development and test1 outputs cover all seven models. The saved test1 verdicts contain **30 passes in 30 claimed checks**, and the separate random-ablation check K0 is `ok` for all seven models. K3 was claimed only for Qwen3.8 and phi-4. The table records both the margin reduction and the proportion of correct next-token preferences after ablation: passing these checks does not mean that removing the heads makes every answer wrong.

For exact values, read [`knockout_test1.csv`](results/tables/knockout_test1.csv) alongside [`knockout_test1_verdicts.json`](results/tables/knockout_test1_verdicts.json) and the [frozen rules](../../docs/order_to_role/FREEZE_KNOCKOUT.md). The older OTR-12 knockout is a different development analysis; its recovered export is named `otr12_knockout_dev.csv` to avoid confusing it with OTR-19.

OTR-20 adds 128 development items per model under three questions. Averaged over the frozen heads, attention favours the agent under the working question and the patient under the patient question in all seven models. Under the failing question, the mean favours the agent on items that prefer the agent, and the patient on items that prefer the patient, again in all seven models. The [table](results/tables/otr20_attention_dev.csv) also gives the fraction of individual items where attention favours the preferred name, together with the random-head averages.

This connects the attention pattern to the earlier repair and knockout studies, while answering a different question. OTR-20 records where the heads look; it does not intervene on their attention or show that attention causes the wrong answer. Its failing-question groups are defined by the same run's next-token preference, rather than generated-answer correctness. The [figure](results/figures/fig16_otr20_attention.svg) shows the group averages, not an item-by-item separation.
