[← Study guide](../GUIDE.md) · [Reproduction commands](../REPRODUCE.md)

# How the analysis files connect

These scripts read measurements already saved by the experiment runners. They do not load a language model. Run them from the repository root with NumPy and matplotlib installed. Use [REPRODUCE.md](../REPRODUCE.md) for a complete sequence that writes into a separate build folder.

## Original evaluation and paper figures

| Script | Reads | Writes |
|:--|:--|:--|
| [`build_results.py`](build_results.py) | Named archived runs and the frozen input checksums | The original development tables, five-model figures, test0 scorer summaries and `MANIFEST.json`. This is the base build, not a builder for every later analysis. |
| [`extra_tables.py`](extra_tables.py) | Question-wording and prompt-format development outputs; optional WIKI-ROLES item file | `battery_dev.csv`, `prompt_formats_dev.csv`, and, with the optional input, `wiki_verb_split_dev.csv`; its own input checksum list. |
| [`dev_intervals.py`](dev_intervals.py) | Archived behaviour, transplant and OTR-16 development runs | `dev_behaviour_ci.csv`, `dev_role_code_ci.csv`, `dev_otr16_ci.csv` and `fig6`. The OTR-16 table uses all seven available models. |
| [`figures_seven.py`](figures_seven.py) | The archived seven-model runs | Seven-model `fig1b`–`fig4b`, per-model figures and large-model summary tables. |
| [`figures_paper.py`](figures_paper.py) | The archived runs and base-build summaries | The schematic, held-out forest and head-repair plots; paper PDFs under `figures/paper/`. |
| [`c2_slot_audit.py`](c2_slot_audit.py) | Stored OTR-03 development transplants | `c2_slot_audit_dev.csv` and `fig9`: role contrasts separated by name slot and available left context. |
| [`c3_selection_control.py`](c3_selection_control.py) | The seven failing-question OTR-03 development runs | `c3_selection_control_dev.csv`: the same role regression on correct and wrong items, using paired name-pair resampling. Correctness is next-token preference, not generated-answer accuracy. |

## Later analyses

| Script | Reads | Writes |
|:--|:--|:--|
| [`paper_numbers.py`](paper_numbers.py) | OTR-09 test0, OTR-16 dev and OTR-17 dev JSON files | `test0_head_flips.csv`, `otr16_mediation_dev.csv`, `otr17_summary_dev.csv`. Each row names its raw source file. |
| [`fig_otr17_role_direction.py`](fig_otr17_role_direction.py) | OTR-17 development outputs | `otr17_by_construction_dev.csv`, `fig10_otr17_role_direction`. |
| [`fig_otr18_geometry.py`](fig_otr18_geometry.py) | OTR-18 development coordinates | `otr18_edit_sizes_dev.csv`, `fig11` geometry and edit-size plots. |
| [`fig_otr18_progression.py`](fig_otr18_progression.py) | Multi-layer OTR-18 development coordinates | `otr18_progression_dev.csv`, `fig12` per-model and summary plots. |
| [`fig_otr18_compass.py`](fig_otr18_compass.py) | The same multi-layer outputs | `otr18_compass_dev.csv`, `fig13` Gemma and seven-model compass plots. |
| [`fullsentence_addendum.py`](fullsentence_addendum.py) | Saved full-sentence answers and matching one-name answers | `fullsentence_test0.csv`, a TeX table and an unmatched-items file. Scoring follows the separate full-sentence freeze; sensitivity values are kept distinct. |
| [`sp_battery.py`](sp_battery.py) | The seven saved question-family battery outputs | `sp_battery_dev.csv`, a TeX table and `sp_battery_predictions.json`, including failed predictions. |
| [`fig_frontpage.py`](fig_frontpage.py) | The full-sentence and question-family summary tables | `fig14_fullsentence` and `fig15_sp_battery`. It changes no Markdown page. |
| [`otr19_score.py`](../../../scripts/otr19_score.py) (in `scripts/`) | Saved OTR-19 runs from one split at a time | `knockout_dev` or `knockout_test1` CSV and verdict JSON. Use the test1 file with the separately frozen K1–K5 rules. |
| [`otr20_summary.py`](otr20_summary.py) | The seven saved runs in `results/attention_dev/` | `otr20_attention_dev.csv` and `fig16_otr20_attention`: mean attention to each name under the working, patient and failing questions. The failing question is split by next-token name preference. Exploratory development evidence. |

## Recovered v0.3 table exporter

[`prepare_paper_data.py`](prepare_paper_data.py) prepares development coefficients, inclusion-gate values and the **older OTR-12** knockout summary. [`paper_tables.py`](paper_tables.py) combines those files, the C3 selection control and the other summary tables into TeX tables under `results/tables/paper/`. Each TeX file names its source tables. If needed, `--ledger` also writes `table_number_ledger.json` to connect individual formatted cells to source fields.

The exporter does not read or edit Overleaf. It preserves the v0.3 table set and labels; it is not a statement that every table is included in the current manuscript. The [reference inputs](reference_tables/README.md) retain two earlier development comparisons and the construction/claim table layouts. OTR-19 and the newest batteries have their own current tables above.

For the TeX exports, load `booktabs` and `graphicx` and define `\newsavebox{\papertablebox}` once. Tables retain their original labels, so include only the selected tables in a manuscript.

## Choosing tables and checking the manuscript

Use [TABLES.md](TABLES.md) before copying a table into Overleaf. The construction export now preserves the manuscript's tick-column layout. The older knockout export is explicitly named `a7_knockout_otr12_dev.tex`; `current_tables.py` exports the separately frozen OTR-19 test1 results, with intervals, fixed font sizes and no resize boxes.

[`number_audit.py`](number_audit.py) produces [NUMBER_AUDIT.md](../NUMBER_AUDIT.md) and a per-occurrence CSV for the exact manuscript hash it was reviewed against. Supply the manuscript file explicitly; changed text requires a fresh source-map review. [`identifying_information.py`](identifying_information.py) inventories identifying strings in tracked text files, without anonymising or modifying them; see [IDENTIFYING_INFORMATION.md](../IDENTIFYING_INFORMATION.md).
