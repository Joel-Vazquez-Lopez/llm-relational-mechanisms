[← Order-to-Role](README.md) · [Study guide](GUIDE.md) · [Analysis files](analysis/README.md)

# Reproducing the saved evidence

You can rebuild the tables and figures without downloading model weights or running inference. The inputs are the model outputs already committed in the repository. The experiment runners in `scripts/` are separate from these analysis commands.

## Set up a clean checkout

From a terminal:

```bash
git clone https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms.git
cd llm-relational-mechanisms
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib
```

The repository root is the folder containing `scripts/`, `src/` and the raw `results/`. All individual commands below assume you are there.

## Rebuild tables and figures

Choose a build directory outside the checkout. This keeps the original outputs, frozen summaries and paper figures intact:

```bash
OTR_BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/order-to-role.XXXXXX")"
python papers/order-to-role/analysis/rebuild_saved.py --out "$OTR_BUILD_DIR"
```

The script prints each command before running it and stops if a step fails. It builds the original C1–C8 evidence, the separately frozen 70B summaries, the later development analyses, full-sentence results, question-family battery, OTR-19 knockout scores, OTR-20 attention summaries and supplementary material. It reads only archived results. It does not launch model jobs, change frozen settings or alter the checked-in outputs.

To inspect the sequence first:

```bash
python papers/order-to-role/analysis/rebuild_saved.py --out "$OTR_BUILD_DIR" --dry-run
```

The main build writes `tables/`, `figures/`, `confirmatory/` and `MANIFEST.json` in that directory. The supplementary build writes into `supplementary/` there. The recovered v0.3 TeX tables are under `tables/paper/`; they are an optional table set, rather than a copy of the current Overleaf manuscript.

The original builder checks all 38 frozen development inputs against `docs/order_to_role/freeze_inputs.sha256` and records the files it reads in the manifest. Its commit arguments preserve the original source labels (`25c6914` for results and `9c43792` for code); they do not select a different checkout. Later scripts use the additional outputs on main. Their inputs and outputs are listed in the [analysis guide](analysis/README.md). The base manifest is not a manifest of every later analysis.

### Run a later analysis on its own

These commands use the same build directory. Run the complete build first if a command needs an earlier summary table.

```bash
python papers/order-to-role/analysis/paper_numbers.py --results results --out "$OTR_BUILD_DIR/tables"
python papers/order-to-role/analysis/fig_otr17_role_direction.py --results results --out "$OTR_BUILD_DIR"
python papers/order-to-role/analysis/fig_otr18_compass.py --results results --out "$OTR_BUILD_DIR"
python papers/order-to-role/analysis/fullsentence_addendum.py --out "$OTR_BUILD_DIR"
python papers/order-to-role/analysis/sp_battery.py --out "$OTR_BUILD_DIR/tables"
python papers/order-to-role/analysis/otr20_summary.py --results results/attention_dev --tables "$OTR_BUILD_DIR/tables" --figures "$OTR_BUILD_DIR/figures"
python papers/order-to-role/analysis/fig_frontpage.py --tables "$OTR_BUILD_DIR/tables" --out "$OTR_BUILD_DIR/figures"
python papers/order-to-role/analysis/c3_selection_control.py --results results --out "$OTR_BUILD_DIR/tables"
python papers/order-to-role/analysis/prepare_paper_data.py --tables "$OTR_BUILD_DIR/tables"
python papers/order-to-role/analysis/paper_tables.py --tables "$OTR_BUILD_DIR/tables" --out "$OTR_BUILD_DIR/tables/paper"
python papers/order-to-role/analysis/current_tables.py --tables "$OTR_BUILD_DIR/tables" --out "$OTR_BUILD_DIR/tables/paper"
```

`prepare_paper_data.py` names the recovered OTR-12 knockout export `otr12_knockout_dev.csv`. The newer `knockout_dev.csv` and `knockout_test1.csv` belong to OTR-19. They must not overwrite one another.

## Re-score a frozen evaluation

These commands apply the released scoring rules to existing files. Without `--out`, the original scorer prints its summary without writing a file:

```bash
python scripts/otr_freeze_score.py --results results --split test0
python scripts/otr_freeze_score.py --results results --split test0 --stimuli bx-transitive
python scripts/otr_freeze_score.py --results results --split test0 --stimuli es
python scripts/otr_freeze_score.py --results results --split test0 --stimuli gl
python scripts/otr_freeze_score.py --results results --split test0 --set 70b
python scripts/otr_freeze_score.py --results results --split test0 --set 70b --stimuli bx-transitive
```

The original English, broader-English, Spanish and Galician summaries were saved with scorer v1.1.0. The current scorer is v1.2.0: the original four blocks retain their scores, while the `scorer_version` field changes on rebuilding. The two 70B blocks have their own freeze. Do not combine their totals with the core five-model total.

OTR-19 has a separate freeze and a separate scorer. Its development and test1 files are already archived:

```bash
python scripts/otr19_score.py --results results/knockout_dev --out "$OTR_BUILD_DIR/tables"
python scripts/otr19_score.py --results results/knockout_test1 --out "$OTR_BUILD_DIR/tables"
```

The test1 command re-scores completed runs against [FREEZE_KNOCKOUT.md](../../docs/order_to_role/FREEZE_KNOCKOUT.md). It does not generate test items or run a model. Keep the K1–K5 verdicts separate from C1–C8, and keep the descriptive K0 check separate from the claim count. Test2 and test3 have their own commands below.

### Test2: directions, retention and name slots

The completed test2 files were added in `0044cda` (OTR-17 directions and OTR-03 slot audit) and `9093212` (OTR-21 retention). Apply the unchanged scorer from `39ff675`:

```bash
python scripts/otr_t2_score.py --results results --out "$OTR_BUILD_DIR/confirmatory/test2_score.json"
```

This command only reads archived measurements. It runs no model and generates no stimuli. It is separate from `rebuild_saved.py` above. The default retention input directory is `results/faithfulness_test2/`; OTR-17 and OTR-03 inputs are in `results/`. Duplicate runs are rejected, and missing or invalid inputs are reported with exit status 2.

The archived [output](results/confirmatory/test2_score.json) has **53 PASS, 0 FAIL, 24 not claimed and no errors**, with input SHA-256 checksums. [`test2_summary.csv`](results/tables/test2_summary.csv) is a direct projection of that JSON: 77 model–claim rows, full-precision primary and secondary estimates and intervals, retention gates, source paths and checksums. Blank interval fields for D4/R4 mean that their frozen rules use point estimates, not that an interval was estimated and omitted. Unclaimed rows have blank measurements.

Rules and the appended scoring tables: [FREEZE_TEST2.md](../../docs/order_to_role/FREEZE_TEST2.md#scoring-12-dec-2026). The freeze at `67115e1` was made after earlier test results were available and before these test2 runs. Keep D/R/S separate from C1–C8, the full-sentence predictions and K1–K5. The record was added on 12 December 2026 without changing any runner, raw result or pass rule.

### Test3 and the later follow-ups

Blocks X and Y of [FREEZE_TEST3.md](../../docs/order_to_role/FREEZE_TEST3.md), and the development follow-ups OTR-23 (control-head scan), OTR-24, OTR-25 and OTR-26, are rebuilt from their archived outputs by one script; the unconditional C3 re-analysis has its own:

```bash
python papers/order-to-role/analysis/followup_tables.py
python papers/order-to-role/analysis/c3_unconditional.py results
```

Both only read archived measurements and write to `papers/order-to-role/results/tables/`. The control heads themselves are re-derived from the development scan with `python scripts/otr23_control_heads.py`. The model runs were submitted with `scripts/slurm/otr22_submit.sh`, `otr23_dev_submit.sh`, `otr23_submit.sh`, `otr24_dev_submit.sh` and `otr25_26_dev_submit.sh`; the test3 submit scripts refuse to run unless the freeze and the control heads are committed.

## Optional WIKI-ROLES item file

<a id="wiki-roles"></a>
The archived model measurements are in Git. The Wikipedia sentences themselves are published separately as [Jovaz/wiki-roles](https://huggingface.co/datasets/Jovaz/wiki-roles), v0.2, CC BY-SA 4.0. Only the verb-split analysis needs the item file during this rebuild:

```bash
python -m pip install huggingface_hub
hf download Jovaz/wiki-roles data/wiki_roles_v0.2.jsonl --repo-type dataset --local-dir data/wiki-roles
python papers/order-to-role/analysis/extra_tables.py --results results --out "$OTR_BUILD_DIR/tables" \
    --wiki-file data/wiki-roles/data/wiki_roles_v0.2.jsonl
```

Alternatively pass that local file with `--wiki-file` to `rebuild_saved.py`. Without it, the rebuild omits `wiki_verb_split_dev.csv`; it does not download the dataset or substitute another version. The item file SHA-256 is `df3540202dc90e62581ef6c586e46052891ac57a6391989df1242f8a618c2f66`. WIKI-ROLES is natural-text validation, with no held-out split.

## Lightweight code checks

```bash
python -m pip install -e '.[dev]' numpy
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=src python -m pytest -q tests
```

Without PyTorch, model-dependent tests are skipped. The small API-runner test uses a local mock HTTP server and needs permission to bind a local socket. The test summary reports what passed and what was skipped in your environment; historical counts are not requirements for a newer checkout.

## Running new model experiments

The commands above are sufficient to inspect and reproduce the saved evidence. Running a model is a separate task: use the runners in `scripts/`, their Slurm files in `scripts/slurm/`, and the [stimulus and experiment descriptions](EXPERIMENTS.md). The [study guide](GUIDE.md) also connects the later OTR-17–20 scripts to their evidence.

Do not rerun frozen evaluations or select new layers, heads or thresholds after seeing their results. Any future evaluation needs its own protocol and evidence status. For interpretation, keep generated-answer accuracy, next-token preference and normalized logit-margin repair distinct.

## Audit the manuscript and identifying strings

The manuscript remains in Overleaf. Export its source and pass the local file explicitly:

```bash
python papers/order-to-role/analysis/number_audit.py --manuscript /path/to/acl_latex.tex
python papers/order-to-role/analysis/identifying_information.py
```

The number audit is reviewed against one exact source hash and refuses a different manuscript version. The identifying-information scan uses `git ls-files`, so stage intended additions first. Neither command changes the manuscript or removes identifying text. Audit reports are repository documentation; they are not added to the paper or to its frozen score totals.
