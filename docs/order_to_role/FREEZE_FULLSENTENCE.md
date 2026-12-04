# Full-sentence addendum: frozen before running (test set 0)

**Status:** frozen. Commit this file alone, push it, and only then submit `scripts/slurm/otr_fullsentence_test0_submit.sh`. The submit script refuses to run if this file has uncommitted changes. The original frozen claims (FREEZE.md, FREEZE_70B.md, FREEZE_XL.md), their scorer and the 133/135 count are unchanged. This addendum is reported separately.

## Why

Stored development runs show the following on the failing question *Who was someone V-ed by?*:
- With "Answer with a full sentence.", it is often answered correctly. Typical replies take the form "Frank was (someone) watched by Daniel."
- With "Reply with one name only.", it fails.

The dev pattern:

| Model | One name (dev) | Full sentence (dev) |
|---|---|---|
| Gemma | .69–.71 | 1.00 |
| Qwen3.8 | .52–.55 | .88 |
| phi-4 | .11–.12 | .85 |
| OLMo | .65–.68 | .58 |
| Granite | .80–.82 | .76 |

The 70B models were never run with full sentences. This addendum tests the pattern on held-out name pairs.

## Design

- **Split:** test0, English core materials, the 4 main constructions. Test sets 1–3 stay unopened.
- **Models:** Gemma 4 31B, Qwen3.8 27B, phi-4, OLMo 3.1 32B, Granite 4.2 30B, Llama 3.3 70B, Qwen2.5 72B.
- **Settings:** identical to the frozen test0 C1 generation runs (`scripts/slurm/otr_test0_submit.sh`, `otr_70b_test0_submit.sh`): `otr_generate_check.py --chat-template --split test0 --n 512 --question-role agent`, the same seed (2026), the same per-model flags (`--no-thinking` for Qwen3.8 and Granite, `--device-map auto` and 2 GPUs for the 70B models), greedy decoding, `max_new_tokens` 40.
- **The only change:** `--instruction "Answer with a full sentence."` instead of "Reply with one name only."
- **Questions:**
  - failing: *Who was someone {past} by?*
  - working: *Who was the {ing} done by?*
- **Items:** `prepared_prompts` selects items from the seed, n, split and question template, not the instruction. So every full-sentence item is the same item as in the frozen one-name run, and items are paired by `item_id`.
- **Outputs** go to `results/fullsentence_test0/`, so the frozen scorer, which globs `results/otrgen_*_test0_*`, never sees them.
- **Scorer:** the unchanged `otr_generate_check` extractor (credits the gold name in a bare answer, a frame or a full sentence).
- **Intervals:** 2,000 family bootstrap resamples, seed 2026, with `item_mean_test` from `scripts/otr_freeze_score.py`.

## Claims

**FS1 (per model).** Failing-question accuracy, full sentence minus one name, on paired items.
- PASS if the 95% interval is above 0.
- **Predicted PASS:** Gemma, Qwen3.8, phi-4.
- **Predicted no gain** (interval includes 0 or lies below it): OLMo, Granite.
- **No prediction:** Llama 3.3 70B, Qwen2.5 72B (reported descriptively).

**FS2 (per model, descriptive).** Share of full-sentence failing-question replies of the form "*patient* … was … by *agent*". The match is a regular expression on the reply, with names taken from the item. Reported with a family-bootstrap interval, plus 20 randomly drawn unmatched replies per model for inspection.

**FS3 (per model, descriptive).** Working-question accuracy with full sentences. Expected to be at least .90; reported as a check that the instruction does not break the working question.

Every result is reported, including failed predictions. Spanish and Galician are not part of this addendum.

## Analysis

`papers/order-to-role/analysis/fullsentence_addendum.py --fs-dir results/fullsentence_test0 --onename-dir results --split test0`. The same script, run on the stored dev files, gives the development table.
