# Other question families: stranded-preposition battery on seven models (exploratory, dev)

**Status:** exploratory. This is not a confirmatory test and not part of the frozen claims (FREEZE.md, FREEZE_XL.md, FREEZE_FULLSENTENCE.md). The predictions below were written and committed before any of these runs. The results go in the appendix.

## Why

Reviewers may object that the failure concerns one question family: "Who was someone V-ed by?" on two-participant sentences. This battery asks whether the error appears in other question families, and whether its cause is stranding a preposition in general or the passive agent question specifically.

## What already exists

The stranded-preposition (SP) generator, `src/relational_lab/experiments/stranded_p_stimuli.py` (SP 1.1.0), was built and run in November 2026 on **Gemma 4 31B-it and Qwen3.8-27B only** (`results/otrgen_*_dev_sp_20261116T19*.json`; `docs/order_to_role/review_2026-11/README.md`, C6–C7).

In both models:

- stranded oblique questions ("Who did someone give the book to?") were at ceiling;
- passive agent questions asked about **active** sentences were below ceiling:
  - stranded "by" ("Who was the book given to someone by?"): Gemma .79, Qwen3.8 .90;
  - pied-piped "By whom…": Gemma .95, Qwen3.8 .87;
  - lowest in the *from* frame: Gemma .57, Qwen3.8 .80;
- on **passive** sentences, the same questions were at or near ceiling.

These two results informed the predictions below. For the five other models the predictions are genuine. For Gemma and Qwen3.8 the runs are replications with the current code.

## Design

All items come from the SP 1.1.0 dev split: 17,712 items in 108 cells. Families and splits are OTR's, so no test family is touched.

**Frames:**

- *to*, dative: "Leon gave the book to Mira." / "Leon gave Mira the book."
- *for*, benefactive: "Leon baked a pie for Mira."
- *from*, source: "Leon borrowed the bike from Mira."

**Sentence forms:**

- prepositional (po)
- double object (do; *to* and *for* only)
- stranded cleft
- pied-piped cleft
- passive with the theme as subject (pass_theme)
- passive with the recipient as subject (pass_recip; *to* and *for* only)

**Questions.** None of them names a participant.

| Voice | Example | Asks for |
|---|---|---|
| stranded | Who did someone give the book to? | oblique |
| piped | To whom did someone give the book? | oblique |
| agent | Who gave the book to someone? | agent (control) |
| pass_agent_stranded | Who was the book given to someone by? | agent |
| pass_agent_piped | By whom was the book given to someone? | agent |
| pass_obl_stranded | Who was the book given to by someone? | oblique |
| pass_obl_subject | Who was given the book by someone? | oblique |

**Settings.** These are the same as the main generation runs:

- chat template, greedy decoding, `--max-new-tokens 40`, bf16, seed 2026;
- the instruction `Reply with one name only.`;
- `--no-thinking` for Qwen3.8 and Granite;
- `--device-map auto` on 2 × H100 for the 70B-class models.

Answers are scored by `scripts/otr_generate_check.extract_answer`. An ambiguous answer or no answer counts as wrong.

**Models:** Gemma 4 31B-it, Qwen3.8-27B, phi-4, OLMo-3.1-32B-Instruct, Granite-4.2-30B, Llama-3.3-70B-Instruct and Qwen2.5-72B-Instruct.

**Outputs:** `results/sp_battery_dev/`. Job IDs are logged in `docs/order_to_role/sp_battery_attempts.md`.

## Predictions

These were written before the runs. "Active sentences" means the po, do, stranded-cleft and pied-piped-cleft forms.

- **P1. Stranding alone does not cause the error.** On active sentences, accuracy on stranded oblique questions is at least .90 in every model.
- **P2. The error follows the passive agent question.** On active sentences, accuracy on passive agent questions (stranded and pied-piped pooled) is lower than on the active agent control in at least 5 of 7 models.
- **P3. It needs a voice mismatch.** On passive sentences, accuracy on passive agent questions is at least .90 in at least 6 of 7 models.
- **P4. Wrong answers name the other participant.** Among wrong answers to passive agent questions on active sentences, most name the other participant rather than being ambiguous or empty. This holds in every model that has at least 20 such errors.
- **P5. *From* is the hardest frame.** On active sentences, accuracy on passive agent questions is lowest in the *from* frame in at least 4 of 7 models.

## Reporting

Every prediction is reported as held or not held, with per-model numbers, in an appendix table. A failed prediction is reported as such. phi-4 is weak on several baselines, so a phi-4-only miss is reported, not explained away. None of these results changes a frozen claim.
