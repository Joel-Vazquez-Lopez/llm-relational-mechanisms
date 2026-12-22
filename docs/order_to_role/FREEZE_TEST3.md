# FREEZE_TEST3 — blocks X (role-direction transfer, OTR-22) and Y (head baseline, OTR-23)

Status: frozen before any run on test set 3. Commit this file, `scripts/otr22_direction_transfer.py` and
`results/headbase_dev/otr23_control_heads.json` before submitting; the submit scripts refuse otherwise.
Revision 2 (before test set 3 was opened): added X5 (equal-magnitude edits, runner v1.1.0) and block Y.
Revision 3 (before test set 3 was opened): Y1 interpretation reworded after the dev control scan (see block Y).
Earlier results (test sets 0–2, all development analyses) were available when these predictions were written.
No OTR-22 run (dev or test) existed when they were written.

## Question
OTR-17 fitted the role direction on all four main constructions and evaluated it on held-out name-pair
families (FREEZE_TEST2, D1–D4). Does a direction fitted on one construction family move answers in the
other family? This tests whether the direction captures role, not only the contrasts it was fitted on.

## Runner and settings (fixed)
- `scripts/otr22_direction_transfer.py` v1.1.0 = OTR-17 v1.0.0 with two flags: `--fit-constructions`,
  `--eval-constructions`. Fit and evaluation families are the OTR-17 seeded halves (seed 2026); fit and
  evaluation constructions are disjoint. v1.1.0 adds five equal-magnitude random edits
  (`eqnorm_random_k1_*`): each name moves by the same distance as in the role swap, along a random direction.
- Directions: (A) fit {active, passive} → evaluate {object_cleft, by_cleft};
  (B) fit {object_cleft, by_cleft} → evaluate {active, passive}.
  Within each fitting pair, grammatical function is collinear with mention order, so only the role
  direction is interpreted; order/function swaps are reported but not claimed.
- Layer: each model's frozen role layer (Gemma 28, Qwen3.8 29, phi-4 15, OLMo 18, Granite 37,
  Llama 70B 34, Qwen2.5 72B 48). Split test3. Chat template, instruction "Reply with one name only.",
  model flags as in OTR-17. Only prompts answered correctly unedited are scored (as OTR-17).
- Outcome per model and direction: OTR-17 summary of `swap_role_k1` (mean delta = edited − unedited
  logit difference; negative = toward the other name; 95% family-bootstrap CI, 2,000 draws, seed 2026),
  its share of the whole-state reference, and the five `swap_random_k1_*` deltas.

## Predictions (7 models)
- **X1** (direction A, fit canonical → clefts): `swap_role_k1` delta has its 95% CI entirely below 0 in at
  least 5 of 7 models.
- **X2** (direction B, fit clefts → canonical): same rule, at least 5 of 7 models.
- **X3** (specificity, point rule): in every model–direction where X1/X2 holds, the mean absolute delta of
  the five random k=1 swaps is below one fifth of |role-swap delta|.
- **X5** (equal magnitude, point rule): in each direction, in at least 5 of 7 models, the mean absolute delta
  of the five `eqnorm_random_k1_*` edits is below half of |role-swap delta|.
- **X4** (secondary, magnitude): in direction A, share of the reference ≥ .30 (point estimate) in at least
  4 of 7 models.

## Interpretation fixed in advance
- X1 and X2 pass: the role direction carries across construction families; the paper may say the
  role-related direction "transfers across constructions".
- Only one passes, or fewer models than required: transfer is partial or asymmetric; the paper reports it
  as such and keeps the direction claim tied to the constructions used for fitting.
- Both fail: the direction is construction-specific; the paper states that the direction captures role
  contrasts within the fitted constructions only.
- Direction B evaluates actives and passives pooled; small effects in actives (OTR-17/D2) are expected and
  are not a separate claim.

## Block Y — head baseline (OTR-23)
Question: C5 compared the frozen top-20 heads with random heads from the same layers. Are they specific to
the failing question, or would any set of heads that matter for role questions repair it as well?

Control heads (fixed before test set 3 is opened, development data only):
- Stage A runs the OTR-09 head scan, unchanged, on the ordinary contrast: base "Who did someone {lemma}?",
  source "Who {past} someone?", split dev, same models, layers and settings as the frozen scans.
- Rule: control20 = the 20 best-ranked heads of that scan that are not in the model's frozen top-20
  (`scripts/otr23_control_heads.py`). The list per model is committed in
  `results/headbase_dev/otr23_control_heads.json` before any test set 3 job.

Test runs (split test3, `scripts/slurm/otr23_submit.sh`):
- Repair: OTR-09 `--skip-scan` with the frozen top-20, `--heads` control20, 5 random draws of 20 heads
  from the frozen heads' layers; same items, failing question "Who was someone {past} by?" repaired from
  "Who was the {ing} done by?".
- Knockout: OTR-19 (mean ablation at the answer position) with the frozen top-20 and with control20.

Prediction:
- **Y1**: repair by the frozen top-20 minus repair by control20, paired by item, has a 95% family-bootstrap
  CI (2,000 draws, seed 2026) entirely above 0 in at least 5 of 7 models.
Reported, not claimed: overlap between the control scan's top-20 and the frozen top-20; control20 repair
against random heads; knockout margin drops for both sets on the working, ordinary-agent and patient
questions.

Revision 3 (after the dev control scan, before test set 3 was opened; prediction Y1 unchanged): the dev
control scan's top-20 shares 10-19 heads with the frozen top-20 (Qwen2.5 72B 10, Llama 70B 13, Gemma 14,
Granite 14, Qwen3.8 16, OLMo 17, phi-4 19; `results/headbase_dev/otr23_control_heads.json`). The failing
question thus runs largely through the heads that select the participant for ordinary role questions
(reported as exploratory, dev). control20 is therefore the next 20 role-relevant heads, and Y1 tests
concentration, not specificity to the failing question.

Interpretation fixed in advance: Y1 passes -> the repair is concentrated in the frozen top-20 rather than
spread over the heads that serve role questions. Y1 fails -> the repair is spread over role-relevant heads
generally, and C5 is reported against this baseline. Neither outcome makes the heads specific to the
failing question; the paper does not claim that.

## Not frozen (exploratory, development data)
OTR-24 (question-first prompts, `scripts/slurm/otr24_dev_submit.sh`) runs on dev only and is reported as
exploratory.

## Reporting
All outcomes are reported, pass or fail, in a separate block from test sets 0–2. Job ids go to
`docs/order_to_role/test3_attempts.md`.
