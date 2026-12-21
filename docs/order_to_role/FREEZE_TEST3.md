# FREEZE_TEST3 — block X: cross-construction transfer of the role direction (OTR-22)

Status: frozen before any run on test set 3. Commit this file and `scripts/otr22_direction_transfer.py`
before submitting; `scripts/slurm/otr22_submit.sh test3` refuses to run otherwise.
Earlier results (test sets 0–2, all development analyses) were available when these predictions were written.
No OTR-22 run (dev or test) existed when they were written.

## Question
OTR-17 fitted the role direction on all four main constructions and evaluated it on held-out name-pair
families (FREEZE_TEST2, D1–D4). Does a direction fitted on one construction family move answers in the
other family? This tests whether the direction captures role, not only the contrasts it was fitted on.

## Runner and settings (fixed)
- `scripts/otr22_direction_transfer.py` v1.0.0 = OTR-17 v1.0.0 with two flags: `--fit-constructions`,
  `--eval-constructions`. Fit and evaluation families are the OTR-17 seeded halves (seed 2026); fit and
  evaluation constructions are disjoint.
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

## Reporting
All outcomes are reported, pass or fail, in a separate block from test sets 0–2. Job ids go to
`docs/order_to_role/test3_attempts.md`.
