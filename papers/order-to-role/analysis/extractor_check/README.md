# Extractor check (Spanish/Galician test0 generation)

English test0 generation replies are all bare names (7,168 of 7,168 classed `direct`), so the
extractor plays no role there. In Spanish and Galician test0, 512 of 16,400 replies (3.1%) needed
the extractor (`statement`, `inferred`, `ambiguous`, `none`); most are OLMo in Galician and phi-4 in Spanish.

**Worst case first.** `xl_c1_sensitivity.py` sets every non-`direct` reply to the value that most
hurts XL-C1 and rescored it with the frozen scorer's own function (run from the repo root: `python papers/order-to-role/analysis/extractor_check/xl_c1_sensitivity.py .`; the one argument is the repo root, under which it finds `scripts/` and `results/`): all 10 XL-C1 verdicts still pass
(weakest: OLMo Galician, 0.53 -> 0.31 [0.22, 0.39]). The extractor cannot change a confirmatory verdict.

**Hand check (measures extractor accuracy).** `sheet.csv` has 150 blind rows (50 statement, 50 inferred,
20 ambiguous, 20 none, 10 direct; seed 2026). For each row, write in `label` the name the reply gives
as its answer to the question, exactly as spelled in `name_1`/`name_2`; write `BOTH` if it gives both
or you can't tell which, `NONE` if it gives no answer, refuses or names someone else. `key.csv` holds
the extractor output; don't open it while labelling. Then run `python score_sheet.py`.
