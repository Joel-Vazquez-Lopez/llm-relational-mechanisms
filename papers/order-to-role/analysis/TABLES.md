[← Analysis guide](README.md) · [Number audit](../NUMBER_AUDIT.md)

# Which table to use

The exporter is a source of table files, not a replacement for the manuscript. Include the table that matches the study, split and measure you want to discuss.

- **Construction design:** `results/tables/paper/t1_constructions.tex` now preserves the tick-column `tabularx` layout already in Overleaf, including its `tab:constructions` label. Keep the existing Overleaf table; no replacement is needed.
- **New frozen knockout:** use `a7_knockout_test1_working.tex`, `a7_knockout_test1_normal.tex` or `a7_knockout_test1_patient.tex`. Each covers all seven models and reports margin loss with its 95% interval, next-token correctness and retained margin. `a7_knockout_test1.tex` bundles those three tables; include either the bundle or selected individual files, not both.
- **New knockout verdicts:** `a7_knockout_test1_verdicts.tex` reports the separately frozen K1–K5 decisions and the descriptive K0 check. These 30 checks are separate from the original C1–C8 totals.
- **Older development knockout:** `a7_knockout_otr12_dev.tex` is the November OTR-12 result for five models, without item-level intervals. Its name and label now identify it as historical development evidence. It must not be presented as the OTR-19 test1 table.

All paths above are under `papers/order-to-role/results/tables/paper/` relative to the repository root. Regenerate the current knockout tables with:

```bash
python papers/order-to-role/analysis/current_tables.py
```

The new knockout tables use a fixed `\small` font and `tabularx`; they do not shrink text or require a savebox. Load `booktabs` and `tabularx`. The construction table additionally needs `amssymb` for `\checkmark`.

The remaining v0.3 exports still use the older `\resizebox`/savebox convention. Their appendix tables need `graphicx`, `booktabs` and `\newsavebox{\papertablebox}` defined once. Their font size after scaling depends on the surrounding page width, so check the compiled page before including them. The new exporter does not change those existing manuscript tables.

The current manuscript snapshot still describes OTR-12 and does not yet include OTR-19/20. The [number audit](../NUMBER_AUDIT.md) records that distinction and flags the stale test1 statement in Methods. These exports do not edit the manuscript or choose where its new results should go.
