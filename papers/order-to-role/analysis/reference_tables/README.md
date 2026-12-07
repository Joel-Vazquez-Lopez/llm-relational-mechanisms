# Reference tables from the v0.3 development analysis

These two CSVs preserve the earlier second-to-second transplant analysis. They are inputs to `paper_tables.py`, not new model results or held-out claims. The rows record development data only. Their `model`, `stimuli`, `answer_position`, `donor` and `recipient` columns identify each comparison.

`table_definitions.json` preserves the construction and claim-definition table layouts used by the same exporter. It lets the exporter run without an Overleaf source file. The frozen protocols in `docs/order_to_role/` remain the authority for claim definitions.

The other tables used by the exporter are rebuilt from the archived outputs through the commands in [REPRODUCE.md](../../REPRODUCE.md).
