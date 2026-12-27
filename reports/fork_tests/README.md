# Fork tests (Paper I): lab notebook with protocols, results and logs

Paper page: [Paper I · Memoryless across seeds, mostly set within a run](../../papers/learning-relations/README.md).
Code: [scripts/fork_tests](../../scripts/fork_tests/README.md).

- `EXPERIMENTS_PLAN.md`: every experiment's plan, predictions and decision rules, written before it ran, with
  deviations and outcomes logged in place. Dates are when each part was written.
- `RESULTS_E1.md` … `RESULTS_E14.md`, `RESULTS_PREDICT.md`, `RESULTS_BUDGET.md`: results against the pre-stated readings
  (E12: interventions on role binding; E14: real-text pilot and two exploratory test runs, gate not met).
- `POSITIONING.md`: where this sits in the literature (checked 24 Dec 2026). `NOVELTY.md`: earlier gap notes. `LITERATURE.md`: verified references.
  `PROTOCOL_DRAFT_plateau_continuation.md`: the first draft of the E1 protocol.
- `origins_runs.csv`, `replication_table.txt`: per-run summaries extracted from the origins study.
- `figures/`: SVG figures.
- `logs/`: small per-child outputs (evaluation JSONL, parent lists, analysis outputs; about 8 MB). The result files
  refer to these as `runs/...`; here they sit under `logs/` with the same subpaths. Checkpoints (~2.7 GB) are not
  tracked.

The binding-task studies (E1–E4) use the origins study code and weights at commit
[`557b2bd`](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/tree/557b2bd) on branch
`experiments/role-learning-origins-v0`.
