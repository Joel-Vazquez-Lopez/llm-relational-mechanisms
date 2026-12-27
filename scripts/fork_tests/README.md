# Fork tests (Paper I): code

Paper page: [Paper I](../../papers/learning-relations/README.md) · [Reproduce](../../papers/learning-relations/REPRODUCE.md).
Protocols and results: [reports/fork_tests](../../reports/fork_tests/README.md).

## `forktest/`: the reusable tool

Library-agnostic. You provide `run_child(state_path, spec) -> outcome`; `forktest` plans the children
(`plan`), runs them resumably (`run`), and applies the pre-stated rules:

- `timing_test`: is time-to-event set by the state? (rank-ICC + permutation test)
- `intervention_test`: does a fix shorten the delay, and does it keep or reset the run's own timing?
- `event_test`: does a loss spike come back on replayed data but not on skipped data?

No dependencies beyond the Python standard library. Check: `python -m pytest forktest/tests` (reproduces E6 and
E7 B from `reports/fork_tests/logs`; set `FORKTEST_LOGS` to point elsewhere).

## Experiment scripts

| Study | Scripts |
|:--|:--|
| E1 continuation of stuck runs | `continue_stuck.py`, `survival_analysis.py`, `survival_mixture_exact.py` |
| E2 probes | `probe_plateau.py`, `probe_names.py`, `analyse_probe.py`, `analyse_probe_names.py`, `aligned_probe.py` |
| E3 fork test (role binding) | `fork_plateau.py`, `analyse_fork.py` |
| E4 warning signals | `e4_signals.py`, `analyse_e4.py`, `analyse_e4b.py` |
| E5/E6 induction (real text, synthetic) | `e5_induction.py`, `e5_stage2.py` |
| E7 when the clock is set, fixes | `e7.py` (uses `E7_INT` in `e5_induction.py`) |
| E8 PolyPythias pre-checks | `e8_precheck.py`, `e8b_skills.py` |
| E9 loss spikes | `e9_spikes.py`, `e9_sweep.sh` |
| E10 data at the fork, E11 halves of layer 1 | `e10.py`, `e11_diag.py` |
| E10b two-copy data, E13 forks at steps 0 and 200 | `e13.py` |
| E12 interventions on role binding | `e12_role.py` |
| E14 real text (UPPMAX Pelle, one L40S) | `e14_lm.py`, `e14_gate.py`, `e14_download_pelle.sh`, `e14_pilot_pelle.sbatch` |
| Design size, weight norm | `fork_budget.py`, `fork_norm.py` |
| Extraction and figures | `extract_origins.py`, `extract_replication_table.py`, `make_figure*.py` (Figure 1: `make_figure_fork.py`; Figure 2: `make_figure_timing.py`) |

E1–E4 import the origins study code: set `ORIGINS_SRC` to a worktree of commit `557b2bd` and `ORIGINS_WEIGHTS` to
its `results/role_learning_origins_v0`. E5/E6/E7/E9 are standalone (PyTorch; MPS or CUDA). TinyStories (E5, E9) is
not included: put `TinyStories-valid.txt` in `scripts/fork_tests/data/` or set `E5_CORPUS` / `E9_CORPUS`.
