[← Paper I](README.md) · [Results](RESULTS.md) · [Methods](METHODS.md) · [Code](../../scripts/fork_tests/README.md)

# Reproduce

Code is in [`scripts/fork_tests`](../../scripts/fork_tests/README.md). Small per-child outputs (evaluation JSONL,
parent lists, analysis outputs) are in [`reports/fork_tests/logs`](../../reports/fork_tests/logs); the scripts and
result files call that folder `runs/`. Saved training states (about 2.7 GB) are not tracked.

## Setup

- Python 3.11 with PyTorch (MPS or CUDA). The `forktest` tool needs only the standard library:
  `python -m pytest scripts/fork_tests/forktest/tests` re-derives E6 and E7 B from the logs (set `FORKTEST_LOGS` to
  point elsewhere).
- Role-binding studies (E1-E4, E12) import the origins study's code: set `ORIGINS_SRC` to a worktree of commit
  [`557b2bd`](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/tree/557b2bd) and `ORIGINS_WEIGHTS`
  to its `results/role_learning_origins_v0`.
- Real text: E5 reads `TinyStories-valid.txt` (`E5_CORPUS`); E14 downloads its two pinned files on an UPPMAX Pelle
  login node with `e14_download_pelle.sh <project>` and runs with `sbatch -A <project> e14_pilot_pelle.sbatch
  <project>`.

## From each result to its code and logs

| Result | Experiment | Script (in `scripts/fork_tests`) | Logs (in `reports/fork_tests/logs`) |
|:--|:--|:--|:--|
| Results §1, Table 1 | E1 continuation, exit rate | `continue_stuck.py`, `survival_analysis.py`, `survival_mixture_exact.py` | `continuation/` |
| Results §2, Figure 1A | E3 fork test, role binding | `fork_plateau.py`, `analyse_fork.py` | `fork/` |
| Results §2, Figure 1B | E6 fork test, induction | `e5_induction.py`, `e5_stage2.py` | `e6/` |
| Results §3, Table 2, Figure 2A | E7 A, E13 | `e7.py A`, `e13.py` | `e7/A/`, `e13/` |
| Results §4, Table 3, Figure 2B | E7 B, E10, E10b, E11 | `e7.py B`, `e10.py`, `e13.py`, `e11_diag.py` | `e7/B/`, `e10/`, `e13/`, `e11_diag.out` |
| Results §4, Table 4 | E12 role binding | `e12_role.py` | `e12/` |
| Results §5, Table 5 | E4 signals, weight norm, E2 probes | `e4_signals.py`, `analyse_e4.py`, `analyse_e4b.py`, `fork_norm.py`, `probe_plateau.py`, `aligned_probe.py` | `probe/`, `budget/fork_norm.out` |
| Results §6 | E5, E8, E14 | `e5_induction.py`, `e8_precheck.py`, `e8b_skills.py`, `e14_lm.py`, `e14_gate.py` | `e8/`, `e14/` |
| Results §7 | Design size | `fork_budget.py` | `budget/fork_budget.out` |
| Methods, seed audit | Parent draw, shared data streams | `seed_check.py` (with `survival_analysis.py`) | `fork/`, `e6/` |
| Figures 1, 2 | | `make_figure_fork.py`, `make_figure_timing.py` | read the logs above |

Each script's header gives its commands (`run`, `analyse`, ...). The analysis outputs (`analyse.out`) are the
numbers quoted in the result files.
