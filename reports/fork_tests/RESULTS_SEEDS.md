# Seed audit (27 Dec 2026; exploratory, after all runs)

`python3 scripts/fork_tests/seed_check.py`, run with `runs/` pointing at `reports/fork_tests/logs` and
`origins_trajectories.csv` built by `extract_origins.py` (see [Reproduce](../../papers/learning-relations/REPRODUCE.md)).

**Parents.**
- E3 (role binding): the 12 parents were drawn before any fork with `random.Random(2026).sample` from the 35 origins
  runs on the plateau at 25,600 updates (`EXPERIMENTS_PLAN.md`, E3 units). Re-running the draw gives exactly the 12
  runs used.
- E6 (induction): seeds 101–112 in order; the rule replaced any seed that had already exited at the fork step, and
  none had (`runs/e6/fork/parents.json`). E7, E10, E10b, E11 and E13 reuse these 12 parents.

**Seeds and data.**
- Role binding: initialisation seeds 38101–38108 and data-order seeds 39101–39108, crossed (64 runs); one fixed
  torch seed (40001) after initialisation, so no order seed enters the model's random state. A data stream is
  Python's `Random(order + 16131013)`.
- Induction: initialisation and parent data from the run seed; children's data from `np.random.default_rng([ds, step])`.
- Children 1–5 of every parent use the same five new streams (E3 order seeds 49001–49005; E6 data seeds 59001–59005);
  child 0 replays the parent's own stream (checked against the saved schedule digest on role binding).
- The children of one parent did see different data: their losses differ at the first evaluations.

**Do the shared streams favour some children?** Ranks of the five children within each parent, averaged per stream;
p from 10,000 permutations within parents. E3, 12 parents: 2.58, 3.33, 3.21, 3.08, 2.79, p = .70. E6, 6 parents
whose children are not all tied: 2.42, 4.08, 3.25, 2.42, 2.83, p = .11. No stream is consistently fast or slow, so
sharing them does not create the agreement between copies.
