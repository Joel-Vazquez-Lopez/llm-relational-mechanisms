# How small can a fork test be? (re-analysis of finished runs; exploratory, no new training)

Script: fork_budget.py; output: runs/fork_budget.out. For each finished induction-task fork (12 parents x 5
children at steps 0, 200 (E13), 500, 1,000, 1,500 (E7 A) and 2,200 (E6)), 400 random sub-designs of P parents x K
children were tested with the E3 rule (ICC >= 0.50 and p < .01 -> 'state'), 2,000 permutations. The vectorised
statistic reproduces forktest.timing_test on every full design (identical ICC, p within permutation noise).

Share of sub-designs that reach the full design's verdict:

| fork step (full ICC) | 4 x 2 | 4 x 3 | 6 x 2 | 6 x 3 | 8 x 3 | 12 x 2 | 12 x 3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 500 (0.76, state) | 0.01 | 0.46 | 0.23 | 0.84 | 0.97 | 0.92 | 1.00 |
| 1,000 (0.96, state) | 0.23 | 0.95 | 0.96 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1,500 (0.98, state) | 0.35 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2,200 (0.99, state) | 0.38 | 0.97 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 0 (0.42, partial) | 0.63 | 0.53 | 0.64 | 0.56 | 0.55 | 0.67 | 0.66 |
| 200 (0.45, partial) | 0.70 | 0.60 | 0.68 | 0.56 | 0.51 | 0.69 | 0.74 |

Readings:
- When the state decides strongly (ICC >= 0.95), **4 runs x 3 copies (12 children) or 6 x 2 reach the right
  verdict 95-100% of the time**. 4 x 2 almost never can: with 8 outcomes the permutation p cannot fall much below
  .01 (105 distinct splits), a floor of the design, not of the data.
- At a moderate effect (ICC 0.76), **8 x 3 (97%) or 12 x 2 (92%)** are needed; 6 x 3 gives 84%.
- Near the threshold (ICC 0.42-0.45, 'partial'), small designs disagree with the full one in 30-50% of draws, as
  expected for an effect close to the rule's boundary; a partial verdict from a small design should be read as
  "undecided", not as evidence against the state.
- Per run: the exit step of a single copy predicts another copy's rank across runs with Spearman 0.97-1.00 when
  ICC >= 0.95, 0.77 at 0.76, and 0.43-0.46 near 0.4. Where the state decides, one copy already says which runs will
  escape late.

## Reviewer check: does the weight norm at the fork predict the order? (fork_norm.py, runs/fork_norm.out)
After Khanh et al. 2026 (grokking delay as first passage of the weight norm). Spearman over 12 parents between the
squared norm of all weights at the fork and the median exit of its children: -0.33 (step 200), -0.47 (500),
-0.60 (1,000, p = .04), -0.64 (1,500, p = .03), -0.45 (2,200); per-layer norms -0.44 to +0.57, none p < .05.
A larger norm goes weakly with an earlier escape, but it accounts for far less than the state does (the children's
own exits agree at ICC 0.96-0.99 from step 1,000). The norm is not what carries the order here. Exploratory; 12
parents; no correction for the 15 correlations.
