# E2 results: what the models hold during the plateau (22 Dec 2026, exploratory)

All 64 origins models × 8 saved checkpoints. Probes: logistic regression, trained on `unseen_roles_rich`, tested on
`unseen_quartets_rich` (other quartets and names). Scripts: `probe_plateau.py`, `probe_names.py`,
`analyse_probe*.py`, `aligned_probe.py`. Raw: `runs/probe/*.csv`. Stages as in `survival_analysis.py`.

## E2 as pre-stated (readout position, "is the answer the first-mentioned participant?"): uninformative
0.500 on every plateau checkpoint, but only 0.58 on exited checkpoints whose behaviour is 0.997, so the probe fails
its positive control (the answer position holds the name to output, not this bit). Not evidence either way
(EXPERIMENTS_PLAN.md, deviation 3).

## E2b (added after E2, exploratory): role at each participant name's own position

| Stage | n checkpoints | block0 | block1 | block2 | shuffled labels | behaviour |
|---|---:|---:|---:|---:|---:|---:|
| untrained (step 0) | 64 | 0.682 | 0.687 | 0.693 | ≈0.50 | 0.501 |
| before plateau | 278 | 0.595 | 0.572 | 0.562 | ≈0.50 | 0.521 |
| **plateau** | 100 | 0.600 | 0.569 | 0.545 | ≈0.50 | 0.500 |
| exited | 63 | 0.855 | 0.854 | 0.851 | ≈0.50 | 0.997 |

(means; 10th–90th percentile ranges in `analyse_probe_names.py` output). Positive control passes (0.85 when exited).

Around each model's exit (45 models that exit; best layer; checkpoints double in spacing):

| relative checkpoint | −3 | −2 | −1 | 0 (first exited) | +1 |
|---|---:|---:|---:|---:|---:|
| probe | 0.573 | 0.584 | 0.638 | 0.856 | 0.861 |

- 43/45 models increase from the last checkpoint before exit to the first after (0.638 → 0.856).
- 37/45 are, at their last checkpoint before exit, **below their own untrained value**.

## Reading
- **No hidden role binding on the plateau.** Role information at the names is not merely unused: it is *lower*
  than in the untrained network (0.60 vs 0.70; the untrained value reflects surface cues such as position and "by",
  picked up by random features). Training first suppresses it while event selection is learned.
- **It appears with the behavioural jump**, with at most a small rise at the checkpoint before (0.58 → 0.64).
- This matches the internal "representation collapse" reported during plateaus by Gopalani & Hu (2025), here with a
  linguistic interpretation: the participants are found, their roles are not represented, and both appear together
  at the exit.
- Not shown: that the decodable role is causally used (no intervention); probes are linear and coarse in time.
