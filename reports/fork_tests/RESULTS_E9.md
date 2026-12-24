# E9 results (25 Dec 2026). Plan and pre-stated rules: EXPERIMENTS_PLAN.md, E9.

## Stage 1, find the regime: no spikes at any learning rate

4 learning rates x 2 seeds x 4,000 steps (warm-up 500), pre-LN GPT with MLPs, no QK-layernorm, no z-loss,
byte-level TinyStories. Spike = loss EMA more than 0.5 nats above its running minimum (rule stated in advance).

| run | lowest EMA after warm-up | final EMA | largest rise above running minimum |
|---|---:|---:|---:|
| lr1e-1_s1 | 2.534 | 2.736 | 0.350 |
| lr1e-1_s2 | 2.614 | 2.698 | 0.264 |
| lr1e-2_s1 | 0.830 | 0.838 | 0.019 |
| lr1e-2_s2 | 0.828 | 0.835 | 0.021 |
| lr3e-2_s1 | 1.006 | 1.014 | 0.019 |
| lr3e-2_s2 | 1.006 | 1.014 | 0.019 |
| lr3e-3_s1 | 0.773 | 0.781 | 0.015 |
| lr3e-3_s2 | 0.780 | 0.787 | 0.019 |

No run spiked or diverged, so no learning rate meets the rule ("at least half spike, fewer than half diverge")
and **stage 2 was not run**, as the plan requires (`e9_stage2.py pick`, output in runs/e9/pick.out).
At 1e-1 training degrades slowly instead (EMA 0.26-0.35 nats above its minimum, ending near 2.7 nats, far
worse than 0.78 at 3e-3): the model fails gradually, not through a spike. At this size (4 layers, d = 256,
4,000 steps) the attention-logit growth that Wortsman et al. 2023 use to make small models spike does not show
up within the run. A new stage-1 design (longer runs, larger width, no warm-up, or a higher LR range) is a
change to the plan and needs Joel's approval before anything runs.
