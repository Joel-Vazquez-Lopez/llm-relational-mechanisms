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

## Stage 1b (25 Dec 2026): d = 512, no warm-up, 6,000 steps; spikes counted after step 500

| run | lowest EMA | final EMA | "spike" step by the rule |
|---|---:|---:|---|
| lr1e-1_s1 | 2.77 | 2.93 | None |
| lr1e-1_s2 | 2.78 | 2.91 | None |
| lr3e-1_s1 | 15.10 | 23.24 | 505 |
| lr3e-1_s2 | 10.65 | 30.01 | 503 |
| lr3e-2_s1 | 2.45 | 2.47 | None |
| lr3e-2_s2 | 2.43 | 2.52 | None |

Without warm-up no run trained properly: at 3e-2 and 1e-1 the loss stayed at 2.5-3.0 nats (stage 1 reached 0.78),
and at 3e-1 both runs blew up in the first steps and stayed between about 10 and 30 nats, far above the 5.5 nats of a model that
predicts all 256 bytes equally. The rule picked 3e-1 because both of those runs crossed the threshold at steps
503-505, the first steps counted: fluctuations of a run that had already failed, not spikes of a trained model.
**The rule as written did not exclude this case; that is a gap in the rule, found after the run.** I stopped stage 2
(started automatically at 3e-1) after its first parents, deleted their stored states, and do not count the pick.
**Reading:** no learning rate produced real spikes at laptop scale in either sweep. As pre-stated, the spike
question is dropped from Paper I and reported as a negative: this proxy (Wortsman et al. 2023 style, 4 layers,
d = 256-512, byte-level TinyStories, up to 6,000 steps) does not spike on a laptop.
