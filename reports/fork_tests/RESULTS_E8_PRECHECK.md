# E8 pre-checks (exploratory, 24 Dec 2026): is there a real-text skill whose timing varies across Pythia seeds?

Public PolyPythias-14M checkpoints (10 seeds), streamed and deleted; scripts `e8_precheck.py`, `e8b_skills.py`;
raw scores in `runs/e8/`. Used only to choose whether and where to run a real-scale fork test. No claim from it.

1. **Copying repeated random tokens**: 0 in every seed at steps 512 and 1,000; 0.19-0.32 at 2,000; 0.42-0.63 at
   4,000. All seeds start in the same 1,000-step window and the rise is gradual. Little seed-to-seed spread to test.
2. **Skills (12/12/10/10/8 items)**, family accuracy per seed at steps 2k-143k:
   - Subject-verb agreement across an attractor: clear seed differences. First checkpoint at >= 0.75:
     seed 6 at 4k; seeds 3, 7, 8 at 8k; seeds 0, 4, 5 at 16k; seeds 1, 2, 9 at 32k (about 8x spread), mostly
     monotonic after that (seed 5 dips at 64k).
   - Name tracking (IOI): noisy, non-monotonic at this size (e.g. seed 0: 0.50, 0.92, 0.92, 0.50, 0.83).
   - Continuing a sequence instead of repeating it, and counting: never learned at 14M (model repeats the last item).
   - Bracket type: near ceiling from step 2,000.
   - Single items flip right/wrong 1.4 times on average over 7 checkpoints: item-level timing is too noisy at 14M.
3. **Cost of forking the agreement skill at the original recipe** (2M tokens per step): children would need up to
   ~30k steps (~60B tokens) from a fork at 2-4k; at 14M that is roughly 10-20 GPU-hours per child, hundreds for
   10 parents x 3 children. Not affordable as designed.
