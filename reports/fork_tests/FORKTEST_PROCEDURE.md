# Fork test: a practical procedure for a stuck training run (draft, from the Paper I experiments)

Question it answers: is a run's time to escape a plateau set by its current state (weights + optimiser), or by the
data it will see next? The answer decides what to do: if the data decides, reshuffling or changing data is a
reasonable fix; if the state decides, a restart from the same checkpoint with new data will repeat the delay, and
the options are a different checkpoint or seed, or an intervention on the state.

1. Save the state (weights, optimiser, schedule position) of several runs at the same step. Runs that differ only by
   seed are enough. Minimum: 4 runs if the effect may be strong, 8 for moderate effects (RESULTS_BUDGET.md).
2. Make 3 copies of each, changing only the data order (new data seed). Train each copy until the event (for
   example a probe accuracy threshold) or a step cap; record the step.
3. Run forktest.timing_test(results, fresh_children). 'state' -> the state sets the timing; 'memoryless' -> it
   does not; 'partial' with a small design -> undecided, add runs before concluding.
4. To test a fix (higher learning rate, re-initialising a layer, different data), add copies with that change and
   run forktest.intervention_test: it says whether the fix shortens the wait and whether the runs keep their order.

Cost: 12-24 extra partial runs from saved states; no change to the training code beyond saving and restoring the
full state and the data seed.

Evidence so far (laptop scale, two synthetic tasks): induction task E3/E6/E7/E13 and role binding E3 (E12 running).
Not yet tested on a language model trained on real text (E14 proposed).
