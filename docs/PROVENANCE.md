# Research provenance and separation

**Official code:** This repository is the researcher's hands-on implementation and the principal codebase going
forward. All pre-registered studies live here.

The initial JSON numbers in this repository are **invented fixtures**. They are not a reproduction of the original
model runs. Transfer historical material only after rights, source hashes and scientific status checks.

## Earlier phases (retired repositories)

Two earlier repositories preceded this one. They were retired in December 2026; this section is the record of what
they contained, and their key reports are kept in [history/](history/README.md). Their results are **exploratory or historical**: none is a pre-registered finding of this repository,
and none should be cited as one.

### Phase 0: relational computation (September 2026)

Synthetic studies D1–D9 on small Transformers that receive relations through an artificial "oracle" channel, with no
natural language.

- **Valid and useful:** [D5](history/2026-09-relational-computation/d5_final_report.md), a causal result: moving which relations had training support moved where the model
  failed, across paired seeds. D1 and [D8](history/2026-09-relational-computation/d8a_discovery_report.md) showed that information about the participants could be present locally
  while not being used in the final decision.
- **Invalid:** D2, D6, original D7 and D9 failed their own validity checks ([evidence ledger](history/2026-09-relational-computation/02_current_evidence.md)); their numbers are descriptive only.
- **Lesson carried forward:** *information being present is not the same as it being used*, and every study needs a
  validity gate decided in advance.

### Phase 1: relational transfer (October 2026)

A multi-workstream exploration (synthetic training, small and mid-sized pretrained LMs, probing and patching),
closed by a [critical audit](history/2026-10-relational-transfer/audit-2026-10-20_REPORT.md) on 20 October 2026 of about 300
catalogued records ([full ledger](history/2026-10-relational-transfer/audit-2026-10-20_EXPERIMENT_LEDGER.md)).

- **Event without roles (precursor of Paper I).** On a synthetic two-event task, a two-layer Transformer identified
  the queried event 100% of the time but answered correctly only 53% of the time. This is the first sighting of the
  event-selection / role-binding dissociation studied in `role_mechanism_replication_v0` and
  `role_learning_origins_v0` ([report](history/2026-10-relational-transfer/brain-o_event-selection-and-routing_2026-10-15.md)).
- **Wrong answer, right preference (precursor of Paper II).** Qwen2.5-7B often generated the wrong participant
  while its logits still moved towards the correct one when the sentence changed. This motivated separating what
  a model represents from what it outputs ([report](history/2026-10-relational-transfer/qwen_wrong-answer-right-preference_2026-10-20.md)).
- **Probing can mislead.** High-capacity probes memorised all labels even from raw one-hot tokens on a small
  training table. Probe accuracy alone does not show that a model computed a relation
  ([report](history/2026-10-relational-transfer/compass_probe-false-positives_2026-10-15.md)).
- **The question wording matters a lot.** Asking for both roles at once instead of one at a time changed one small
  model's accuracy from 3% to 91% on the same sentences.
- **What did not hold:** an ability-independent benefit of ordered-role training, a role-indexed access mechanism
  in Qwen (the frozen prediction failed), and any shared developmental mechanism across models.
- **Lesson carried forward:** the October audit concluded that the phase produced more activity than progress
  towards its main claim. This repository was started on 24 October with fewer, pre-registered studies instead.

