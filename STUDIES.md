![Model Linguistics — Experience / Computation / Generalization](assets/model-linguistics-banner.svg)

# Research guide — two studies of relational computation

[← Model Linguistics](README.md) · [Historical Development](investigations/README.md)

Understanding a sentence can require finding the relevant event, identifying its participants and selecting the role requested by a question. These studies approach that problem from **different experimental directions**.

| | Paper I · Fork tests of a learning plateau | Paper II · Order-to-Role |
|:--|:--|:--|
| **Object of study** | When identically configured runs leave a learning plateau, and why | Behavior and computation of pretrained LLMs |
| **Core contrast** | Luck (the coming data) versus the state of each run; speed versus order | Order, grammatical function, semantic role and response condition |
| **Mechanistic angle** | Forking runs, interventions at the fork (learning rate, optimiser, layers, data), warning signals | Information at token positions, attention/MLP updates and answer selection |
| **External-validity limit** | Two small synthetic tasks; real text could not test the question at this scale | Marked constructions and answer formats can influence apparent errors |

---

## Paper I · Fork tests of a learning plateau

**[Paper I · Memoryless Across Seeds, Mostly Set Within a Run](papers/learning-relations/README.md)**

Identically configured Transformers leave a learning plateau at very different times. Pooled over 80 role-binding
runs, exits look like chance; fork tests (copies of one stuck run trained on new data orders) show that each run's
delay is mostly set by its state: rank-ICC 0.85 on role binding and 0.99 on induction. On induction the timing is
largely settled by step 500 to 1,000; a brief learning-rate increase shortens the wait and keeps the order, while
re-initialising the first attention layer erases it. On role binding the interventions have no clear effect. Every
rule was stated in advance; failed predictions and five unsuccessful real-text attempts are reported.

**Read:** [Paper I](papers/learning-relations/README.md) · [Evidence ledger](papers/learning-relations/EVIDENCE.md) · [Reproduce](papers/learning-relations/REPRODUCE.md) · [Studies that led to it (stages A–F)](investigations/learning-to-bind/README.md)

---

## Paper II · Order-to-Role

**[Study overview](papers/order-to-role/README.md)**

*Working direction: grammatical roles, response conditions and causal answer selection in pretrained LLMs.*

The experiments separate first-mentioned position, grammatical subjecthood and thematic role across controlled constructions. They also ask whether apparent errors change when a model is scored by first-token choice, instructed to reply with a bare name, or allowed to generate a sentence.

Development-only results include important **measurement artifacts**, unusual-question effects and within-item differences between response conditions. Layerwise probes, logit-lens measurements and activation interventions ask increasingly specific questions but should not be treated as interchangeable kinds of evidence.

**Read:** [Evidence and caveats](papers/order-to-role/EVIDENCE.md) · [Experiments](papers/order-to-role/EXPERIMENTS.md) · [Layer study](papers/order-to-role/LAYERS.md) · [Reproducibility](papers/order-to-role/REPRODUCE.md)

The 24 November manuscript draft (25 November state snapshot) organizes the investigation around name-state encoding, layerwise development, question-side readout and generality. English test0 was frozen on November 26, followed by a separate Spanish/Galician addendum; both have archived outputs. [FREEZE.md §6](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/blob/9c437928f61351a72e8d7be4cac6d3a964844a7e/docs/order_to_role/FREEZE.md#6-scoring-failures-log) records a development dry run (C5 not evaluable there); it is not a held-out pass/fail matrix. This guide does not assert an independent English or XL test0 scoring audit.

**[Paper architecture](papers/order-to-role/PAPER_MAP.md)** · **[Transfer and generality](papers/order-to-role/TRANSFER.md)** · **[Validation status](papers/order-to-role/EVIDENCE.md)**

**Where the work lives on `main`:** [OTR scripts](scripts/) · [Stimulus generators](src/relational_lab/experiments/) · [Frozen protocols](docs/order_to_role/FREEZE.md) · [Curated results](papers/order-to-role/results/) · [November review package](docs/order_to_role/review_2026-11/README.md) · [Raw result files](results/) · [WIKI-ROLES dataset](https://huggingface.co/datasets/Jovaz/wiki-roles)

---

## Materials, ownership and research integrity

- [Repository map](papers/MAP.md) — canonical source locations and branch responsibilities.
- [Evidence policy](docs/EVIDENCE_POLICY.md) — what different types of observation do and do not establish.
- [Integration plan](docs/INTEGRATION_PLAN.md) — safe order for incorporating the remaining research work.
- [Historical pretrained investigations](investigations/pretrained_llms/README.md) — related earlier work; **not automatically an Order-to-Role replication**.

Every paper links to its own claims, controls, failure cases and experiment locations. Shared software is not shared experimental evidence.

*Navigation revision: 27 November 2026. Research material and conclusions remain subject to the versions and evidence gates in their original protocols.*
