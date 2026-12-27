<div align="center">
  <img src="assets/model-linguistics-banner.svg" alt="Model Linguistics — experience, computation and generalization" width="100%">
  <h3>How do Transformers learn, represent and use linguistic relationships?</h3>
</div>

Model Linguistics is a research programme investigating the internal computations that allow language models to understand relationships: **who did what to whom, how participants are bound to events, and how a question retrieves the right information to produce an answer.**

We approach this problem from two complementary directions: controlled training of Transformers to understand how relational abilities develop, and mechanistic investigation of pretrained language models to understand how those abilities are represented and used.

For example, *"Anna praised Ben"* and *"Ben was praised by Anna"* describe the same relationship despite different word order and grammatical subjects. We study how models learn that distinction, encode it across layers, and select the correct participant.

---

## Explore the research

| **01 · Research history** | **02 · Paper I** | **03 · Paper II** |
|:--|:--|:--|
| **[Historical Development](investigations/README.md)** | **[Memoryless Across Seeds, Mostly Set Within a Run](papers/learning-relations/README.md)** | **[Representing Roles, Retrieving Participants](papers/order-to-role/README.md)** |
| How the original investigation evolved: experiments, discoveries, failed hypotheses and the emergence of the two paper directions. | Why identically configured Transformers leave a learning plateau at different times, and whether that delay is luck or set by the state of each run: fork tests on role binding and induction.<br><br>*Copies of one stuck run escape together (rank-ICC 0.85 and 0.99) · every rule stated in advance, failures reported* | How language models carry who did what on the names, and how a question can still retrieve the wrong participant: order, subject and agent, across layers, heads, languages and natural text.<br><br>*Seven models · claims confirmed on held-out name pairs (core 37/38, 70B 16/16, full-sentence 5/5) · WIKI-ROLES dataset released* |
| Research archive and chronology | Learning dynamics, fork tests and interventions | Mechanistic interpretability and multilingual transfer |

---

The two papers share a scientific motivation, but have distinct experiments, hypotheses and evaluation protocols. Their evidence is kept separate. The historical record preserves the work that led to both, including negative and inconclusive findings.

## Supporting resources

| [Scientific supplementary materials](supplementary/README.md) | [Research communications](communications/README.md) | [Dataset: WIKI-ROLES](https://huggingface.co/datasets/Jovaz/wiki-roles) |
|:--|:--|:--|
| Extended analyses, additional figures, controls and supporting evidence, indexed separately for each paper. | Approved presentations, posters, talks and research updates from across Model Linguistics. | 7,923 Wikipedia sentences labelled with who did what to whom, active and passive. Released with Paper II on Hugging Face (CC BY-SA 4.0). |

*Active research programme · Working manuscripts · Reproducible experiments and frozen evaluation protocols*
