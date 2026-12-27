# Paper I: literature check and positioning (22 Dec 2026)

Checked against paper indexes (arXiv / PubMed records). ✔ = title, authors and year confirmed.
Venues marked *(check venue)* were not confirmed by the index and must be checked in the published version.

## 1. The references already in the draft

| Draft reference | Status | Note |
|---|---|---|
| McCoy, Min & Linzen (2020), BERTs of a feather… | ✔ arXiv:1911.02969 | 100 fine-tuned BERTs; subject–object swap accuracy ranges 0–66%. Very close to our "who did what to whom" across seeds: cite prominently. |
| Sellam et al. (2022), The MultiBERTs | ✔ arXiv:2106.16163 (ICLR 2022) | Fine as is. |
| Feng & Steinhardt (2024), How do LMs bind entities in context? | ✔ arXiv:2310.17191 (ICLR 2024) | Binding in *pretrained* LMs; ours is *how binding is acquired*. |
| Power et al. (2022), Grokking | ✔ arXiv:2201.02177 | Keep, but our plateau is not grokking (see §3). |
| Fodor & Pylyshyn (1988); Hummel & Holyoak (1997) | not in the index (books/journals) | Standard; check pages. |
| Gertner, Fisher & Eisengart (2006), Psych. Science | ✔ pmid:16913951 | **Careful:** this paper shows 21-month-olds *already* use word order abstractly. It does **not** support "children map participants to events before assigning roles". |
| Naigles (1990) | not checked | Syntactic bootstrapping of verb meaning; not the right support either. Suggest dropping. |

**Replace the acquisition analogy's citation** with **Gertner & Fisher (2012), "Predicted errors in children's
early sentence comprehension", Cognition** ✔ (pmcid:PMC3384741). The structure-mapping account says that toddlers
first use a *partial* sentence representation (the set of nouns that go with the verb) before full role
assignment, and predicts specific errors from that. That is the closest human analogue to our stage 2: the
participants of the event are found, but who-does-what is not yet assigned. Still frame it as an analogy only.

## 2. Papers to add (all ✔)

**Abrupt learning and plateaus in Transformers — the main novelty threat**
- **Gopalani & Hu (2025), "What happens during the loss plateau? Understanding abrupt learning in Transformers"**
  (arXiv:2506.13688). During plateaus, shallow Transformers have an interpretable *partial solution* plus a
  *repetition bias* in outputs and collapsed hidden states; attention is the bottleneck. **This is the closest
  prior work.** Our plateau (event chosen; same participant for both roles) looks like a linguistic instance of
  exactly this: partial solution + degenerate repeated answer. We must cite it and say what we add (§3).
- Gopalani, Lubana & Hu (2024), "Abrupt learning in Transformers: a case study on matrix completion"
  (arXiv:2410.22244). Copying before the drop.
- Hoffmann et al. (2024), "Eureka-moments in Transformers: multi-step tasks reveal softmax-induced optimization
  problems" (arXiv:2310.12956) *(check venue; ICML 2024 per our recollection)*. Multi-step tasks: the
  intermediate step is learned late and abruptly. Our task is two-step (find the event → assign the role).
- Naidu, Wang, Bergen & Paturi (2025), "Quiet feature learning in algorithmic tasks" (arXiv:2505.03997). Probes
  find intermediate features learned *before* the loss drops. Directly motivates our proposed probing analysis.
- Chen, Shwartz-Ziv, Cho, Leavitt & Saphra (2024), "Sudden drops in the loss: syntax acquisition, phase
  transitions, and simplicity bias in MLMs" (arXiv:2309.07311, ICLR 2024). Abrupt acquisition of syntactic
  attention structure in real MLM pretraining: the linguistic precedent.
- Singh, Moskovitz, Hill, Chan & Saxe (2024), "What needs to go right for an induction head?"
  (arXiv:2404.07129). Phase-change timing depends on data; subcircuits that must co-occur.

**Seeds, trajectories and timing**
- Hu, Chen, Saphra & Cho (2023), "Latent state models of training dynamics" (arXiv:2308.09543). HMM over
  multi-seed trajectories; "detour" states that slow convergence. Our plateau is a detour-like state every run
  visits; we add the hazard view of *when* runs leave it.
- Choshen, Hacohen, Weinshall & Abend (2022), "The grammar-learning trajectories of neural language models"
  (arXiv:2109.06096, ACL 2022). Different seeds/architectures learn phenomena in the same order despite
  different end performance. Same message as ours at the level of stages.

**Developmental framing (CMCL audience)**
- Saxe, McClelland & Ganguli (2019), "A mathematical theory of semantic development in deep neural networks"
  (arXiv:1810.10531, PNAS). Stage-like transitions with plateaus in deep linear networks: the classic account
  of plateaus as development.
- Evanson, Lakretz & King (2023), "Language acquisition: do children and language models follow similar
  learning stages?" (arXiv:2306.03586, Findings of ACL 2023). 48 GPT-2s from scratch; systematic order of
  skills, partly shared with children.
- Chang, Dell & Bock (2006), "Becoming syntactic", Psychological Review *(not checked in the index; standard)*.
  A connectionist model of learning role assignment: the CMCL lineage for our task.

**Thematic roles in LMs (link to Paper II)**
- Denning, Guo, Snefjella & Blank (2025/2026), "Do (large) language models know who did what to whom?"
  (arXiv:2504.16884; Open Mind 2026). Role information weak in hidden states, present in some attention heads.

## 3. What is new here (the positioning)

Abrupt learning after a plateau, with a partial solution during the plateau, is documented (Gopalani & Hu 2025;
Hoffmann et al. 2024). Three things are not:

1. **The stages are linguistically interpretable and match a developmental distinction.** The partial solution
   is *event selection* (which event the question is about) and the degenerate output is *the same participant
   for both roles*. Role binding is the step that comes last. This is a dissociation between finding an event's
   participants and assigning their roles, in the spirit of the structure-mapping account (Gertner & Fisher 2012).
2. **The unit of analysis is the population of runs, not one run.** 80 models in two cohorts, one crossing
   initialisation × data order. Every run visits the same plateau; what varies is *when* it leaves.
3. **"Failures" are treated as censored observations.** A survival analysis shows a roughly constant escape rate
   per update, no detectable permanently-stuck subgroup, and gives a falsifiable prediction for continued
   training. Seed studies in NLP (McCoy et al. 2020; Sellam et al. 2022) usually report end-of-training outcomes;
   we show that an end-of-training split can be an artefact of the stopping point.

### Draft related-work paragraph (≈150 words, for §5 or a short §2)

> **Abrupt learning.** Transformers trained on algorithmic tasks often sit on a loss plateau and then improve
> suddenly (Power et al., 2022; Hoffmann et al., 2024; Gopalani et al., 2024). During such plateaus models can
> hold a partial solution while producing degenerate, repetitive outputs (Gopalani & Hu, 2025), and features
> that do not yet lower the loss can already be decoded (Naidu et al., 2025); in masked LMs, syntactic attention
> structure appears in a similar abrupt window (Chen et al., 2024). Multi-seed studies show that runs share an
> order of acquisition but differ in timing and outcome (Choshen et al., 2022; Hu et al., 2023; McCoy et al.,
> 2020). We add a linguistic case in which the partial solution and the degenerate output have a direct
> interpretation (the event is found; the roles are not assigned), and we analyse plateau exit across 80 runs as
> a time-to-event process, treating runs that have not exited as censored rather than failed.

## 4. Things to keep honest in the text
- Do not call the plateau "grokking": there is no memorise-then-generalise gap on the training set here.
- "Representation collapse" (Gopalani & Hu) is an internal claim; we only have behaviour unless the probing
  analysis is run.
- The survival analysis is exploratory (not pre-registered); say so.

## Added 26 Dec 2026 (draft_v4; titles and authors from the arXiv records)

| Reference | Status | Used for |
|---|---|---|
| Chan, L. S., Zhang, X., Shang, Y., Zhang, G., & Yang, E. (2026). Tunneling the loss landscape: Bypassing memorization with Monte Carlo parameter swapping. arXiv:2608.01833 | ✔ | Closest method: replicas of grokking runs under parameter noise; readout = weight correlation (§1, §9) |
| Howe, G. L. (2026). Capability emergence can be forecast: Per-seed, in advance, with calibrated intervals, certified false alarms, and a blind pre-registered gate. arXiv:2609.19000 | ✔ | Forecast of induction timing from the previous-token head; seeds vary init and data together (§9) |
| Khanh, T. X., Hoa, T. Q., Trung, L. D., & Duc, P. T. (2026). First-passage prediction of grokking delay: A calibrated law under AdamW with causal validation. arXiv:2605.18845 | ✔ | Weight-norm check (§8). Open: v3 also credited "Khanh et al." for the spectral-entropy signal; find the right source |
| Kotte, V. (2026). Order, exposure, or support? Disentangling curriculum effects on grokking. arXiv:2612.13412 | ✔ | Structured data order does change grokking: scope of our data claim (§9) |
| Sevetlidis, V., & Pavlidis, G. (2026). Training memory in deep neural networks: Mechanisms, evidence, and measurement gaps. arXiv:2601.21624 | ✔ | Branch-and-change-one-source protocol; our design is an instance (§9) |
| Frankle, J., Dziugaite, G. K., Roy, D. M., & Carbin, M. (2020). Linear mode connectivity and the lottery ticket hypothesis. ICML. arXiv:1912.05671 | ✔ (in POSITIONING.md) | Origin of forking during training (§1, §9) |
