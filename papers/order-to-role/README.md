[← Model Linguistics](../../README.md) · [Research history](../../investigations/README.md) · [Paper I](../learning-relations/README.md) · [Dataset: WIKI-ROLES](https://huggingface.co/datasets/Jovaz/wiki-roles)

# Paper II · Representing Roles, Retrieving Participants

### Order, subject and agent in large language models

**Status, 7 December 2026.** The manuscript is drafted for ARR (January 2027). Eight claims were frozen on 26 November and tested once on held-out name pairs:

| Block | Checks passed |
|:--|:--|
| Five core models, English | **37 of 38** |
| Broader English set | **15 of 15** |
| Spanish | **29 of 30** |
| Galician | **30 of 30** |
| 70B addendum, frozen separately | **16 of 16** and **6 of 6** |
| Full-sentence predictions, frozen separately | **5 of 5**, under the frozen scoring |

## The puzzle

Give an instruction-tuned model the sentence *Daniel watched Frank*, ask *Who was someone watched by?* and tell it to reply with one name. Many models answer **Frank**. Ask *Who was the watching done by?* and the same models answer **Daniel**. Ask for a full sentence instead of a name, and most of them reply *Frank was watched by Daniel*.

The question comes after the sentence, so the model's hidden states for *Daniel* and *Frank* are the same under both questions. Whatever goes wrong happens once the question is processed. This paper asks what the names carry, and how a question can retrieve the wrong participant from it.

<p align="center"><img src="results/figures/fig1b_failing_question_test0.svg" alt="Accuracy on the working question and the failing question for seven models on held-out name pairs: all near ceiling on the working question, lower on the failing one, from .83 in Granite to .13 in phi-4." width="85%"></p>

## The design

In ordinary English the agent usually comes first and is usually the subject, so a correct answer could rest on any of the three. Four constructions pull them apart:

| Construction | Example | First name | Subject | Agent |
|:--|:--|:--|:--|:--|
| Active | Leon praised Mira. | Leon | Leon | **Leon** |
| Passive | Mira was praised by Leon. | Mira | Mira | **Leon** |
| Object cleft | It was Mira that Leon praised. | Mira | Leon | **Leon** |
| By-cleft | It was by Leon that Mira was praised. | Leon | Mira | **Leon** |

Each sentence also occurs with the roles reversed, so across the four constructions and both names every combination of first mention, subjecthood and agenthood occurs exactly once. We copy a name's hidden state from one sentence into another and measure how the answer moves. Then we use the failing question to trace where retrieval goes wrong.

## What we found

**1. Names carry role information that changes the answer.** In all seven models, a transplanted name state moves the answer more according to its thematic role than its grammatical function (C2). The information sits at names whose role the preceding words have already settled. In exploratory analyses, much of the effect runs along a single direction, with the largest intervention effects in passives and clefts. In actives the agent and patient differ mainly in order. → [Results §2](RESULTS.md#2-the-names-carry-their-thematic-role)

<p align="center"><img src="results/figures/fig13_otr18_compass_Gemma.svg" alt="Arrows from the origin showing where the agent sits relative to the patient along a role direction and an order direction, one colour per construction, at five depths. Active arrows point up (order); passive and object-cleft arrows point down and right (role); by-cleft arrows point up and right." width="48%"></p>

*Where the agent sits relative to the patient of the same sentences (Gemma; exploratory, development data). Seven-model version: [fig13_otr18_compass_all](results/figures/fig13_otr18_compass_all.svg).*

**2. A question can retrieve the wrong participant.** *Who was someone V-ed by?* leads models to name the patient (C1). The drop appears on templates, new verbs and names, in Spanish and Galician, and under six prompt formats. On wrongly answered items, the influence of role on the answer weakens in all seven models and reverses in five (C3). Asked for a full sentence, many models state the relation correctly, and all five frozen predictions about which models would gain held under the frozen scoring. Full sentences are not a uniform rescue, though: the gain depends on the model and on how answers are scored.

<p align="center"><img src="results/figures/fig14_fullsentence.svg" alt="One name versus full sentence under the failing question, seven models. phi-4, Qwen3.8, Gemma and Qwen2.5 rise; OLMo and Granite do not under the frozen scorer; Llama's replies are scored ambiguous." width="85%"></p>

In an exploratory battery with three participants and *to*, *for* and *from*, stranded prepositions cause no trouble. Passive questions asking for the *by*-phrase participant fail in all seven models, so the failure is not one wording.

<p align="center"><img src="results/figures/fig15_sp_battery.svg" alt="Question-families battery: stranded to/for/from questions and the active agent question near ceiling in all seven models; passive by-phrase questions about active sentences lower in every model, from .50 in OLMo to .97 in Llama." width="85%"></p>

**3. Read-out shifts at a predictable, model-specific depth.** Swapping the whole question repairs the failing answer only up to a certain depth, after which patching the answer position takes over. That handover depth varies from 41% to 84% of the network, yet on held-out name pairs it falls exactly on the frozen layer in all seven models (C4). The state of *by* in the question contributes to the error in every model (C6, C8). → [Layers](LAYERS.md)

<p align="center"><img src="results/figures/fig4b_layer_order.svg" alt="Per model, the depth at which the role effect peaks, the by effect peaks and the handover occurs." width="80%"></p>

**4. Part of the retrieval runs through a small set of heads.** Patching about 20 attention heads at the answer position recovers .39–.80 of the gap between the two questions' logit margins on held-out name pairs, against at most .05 for random heads from the same layers (C5). On items that initially prefer the wrong name, the heads switch the next-token preference to the correct name on 82–100% of items, against 1–10% for random heads. The same English-chosen heads also repair new verbs and names, Spanish, Galician and natural sentences. This is a candidate account of the computation, not a complete circuit. → [Interventions](INTERVENTIONS.md), [Generality](TRANSFER.md)

<p align="center"><img src="results/figures/fig8_head_repair.svg" alt="Repair of the failing answer by the frozen top-20 heads versus 20 random heads, per model." width="80%"></p>

Claims C1–C8: [definitions](../../docs/order_to_role/FREEZE.md), [summary](EVIDENCE.md#1-confirmatory-results-test-set-0).

## Confirmed on held-out name pairs

<p align="center"><img src="results/figures/fig7_heldout_forest.svg" alt="One panel per frozen claim: estimate and 95% interval for each of seven models against a dashed pass threshold. All intervals clear it except phi-4 on C5, marked as a control failure." width="100%"></p>

| Model | Failing / working question | Role coefficient [95% CI] (layer) | Frozen vs random heads (C5) | English | BX | Spanish | Galician |
|:--|:--|:--|:--|:--|:--|:--|:--|
| Gemma 4 31B | .72 / 1.00 | 1.42 [1.27, 1.57] (L28) | .80 vs .05 | 8/8 | 3/3 | 5/6 | 6/6 |
| Qwen3.8 27B | .51 / .98 | 0.62 [0.58, 0.67] (L29) | .39 vs .02 | 8/8 | 3/3 | 6/6 | 6/6 |
| phi-4 14B | .13 / .90 | 0.45 [0.40, 0.50] (L15) | .72 vs .01 \* | 6/7 | 3/3 | 6/6 | 6/6 |
| OLMo 3.1 32B | .64 / 1.00 | 0.49 [0.45, 0.54] (L18) | .39 vs .00 | 7/7 | 3/3 | 6/6 | 6/6 |
| Granite 4.2 30B | .83 / .99 | 0.60 [0.54, 0.66] (L37) | .55 vs .01 | 8/8 | 3/3 | 6/6 | 6/6 |
| *70B addendum, frozen separately* | | | | | | | |
| Llama 3.3 70B | .69 / 1.00 | 1.56 [1.43, 1.70] (L34) | .49 vs .02 | 8/8 | 3/3 | – | – |
| Qwen2.5 72B | .72 / 1.00 | 1.93 [1.81, 2.04] (L48) | .42 vs .04 | 8/8 | 3/3 | – | – |

Test set 0 only; counts are claims passed of claims made (C7 is not claimed for phi-4 or OLMo). **Held-out:** claims, layers, heads and pass rules were committed before test set 0 was opened ([`f6ea0e1`](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/commit/f6ea0e1), [`3811d7c`](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/commit/3811d7c), [`b44987b`](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/commit/b44987b)). The test families reuse the same 24 names in new pairings. The 70B models are a separate addendum, not merged into the core 37/38, and the full-sentence predictions were frozen separately ([FREEZE_FULLSENTENCE.md](../../docs/order_to_role/FREEZE_FULLSENTENCE.md)). Two checks fail and are kept: \*phi-4 C5, whose control also repairs (.26 against a .10 limit; the frozen heads repair .72), and Gemma Spanish C3 (CI [−0.01, 0.23]). → [Evidence ledger §1](EVIDENCE.md#1-confirmatory-results-test-set-0), [notes on the failures](EVIDENCE.md#notes-on-the-confirmatory-results)

**Confirmatory and exploratory work are kept apart.** Everything above marked C1–C8, and the full-sentence predictions, was frozen before testing. The following are later analyses of development data and are labelled exploratory everywhere:

- the single role direction and the compass (OTR-17, OTR-18);
- the slot audit;
- the question-families battery, whose predictions were written before its runs ([SP_BATTERY_PREDICTIONS.md](../../docs/order_to_role/SP_BATTERY_PREDICTIONS.md)).

> **Dataset · WIKI-ROLES.** We release 7,923 natural English Wikipedia sentences in which one named person acts on another, each labelled with agent, patient, verb and voice (5,887 active, 2,036 passive). It is the natural-text validation set used here (no held-out split). In a random hand-checked sample, agent and patient were correct in 191 of 191 released items.
>
> **Get it:** [huggingface.co/datasets/Jovaz/wiki-roles](https://huggingface.co/datasets/Jovaz/wiki-roles) · CC BY-SA 4.0 · `load_dataset("Jovaz/wiki-roles", split="test")` · [how it is used](TRANSFER.md) · [rerunning on it](REPRODUCE.md#wiki-roles)

## Read the evidence

| | Page | What it covers |
|:--|:--|:--|
| 1 | **[Results](RESULTS.md)** | The findings in order, with figures and tables (development and confirmatory kept apart) |
| 2 | [Methods](METHODS.md) | Linguistic design, stimulus sets, models, prompting, scoring, interventions, splits and freeze |
| 3 | [Layers and mechanism](LAYERS.md) | Role code across depth, question-to-answer handover, the "by" token, cross-model layer order |
| 4 | [Answers and interventions](INTERVENTIONS.md) | Answer generation, the scoring artefact, prompt formats, head repair, knockout, steering and controls |
| 5 | [Generality](TRANSFER.md) | New constructions, Spanish, Galician, natural sentences, real vs neutral names, 70B models |
| 6 | [Evidence ledger](EVIDENCE.md) | Confirmatory scorecards; exploratory, failed, inconclusive and ongoing work; corrections |
| 7 | [How it developed](DEVELOPMENT.md) | From the first behavioural test to the frozen evaluation, including dead ends |
| 8 | [Experiment map](EXPERIMENTS.md) | The OTR experiments, the stimulus generators and the question-families battery |
| 9 | [Manuscript map](PAPER_MAP.md) | Section and figure plan of the working manuscript |
| 10 | [Reproduce](REPRODUCE.md) | Rebuilding every table and figure, and re-scoring the frozen evaluation |
| 11 | [Integration](INTEGRATION.md) | Where the code, results and dataset live, and how they were consolidated on `main` |
| 12 | **[Supplementary materials](supplementary/README.md)** | Full test0 statistics, linguistic controls, extended layer and head analyses, model cards, multilingual evidence, method details, historical packages |

## Models and scope

Five instruction-tuned open models (14–32B) passed an inclusion gate fixed on development data: **Gemma 4 31B-it, Qwen3.8-27B, phi-4, OLMo-3.1-32B-Instruct, Granite-4.2-30B**. Llama-3.3-70B-Instruct and Qwen2.5-72B-Instruct form a separately frozen block ([FREEZE_70B.md](../../docs/order_to_role/FREEZE_70B.md)). All figures on this page include both 70B models; they were not run in Spanish or Galician. One page per model: [Gemma](results/figures/per_model/gemma.svg) · [Qwen3.8](results/figures/per_model/qwen3.8.svg) · [phi-4](results/figures/per_model/phi-4.svg) · [OLMo](results/figures/per_model/olmo.svg) · [Granite](results/figures/per_model/granite.svg) · [Llama 70B](results/figures/per_model/llama_70b.svg) · [Qwen2.5 72B](results/figures/per_model/qwen2.5_72b.svg). WIKI-ROLES and the Universal Dependencies sentences are validation sets with no held-out split. Earlier [pretrained-model experiments](../../investigations/pretrained_llms/README.md) motivated the study but are not part of its evidence.

## Where things live

All numbers are rebuilt by [`analysis/build_results.py`](analysis/build_results.py) and the scripts listed in [Reproduce](REPRODUCE.md); the input files are checksummed in [`results/MANIFEST.json`](results/MANIFEST.json). The newer analyses have their own scripts: [`fig_otr17_role_direction.py`](analysis/fig_otr17_role_direction.py), [`fig_otr18_compass.py`](analysis/fig_otr18_compass.py), [`fullsentence_addendum.py`](analysis/fullsentence_addendum.py), [`sp_battery.py`](analysis/sp_battery.py) and [`fig_frontpage.py`](analysis/fig_frontpage.py). Code, frozen protocols and raw outputs are on `main`. WIKI-ROLES is on [Hugging Face](https://huggingface.co/datasets/Jovaz/wiki-roles) (CC BY-SA 4.0).

*Paper II section revision: 7 December 2026.*
