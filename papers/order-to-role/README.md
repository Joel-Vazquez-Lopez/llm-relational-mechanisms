[← Model Linguistics](../../README.md) · [Research history](../../investigations/README.md) · [Paper I](../learning-relations/README.md) · [Dataset: WIKI-ROLES](https://huggingface.co/datasets/Jovaz/wiki-roles)

# Paper II · Order-to-Role

### How pretrained language models store who did what to whom, and how a question reads it out

*Working title: "Thematic roles live on the names: how language models represent who did what" (provisional).*

**Status, 1 December 2026.** Eight claims were frozen on 26 November and tested once on held-out names. Five core models pass **37 of 38** checks in English, **15 of 15** on a broader English set, **29 of 30** in Spanish and **30 of 30** in Galician; a separately frozen 70B addendum passes **16 of 16** and **6 of 6**. Manuscript in preparation.

<p align="center"><img src="results/figures/fig0_schematic.svg" alt="Two runs on the sentence Daniel watched Frank: the working question is answered Daniel, the failing question Frank. Same role code on the names in both; the word by sets which role to fetch; about 20 heads read the names; patching repairs the failing run." width="90%"></p>

*Illustrative example: the sentence, and so the names' role information, is the same in both runs; only the question differs.*

## The question

*Leon praised Mira* and *Mira was praised by Leon* describe the same event. In the second, Leon is still the agent, but neither first nor the subject. Linguistic theory separates **word order**, **grammatical function** and **thematic role**. When a model answers "who did it?", which does it use, where is it stored, and how does the question reach it?

| Construction | Example | First name | Subject | Agent |
|:--|:--|:--|:--|:--|
| Active | Leon praised Mira. | Leon | Leon | **Leon** |
| Passive | Mira was praised by Leon. | Mira | Mira | **Leon** |
| Object cleft | It was Mira that Leon praised. | Mira | Leon | **Leon** |
| By-cleft | It was by Leon that Mira was praised. | Leon | Mira | **Leon** |

Across the four constructions the three properties are exactly uncorrelated.

## What we found

1. **Roles live on the names.** Moving a name's hidden state into another sentence shifts the answer according to that name's thematic role (C2), once the text before the name has determined the role: the effect is about zero on first-mentioned names and large on second-mentioned ones. It peaks mid-network (28–58% of depth in the five core models); grammatical function is near zero or negative. → [Results §2](RESULTS.md#2-the-names-carry-their-thematic-role)
2. **A question can fetch the wrong role from a correct store.** *"Who was someone V-ed by?"* makes models name the patient (C1), although the names' hidden states are identical to a working run. The failure enters at "by", and on wrong items the role read-out is reversed in five of seven models (C3). Yet in the five models where it is claimed, the model still names the agent when it continues "Someone was V-ed by" (C7). Naming the patient removes it, six prompt formats keep it, and Spanish and Galician fail without stranding. → [Results §5](RESULTS.md#5-stored-correctly-retrieved-wrongly), [question battery](EVIDENCE.md#4-inconclusive-or-open), [prompt formats](INTERVENTIONS.md#1-measuring-the-answer)
3. **About 20 attention heads carry the read-out, and they transfer.** On held-out names the frozen top-20 heads repair .39–.80 of the failing answer, random heads .05 or less (C5). The same English-chosen heads repair new verbs, Spanish, Galician, Universal Dependencies and Wikipedia sentences. This is a candidate computational account supported by interventions, not an established description; head identities are model-specific. → [Results §3–4](RESULTS.md#3-from-storage-to-answer-the-layer-pipeline), [Generality](TRANSFER.md)

Claims C1–C8: [definitions](../../docs/order_to_role/FREEZE.md), [summary](EVIDENCE.md#1-confirmatory-results-test-set-0).

## Confirmed on held-out names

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

Test set 0 only; counts are claims passed of claims made (C7 is not claimed for phi-4 or OLMo). **Held-out:** claims, layers, heads and pass rules were committed before test set 0 was opened ([`f6ea0e1`](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/commit/f6ea0e1), [`3811d7c`](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/commit/3811d7c), [`b44987b`](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/commit/b44987b)). The 70B models are a separate addendum, not merged into the core 37/38. Two checks fail and are kept: \*phi-4 C5, whose control also repairs (.26 against a .10 limit; the frozen heads repair .72), and Gemma Spanish C3 (CI [−0.01, 0.23]). → [Evidence ledger §1](EVIDENCE.md#1-confirmatory-results-test-set-0), [notes on the failures](EVIDENCE.md#notes-on-the-confirmatory-results)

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
| 8 | [Experiment map](EXPERIMENTS.md) | OTR-01 to OTR-16 and the stimulus generators |
| 9 | [Manuscript map](PAPER_MAP.md) | Section and figure plan of the working manuscript |
| 10 | [Reproduce](REPRODUCE.md) | Rebuilding every table and figure, and re-scoring the frozen evaluation |
| 11 | [Integration](INTEGRATION.md) | Where the code, results and dataset live, and how they were consolidated on `main` |
| 12 | **[Supplementary materials](supplementary/README.md)** | Full test0 statistics, linguistic controls, extended layer and head analyses, model cards, multilingual evidence, method details, historical packages |

## Models and scope

Five instruction-tuned open models (14–32B) passed an inclusion gate fixed on development data: **Gemma 4 31B-it, Qwen3.8-27B, phi-4, OLMo-3.1-32B-Instruct, Granite-4.2-30B**. Llama-3.3-70B-Instruct and Qwen2.5-72B-Instruct form a separately frozen block ([FREEZE_70B.md](../../docs/order_to_role/FREEZE_70B.md)). WIKI-ROLES and the Universal Dependencies sentences are validation sets with no held-out split. Earlier [pretrained-model experiments](../../investigations/pretrained_llms/README.md) motivated the study but are not part of its evidence.

## Where things live

All numbers are rebuilt by [`analysis/build_results.py`](analysis/build_results.py) and the scripts listed in [Reproduce](REPRODUCE.md); the input files are checksummed in [`results/MANIFEST.json`](results/MANIFEST.json). Code, frozen protocols and raw outputs are on `main`. WIKI-ROLES is on [Hugging Face](https://huggingface.co/datasets/Jovaz/wiki-roles) (CC BY-SA 4.0).

*Paper II section revision: 1 December 2026.*
