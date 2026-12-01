[← Order-to-Role](README.md) · [Results](RESULTS.md) · [Layers](LAYERS.md)

# Generality: models, constructions, languages and natural text

The question here is not whether a new search can find an influential component on every dataset. It is whether **the components identified on controlled English templates keep their causal effect elsewhere, unchanged**. For each model, its 20 heads were frozen on the core English development set and then applied as they are.

## 1. Evidence status of each material

| Material | What it tests | Status |
|:--|:--|:--|
| Core English | Decorrelated order, function and role | Development + **frozen test0** |
| BX transitive | New names, verbs, 18 constructions | Development + **frozen test0 replication** |
| BX ditransitive, psych | Other argument structures; experiencer vs subject | Development (exploratory) |
| Spanish | Another language, same name pairs | Development + **frozen test0 (primary)** |
| Galician | A lower-resource language | Development + **frozen test0 (secondary)** |
| Universal Dependencies (EWT/GUM) | Natural sentence contexts, names substituted | Validation (no test split) |
| WIKI-ROLES v0.2 | Natural Wikipedia sentences, real or neutral names | Validation (no test split) |
| Swedish | A Germanic language | **Excluded** until native-speaker check |
| Llama 3.3 70B, Qwen2.5 72B | Scale and new model families | Development (exploratory), separate freeze needed |

## 2. The same heads repair other materials

<p align="center"><img src="results/figures/fig5_head_transfer.svg" alt="Frozen top-20 head repair stays at each model's level across BX, Spanish, Galician, UD and Wikipedia; random heads stay near zero." width="100%"></p>

| Model | BX English | Spanish | Galician | UD | Wikipedia real | Wikipedia neutral | Overlap with fresh top-20 |
|:--|--:|--:|--:|--:|--:|--:|:--|
| Gemma 4 31B | .78 | .73 | .76 | .81 | .77 | .83 | 15–19 |
| phi-4 14B | .74 | .69 | .62 | .67 | .67 | .71 | 15–19 |
| Granite 4.2 30B | .50 | .59 | .62 | .52 | .42 | .46 | 13–16 |
| OLMo 3.1 32B | .35 | .44 | .39 | .39 | .37 | .45 | 14–17 |
| Qwen3.8 27B | .34 | .36 | .34 | .42 | .33 | .35 | 15–18 |

*Development data; random 20 heads from the same layers: −.15 to .11. Source: [`head_transfer_dev.csv`](results/tables/head_transfer_dev.csv), with item counts and per-set handover layers. Qwen3.8 on WIKI-ROLES v0.2 is now included (the earlier navigation page listed it as pending).*

**Confirmed on held-out names [test0]:** BX transitive (C5, all five models), Spanish and Galician (XL-C5 and XL-C5b, all ten model–language cells). Frozen-head repair on test0: Spanish .31–.71 and Galician .29–.74 above random heads.

## 3. The failure appears outside the templates

| Material | Gemma | Granite | Qwen3.8 | OLMo | phi-4 | Source |
|:--|--:|--:|--:|--:|--:|:--|
| BX transitive, failing (ordinary) | .86 (.99) | .85 (.90) | .61 (.90) | .41 (.88) | .13 (.90) | generation, computed |
| Spanish test0, failing (working) | .70 (1.00) | .41 (.91) | .68 (1.00) | .28 (.96) | .20 (1.00) | XL-C1 [test0] |
| Galician test0, failing (working) | .50 (1.00) | .57 (.95) | .55 (.95) | .44 (.97) | .48 (.98) | XL-C1 [test0] |
| UD actives, failing (working) | .50 (1.00) | .71 (.99) | .22 (1.00) | .15 (.99) | .41 (1.00) | first-token check, results log |
| Wikipedia actives, real / neutral names | .55 / .54 | .73 / .76 | .28 / .25 | .23 / .20 | .51 / .39 | first-token check, results log |

*UD and Wikipedia rows are transcribed from the [development results log](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/blob/9c437928f61351a72e8d7be4cac6d3a964844a7e/docs/order_to_role/state_2026-11-25/results_log.md). They use a first-token comparison inside the bare-name prompt, not generation scoring. The Qwen3.8 Wikipedia value is from v0.1. The working question stays at .96 or above on natural text.*

**The failure does not depend on a stranded preposition.** Spanish and Galician cannot strand a preposition, so their failing question fronts it: "¿Por quién fue elogiado alguien?" / "Por quen foi eloxiado alguén?" ("By whom was someone praised?"). It still fails selectively in all five models on held-out names (XL-C1, rows above), while the working question stays at .91 or above. This agrees with the English question battery, where fronting "by" with the placeholder reduces but does not remove the failure and naming the patient removes it ([Evidence §4](EVIDENCE.md#4-inconclusive-or-open)). The ingredient the three languages share is a passive agent question about an unnamed patient ("someone", "alguien", "alguén"), not the position of the preposition. The Romance questions are not exact translations of the English failing question, so the size of the drop is not compared across languages.

The ditransitive ("Who was someone given the book by?") and psych blocks fail under the stranded "by" too, on development data. Gemma drops from 1.00 to .56 on ditransitives and from .95 to .45 on psych verbs. In fear-class actives Gemma names the grammatical object, whatever its thematic role. This suggests the local "someone V-ed … by" chunk fetches the object.

## 4. Real versus neutral names

WIKI-ROLES ([dataset](https://huggingface.co/datasets/Jovaz/wiki-roles)) keeps the real names of each sentence and adds a copy with neutral replacement names. The two versions agree on accuracy (above), the handover layer (identical in Gemma, Granite and phi-4) and head repair (within .08). The effect therefore does not come from what the model knows about specific real people. This does not rule out that pretraining exposure to similar sentences contributes.

**Not only weak-agent verbs.** A quarter of WIKI-ROLES (1,990 of the 7,923 released items) uses verbs whose "agent" is not a prototypical one: *succeed, replace, join, meet, marry, follow, divorce, befriend*. On the prototypical agent–patient verbs alone, the frozen English top-20 heads still repair far more than 20 random heads from the same layers in every model (real names, development): Gemma .75 vs .05, phi-4 .63 vs .01, Granite .38 vs .01, OLMo .37 vs .01, Qwen3.8 .30 vs −.07; the difference is .36–.71 and every 95% interval excludes zero. The weak-agent verbs repair as much or more (.40–.81). Source: [`wiki_verb_split_dev.csv`](results/tables/wiki_verb_split_dev.csv), built by [`analysis/extra_tables.py`](analysis/extra_tables.py) with `--wiki-file` pointing at the [WIKI-ROLES download](https://huggingface.co/datasets/Jovaz/wiki-roles) from the per-item WIKI runs of 26–27 Nov. Each Wikipedia sentence is its own resampling unit, so these intervals are narrower than those over name-pair families.

## 5. Larger models

Llama 3.3 70B and Qwen2.5 72B were frozen separately ([FREEZE_70B.md](../../docs/order_to_role/FREEZE_70B.md)) and tested once on test0: **16 of 16** claims and **6 of 6** on the BX replication pass ([Results §8](RESULTS.md#8-larger-models), [Evidence §1](EVIDENCE.md#70b-addendum-separate-block-not-merged-into-the-core-3738)). Their transfer to Spanish, Galician, UD and WIKI-ROLES has not been run.

## 6. Limitations of the generality evidence

- **Natural-text sets have no held-out split.** They were used for validation after development, and the heads were not re-selected on them.
- **UD sentences have names substituted** for the original participants.
- **WIKI-ROLES labels come from automatic parsing and named-entity recognition.** A random sample of 200 items was checked by hand ([`wiki_check_sheet.py`](https://github.com/Joel-Vazquez-Lopez/llm-relational-mechanisms/blob/9c437928f61351a72e8d7be4cac6d3a964844a7e/scripts/wiki_check_sheet.py)); of the 191 in the released set, agent and patient were correct in 191 (author rater; an LLM second rater agreed on every role). The rest are not human-verified. Details are on the [dataset card](https://huggingface.co/datasets/Jovaz/wiki-roles).
- **Spanish and Galician were checked by one native speaker, who is an author.** Galician items use a widespread but non-normative prepositional accusative; Spanish phrasing is sometimes formal.
- **Grammatical function is also positive in Spanish and Galician**, so the clean English role-over-function separation does not carry over unchanged. XL-C2 tests role > 0 only.
- **A transferred head ranking is within one model.** Head identities are not shared across architectures.
