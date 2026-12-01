# Third-party data in this folder

## `ud_en_natural.json`: natural English sentences from Universal Dependencies

This file holds 188 sentences, with tokens, argument spans and verb forms, used by `ud_stimuli.py` for the natural-sentence transfer test (OTR-09 `--stimuli ud-en`, development only). Each record names its source treebank, file and `sent_id`, which serves as the attribution for that sentence. The selection procedure is described in the file header. It was built by `scripts/ud_extract_natural.py` from the treebanks' master branches, downloaded 21 November 2026.

| Source | Sentences | Licence |
|:--|--:|:--|
| [UD_English-EWT](https://github.com/UniversalDependencies/UD_English-EWT) | 89 | CC BY-SA 4.0 |
| [UD_English-GUM](https://github.com/UniversalDependencies/UD_English-GUM) | 99 | CC BY-NC-SA 4.0 (repository licence). Some GUM genres carry their own source licences; the used sentences include `whow` (wikiHow, CC BY-NC-SA) and `fiction` (CC BY-NC-SA) |

**Terms.** Sentences from this file may be redistributed only with their attribution (treebank and `sent_id`) and under the same licence. Reuse of the GUM sentences is limited to non-commercial purposes. This notice covers the third-party sentences only. The rest of the repository does not yet declare a licence.

The OTR-09 UD result files in `results/` (`otr09_*_dev_ud-en_*.json`) contain no sentence text, only aggregate repair values.

## Published separately: WIKI-ROLES

The WIKI-ROLES item set (English Wikipedia sentences, dump 20231101.en) is published as its own dataset on Hugging Face: [`Jovaz/wiki-roles`](https://huggingface.co/datasets/Jovaz/wiki-roles), under CC BY-SA 4.0, the licence of the source text. Each item keeps its article title and ID for attribution. The dataset card describes how it was built, the manual validation and the known limitations.

The released file (v0.2, 7,923 items) is the item set the OTR-09 runs used: `wiki_roles_v2_en.jsonl` after `load_records()` drops the 222 sentences cut after an initial (loader 0.2.1), with an `id` field added. Loaded with `wiki_roles.load_records()`, it gives byte-identical experiment items, with real and with neutral names.

The sentence text stays out of this repository. The set can be rebuilt with `scripts/wiki_download.sh` and `scripts/wiki_extract_roles.py`. The earlier v0.1 set was superseded and is not released.
