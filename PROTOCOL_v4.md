# PROTOCOL v4: Experiment III (temporal link prediction and objective novelty)

Status: FROZEN on 2026-11-30, after the pilot and before the full extraction (git tag `protocol-v4-frozen`).
Every change after freezing is recorded as a numbered deviation at the end of this file.

## 1. Question

Can a knowledge graph built only from abstracts published up to a cutoff predict which pairs of concepts
in anaerobic digestion (AD) will be linked for the first time in the following period? Are the hypotheses of
Experiment II objectively novel with respect to the literature published after the model's knowledge cutoff?

## 2. Corpus and selection criteria

Source: OpenAlex, query `title_and_abstract.search:"anaerobic digestion"`, `has_abstract:true`; downloaded on
2026-11-30 with `kg_openalex_descarga.py` (28,024 works). File: `openalex_ad.jsonl`.

Selection (applied by `kg_conceptos.py`, in this order):

1. Language: English (`language = en`).
2. Abstract with at least 30 words.
3. Publication year present.
4. Research document types are kept: article, review, conference paper, conference abstract, dissertation,
   book chapter, book, report, preprint, and "other". Left out (they report no research or have no abstract of
   their own): erratum, retraction, editorial, paratext, peer review, book review, letter, dataset, data paper,
   software, software paper, standard, study registration, reference entry, supplementary materials.
5. Duplicates are merged when they share a DOI, the same normalized title, or a near-identical title (same
   first eight words, word-set Jaccard ≥ 0.9, years at most 2 apart). The merged work keeps the **earliest**
   publication date (the first time the idea became public, e.g. preprint or conference version before the
   journal article) and records the merged ids and types.
6. Reviews are kept and flagged (`is_review`: OpenAlex type `review`, or a review-like title). The main
   analysis uses all works; a sensitivity analysis repeats it without reviews, because reviews link concepts
   that are already established and may inflate "new" links.

## 3. Temporal periods (non-overlapping)

| Period | Years | Use |
|---|---|---|
| history | ≤ 2019 | historical graph |
| train | 2020–2022 | labels for training the link predictors (graph ≤ 2019 → new links in 2020–2022) |
| validation | 2023–2024 | model and threshold selection (graph ≤ 2022 → new links in 2023–2024) |
| test | 2025 – Nov 2026 | final evaluation, used once (graph ≤ 2024 → new links in 2025–2026) |

Rules:
- Every feature (degrees, neighbours, embeddings, frequencies, concept vocabulary) is computed **only** with
  works up to the cutoff of that prediction step. Nothing from later periods enters any feature.
- A "new link" is a pair of concepts that both exist before the cutoff, never co-occur in an abstract up to
  the cutoff, and co-occur in at least one abstract of the target period (threshold ≥ 2 in a robustness check).
- The test window is about 23 months, shorter than the 3-year windows of train and validation; results are
  reported per year as well, and the recall for the test window is not compared directly with the others.
- The test window starts after the knowledge cutoff of the Gemini models used in Experiment II (early 2025),
  so it is also the window for the objective novelty of the Experiment II hypotheses (section 7).
- Works with a 2027 date (early online records) are assigned to test.

## 4. Concept extraction

Model: `google/gemini-2.5-flash-lite` through OpenRouter, temperature 0, JSON output, one call per abstract
(title + abstract). Calls that fail after 4 attempts are retried once in a second pass of the full run; abstracts
still without output are reported and left out. Prompt fixed in `kg_conceptos.py` (`PROMPT`); any change after freezing is a deviation.

Each abstract gives 5–20 concepts. Each concept has:
- `name`: normalized (English, lowercase, singular, 1–5 words, acronyms expanded when defined in the text);
- `category`: one of Feedstock, Pretreatment, Chemical composition, Operating condition, Microorganism,
  Mechanism, Inhibition, Additive, Outcome, Technology, or Other;
- `evidence`: a verbatim span (≤ 12 words) from the title or abstract.

Post-processing (deterministic): lowercase, punctuation removed, simple plural to singular; a name repeated
within the same abstract is kept once; at most 20 concepts per abstract are kept, in the order returned (the prompt
asks for at most 20; the pilot found up to 51); a concept whose
evidence is not found in the text (ignoring case and punctuation) is flagged `traced = false`; concepts in the
fixed generic list (`GENERIC`, e.g. "biogas", "methane production", "anaerobic digestion") are flagged
`generic = true`. Untraced and generic concepts are kept in the file but **excluded from the graph**.

Synonym merging (after the full extraction, before building graphs), in two deterministic steps:
1. Spelling variants: names that are identical once spaces and hyphens are removed are one concept (the pilot found
   e.g. "co-digestion" / "co digestion" / "codigestion", "upflow" / "up-flow anaerobic sludge blanket",
   "waste activated sludge" / "waste-activated sludge"). The displayed name is the most frequent form. This rule uses
   no information about links, so it is applied to all periods at once.
2. Abbreviations and true synonyms: a fixed list (e.g. "vfa" → "volatile fatty acid"), built from the history period
   only and written to `synonyms_v4.tsv` before any link prediction is run.

## 5. Pilot (before the full extraction)

300 abstracts, stratified: 75 per period; within each period, proportional to document type (largest-remainder
rounding, no minimum per type, so rare types are not over-represented); seed 20261130 (`pilot_sample.txt`). Extracted twice (run 1, run 2; separate caches) to measure
reproducibility at temperature 0.

Automatic checks (`pilot_report.json`) and acceptance thresholds:

| Check | Threshold to proceed |
|---|---|
| valid JSON (after up to 4 attempts) | ≥ 99 % |
| concepts per abstract | mean 5–20; < 5 % of abstracts below 5 |
| invalid category | < 1 % |
| "other" category | < 15 % |
| generic concepts | < 10 % |
| evidence traceable to the text | ≥ 95 % |
| reproducibility: mean Jaccard of concept names, run 1 vs run 2 | ≥ 0.80 |
| category agreement on shared concepts | ≥ 0.90 |
| projected cost of the full corpus | reported; full run only with `--max-usd` |

If a threshold fails, the prompt or the post-processing is changed once, the pilot is repeated with a new
seed, and both pilots are reported. The protocol is then frozen.

### Pilot result (2026-11-30, 300 abstracts x 2 runs, google/gemini-2.5-flash-lite, temperature 0)

| Check | Result | Threshold | |
|---|---|---|---|
| valid JSON | 99.7 % (2 of 600 calls failed after 4 attempts and failed again when repeated; 8 retries) | ≥ 99 % | pass |
| concepts per abstract | mean 15.1 after the cap of 20 (15.6 before); 0.3 % below 5; 8 % of abstracts returned more than 20 (maximum 51) | mean 5–20, < 5 % below 5 | pass |
| invalid category | 0 % | < 1 % | pass |
| "other" category | 11.0 % (516 of 4,694) | < 15 % | pass |
| generic concepts | 7.9 % | < 10 % | pass |
| evidence traceable | 99.1 % | ≥ 95 % | pass |
| reproducibility, mean Jaccard run 1 vs run 2 | 1.00 (identical output in all 300) | ≥ 0.80 | pass |
| category agreement on shared concepts | 1.00 | ≥ 0.90 | pass |
| tokens per abstract | 531 prompt + 613 completion | – | – |
| real cost | 0.000298 $ per abstract; pilot 0.181 $; projected full corpus 7.31 $ | reported | – |

All thresholds passed with the first prompt; the prompt is unchanged. Two deterministic post-processing rules were
added after seeing the pilot, before freezing (section 4): the cap of 20 concepts and the spelling-variant merge.
A reproducibility of 1.00 shows that the extraction is deterministic at temperature 0 with this provider; it says
nothing about whether the concepts are correct, which the traceability check addresses.

## 6. Graphs and link prediction (step III.4)

For each cutoff (2019, 2022, 2024) a co-occurrence graph of concepts (nodes: concepts appearing in ≥ 2 works
up to the cutoff; edges: co-occurrence in an abstract, weighted by number of works). Candidates: unconnected
pairs of existing nodes. Predictors: common neighbours, Adamic–Adar, preferential attachment, node2vec
embeddings, and a supervised model (gradient boosting on these features, trained on the train step, tuned on
validation). Metrics: AUC-ROC, average precision, precision@k and recall@k (k = 100, 1000), reported for all
works and without reviews, and by concept category pair.

## 7. Objective novelty of the Experiment II hypotheses (step III.5)

Each hypothesis is mapped to concept pairs with the same extraction rules. A pair is "known" if it co-occurs
in any work up to 2024, "confirmed later" if it first co-occurs in 2025–2026, and "unseen" otherwise. Reported
per configuration of Experiment II, with the link-prediction score of each pair from the 2024 graph.

## 8. Costs

Every paid step starts with `--dry-run` (price read from the OpenRouter model list) and the full extraction
runs with a spending limit (`--max-usd`). Real costs are recorded in this file.

| Step | Date | Cost |
|---|---|---|
| OpenAlex download (28,024 works) | 2026-11-30 | 0 $ |
| Concept extraction pilot (600 calls, plus the repeat of the 2 failed calls) | 2026-11-30 | 0.184 $ |
| Full concept extraction (24,482 abstracts; the 300 pilot abstracts reused from the cache; stopped once when the OpenRouter credit ran out, resumed from the cache) | 2026-12-01 | 7.43 $ |

## Clarifications written after the extraction and before any link prediction (2026-12-01)

1. Extraction outcome: 24,482 abstracts processed; 95 (0.4 %) have no concepts because their calls failed after 4
   attempts in both passes (invalid or truncated JSON); they are left out of the graphs, as section 4 states.
2. Synonym list (section 4, step 2): `synonyms_v4.tsv`, 50 standard abbreviations of the field (e.g. vfa, cod, olr,
   hrt, uasb, diet), written from domain conventions before any graph was built; names mapped to a generic concept
   (e.g. "ch4" to "methane") are then dropped as generic.
3. Evaluation set (section 6): all positive pairs plus a uniform random sample of 2,000,000 negative pairs
   (unconnected up to the cutoff and with no co-occurrence in the target period); each sampled negative is weighted by
   (all negatives / sampled negatives), so average precision, precision@k and recall@k estimate the values over every
   unconnected pair; AUC-ROC does not depend on the weighting. Ties in a score are broken at random with a fixed seed.
   Because one sampled negative stands for a few hundred real ones, precision@100 is coarse; precision@1000 and
   @10000 are reported as well. Pairs with 0 < count < t in the target period are left out of both classes when t = 2.
4. Embeddings: node2vec with p = q = 1 (DeepWalk): 10 walks of length 40 per node, skip-gram, 64 dimensions, window 5,
   2 epochs, one worker and a fixed seed (gensim), so the result is reproducible; the score is the cosine similarity.
5. Gradient boosting: features = common neighbours, Adamic-Adar, Jaccard, preferential attachment (log), min/max
   degree, min/max log frequency, min/max share of works in the last 3 years before the cutoff, embedding cosine,
   same majority category. Trained on the train step (all positives, negatives subsampled to 20 per positive);
   hyperparameters (learning rate 0.05 or 0.1, depth 3 or 6, 300 iterations) chosen by average precision on the
   validation step; refitted with those hyperparameters on train + validation and applied once to the test step.
6. Additional test-step outputs: recall and AUC by year of first co-occurrence (2025, 2026), and AUC by category pair
   for the 10 most frequent category pairs among positives.

## Clarification 7: analysis plan for section 7

Written 2026-12-01, after the link-prediction results and before any extraction from the Experiment II hypotheses.

- Input: the "hypothesis" statement of every hypothesis of Experiment II (`agentes_v5/hypotheses.jsonl`, 10
  configurations, and `agentes_llama/hypotheses.jsonl`, 3 configurations); the rationale is not used.
- Concepts: same prompt, model (google/gemini-2.5-flash-lite), temperature and post-processing as the abstracts
  (traced evidence, valid category, `synonyms_v4.tsv`, generic concepts dropped, spelling variants merged).
- Each pair of concepts of a hypothesis is classified against the 24,482 abstracts: known (co-occur in a work up to
  2024); confirmed (both concepts appear up to 2024, never together up to 2024, together for the first time in
  2025-2026); open (both appear up to 2024, never together up to November 2026); new concept (at least one concept
  absent up to 2024; reported, left out of the shares).
- Hypothesis level: novel combination = at least one confirmed or open pair; with a confirmed pair = at least one
  confirmed pair. Shares per configuration with 95 % intervals by bootstrap over questions.
- Contrasts (paired bootstrap over questions, two-sided, Holm within each of the two hypothesis-level measures):
  graph_agent_full - agent_full_nograph (primary pair of protocol v2), llama_graph_agent_full -
  llama_agent_full_nograph, graph_agent - agent_nograph, graph - llm, graph_concrete - llm_concrete, rag - llm,
  dense_rag - rag.
- Secondary: share of pairs whose first co-occurrence falls after the generator's knowledge cutoff (Gemini 2025,
  Llama 3.3 2024); Adamic-Adar percentile of non-known pairs in the 2024 graph; Spearman correlation between the
  judges' novelty score (mean of the three judges) and the objective measures, with bootstrap intervals over questions.
- Leakage check reported before the results: publication years of the broad-graph abstracts used by the graph
  configurations; if any is from 2025 or later, the confirmed shares of those configurations are flagged.
- Interpretation: a confirmed pair shows that the combination was later studied, not that the hypothesis is correct;
  an open pair may be novel or may be uninteresting; the shares describe novelty, not quality.

## Deviations

(none yet)
