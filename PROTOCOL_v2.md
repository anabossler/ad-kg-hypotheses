# Confirmatory protocol v2

Frozen before any of the new configurations is run. Commit hash and date of this file: see the git history.
Everything below is fixed in advance. Any later deviation is listed in "Deviations" with its reason and date.

## 1. What is already known (exploratory, v1)

Seven configurations (llm, rag, graph, graph_concrete, llm_concrete, graph_agent, agent_nograph), Gemini 2.5 Flash,
20 questions x 5 runs, checked against the verified database. The evidence-unit analysis, the p < 0.1 rule for
correlation votes and the pooled "literature context vs none" contrast were defined after seeing these results
(release v1.0.0). They are reported as exploratory.

## 2. New configurations (confirmatory)

All new configurations use the same generator (google/gemini-2.5-flash), temperature 0.7, 20 questions, 5 runs per
question, the same claim extraction prompt and the same checker as v1. Code and prompts are frozen at this commit:
kg_agente_full.py (the three configurations), kg_abstracts_amplio.py and kg_construir.py --scope broad (broad graph).

| config | what changes |
|---|---|
| dense_rag | as rag, but passages are retrieved by embedding similarity: same 1,500-character passages, k = 6, at most 2 per article, 1,200 characters each, same prompt and instruction |
| graph_agent_full | GraphAgents-style pipeline (steps below) |
| agent_full_nograph | identical to graph_agent_full, with the same planner, evaluator, dense text retrieval, engineer prompt, corroborator and context budget, but no graph: no subgraph, no node matching, no traversal |

graph_agent_full, per question and run:
1. planner (1 call): up to 3 sub-questions;
2. evaluator (1 call): 3 to 6 design keywords (factors, substrates, mechanisms) and 1 to 3 metrics (outcomes);
3. dense retrieval of 1,500-character passages, each inside one 6,000-character chunk of the domain graph's
   extraction; queries: the question, each sub-question, and the keywords and metrics together; rankings merged
   round robin, at most 2 passages per article;
4. domain subgraph: the relations whose provenance is one of the chunks of the first 8 retrieved passages, signed
   relations first, then by number of documents; at most 3,000 characters;
5. node matching: each keyword and metric to its most similar node of the union of the domain and broad graphs
   (cosine >= 0.55; generic nodes excluded);
6. traversal between every pair of matched nodes (keyword-metric and keyword-keyword, one per pair of nodes): the 5
   shortest simple paths, the first 3 paths of a depth-first search with the strongest relations first, and one
   breadth-first path that stops at the first node whose cosine with the target keyword is >= 0.60. At most 4 steps
   (5 nodes), the 12 strongest relations of each node (strength = log(1 + number of documents) + 1 if the relation is
   signed), nodes with more than 250 relations only as endpoints. Paths are taken round robin across pairs, at most
   12, at most 4,200 characters; steps from the broad graph are marked;
7. engineer (1 call): same concrete-prediction instruction as llm_concrete;
8. corroborator (1 call): 2 dense-retrieved excerpts (1 per article) per draft hypothesis, same prompt as graph_agent;
9. claim extraction and checker as in v1.

The breadth-first strategy with a semantic stop replaces the GraphAgents version, in which the stopping node is
chosen by hand; here it is the target keyword, so no hand choice is needed.

Context budget: 12,000 characters of context for the engineer in both full configurations. In graph_agent_full the
subgraph and the paths take what they need within their caps and literature excerpts fill the rest; in
agent_full_nograph excerpts from the same ranking fill all of it. The last excerpt is cut to the budget, so both
prompts have the same context length (checked and reported per run: summary.json, "agents").

Planner and evaluator calls are shared by the two full configurations (same prompt and cache key), so in each run
both start from the same sub-questions and keywords and differ only in the graph.

Embeddings (sentence-transformers): sentence-transformers/multi-qa-MiniLM-L6-cos-v1 for passages and queries,
sentence-transformers/all-MiniLM-L6-v2 for keywords and node names.

Broad graph: OpenAlex abstracts (articles, up to 2024, most cited first, up to 300 per query) from 16 queries in five
areas next to anaerobic digestion: anaerobic microbiology and syntrophy, lignocellulose chemistry, thermochemical
conversion and char, fermentation and process engineering, waste and wastewater treatment. Works that mention
anaerobic digestion or biogas are left out, so that the broad graph adds knowledge rather than repeating the domain
graph. Left out before extraction: anything published in 2025 or later, the DOIs in heldout.txt and
corpus_exclude.txt, and every study of the verified database (by DOI and by normalized title). Extraction uses the
same model, schema, evidence check and node-merging rules as the domain graph; the prompt differs only in its first
line and in the scope rule (relations that could inform anaerobic digestion instead of relations about it).
The queries are fixed in kg_abstracts_amplio.py.

## 3. Primary contrast

graph_agent_full - agent_full_nograph in agreement with the data, counted on clear evidence units (section 4),
bootstrap over studies and questions (section 5), two-sided, alpha = 0.05.

The hypothesis is two-sided: the graph may help or hurt. A difference whose 95 % interval excludes zero is reported as
an effect of the graph within this architecture. An interval inside [-10, +10] points is reported as no effect larger
than 10 points; otherwise the result is reported as inconclusive.

## 4. Evidence units and levels

- Unit = study x variable x test x compared groups. The predicted direction is no longer part of the unit; a unit
  that receives claims in both directions counts once per configuration, with the majority direction of that
  configuration's claims (ties dropped and counted).
- A correlation vote counts only if its Spearman p < 0.1 (as in v1, now fixed in advance).
- Evidence level, from the checker's existing field "level":
  - direct: same substrate (level "substrate");
  - indirect: same substrate class (level "class:...");
  - general: the whole database (level "all").
- Primary analysis: direct + indirect. Level "all" is reported separately and never counts as direct support of a
  hypothesis about a specific substrate. Direct-only is reported as a sensitivity analysis.
- Verdict shares (supported, contradicted, mixed, no effect, no data, not testable) are also reported over all
  generated claims, not only over the decided ones.

## 5. Statistics

- Bootstrap: 10,000 resamples, studies and questions resampled independently (crossed), each unit weighted by the
  product of the multiplicities of its study and its question. Seed 20261128.
- Families for Holm adjustment: (a) agreement contrasts, (b) units-per-question contrasts.
- Secondary contrasts (Holm within each family): dense_rag - rag; graph_agent_full - graph_agent;
  agent_full_nograph - agent_nograph.
- Trivial baselines as in v1 (always increases; leave-one-study-out majority direction), on the same units.
- The v1 configurations are re-analysed with the rules of sections 4-5 and reported next to the v1 numbers.

## 6. Magnitude (secondary)

For treatment and temperature tests with numeric values in both groups, the observed relative change is
treated / reference - 1 per study. A claimed magnitude is parsed as an interval: "X-Y %" -> [X, Y]; "at least X" ->
[X, +inf); "about X" or a single X -> [0.5 X, 1.5 X]; "more than X" -> (X, +inf). Reported: share of claims whose
observed change falls in the interval, and the median absolute log ratio of observed to claimed (midpoint).
Correlations are not used for magnitude.

## 7. Blind human audit of the checker

- Sample: 180 checked claims, stratified by verdict (60 supported, 60 contradicted, 60 mixed or no effect) and spread
  over configurations and questions; drawn with seed 20261128 before the new runs.
- Two authors rate each claim independently, blind to the configuration and to the checker's verdict:
  extraction correct (yes/no), substrate match (same / same class / different), conditions compatible (yes/no),
  control appropriate (yes/no), direction in the data (supports / contradicts / unclear), magnitude in the data
  (inside / outside / not assessable).
- Agreement: Cohen's kappa per field; disagreements resolved by discussion after kappa is computed.
- The checker's validity is reported from this audit; the earlier LLM audit (Claude Opus 5.5) is kept as secondary.

## 8. What will not be done

- No change to prompts, models, retrieval parameters, budgets, the broad-graph queries or traversal limits after the
  first new run has been seen. A first paid run on 2 questions x 1 run checks that the pipeline works; its outputs are
  looked at only for errors (empty contexts, failed calls, no matched nodes), and are kept in the final results.
- No configuration is dropped or added after the runs.

## Deviations

1. 2026-11-28, before any new run: kg_abstracts_amplio.py could not reach OpenAlex, which requires a free API key
   since February 2026 (HTTP 429 without one). The script now sends the key (environment variable OPENALEX_API_KEY,
   never printed or stored) and retries failed requests. Queries, filters, exclusions and numbers are unchanged.
2. 2026-11-28, before any agent run and before the broad graph was extracted: a paid test on the first 50 abstracts
   and a free count by query showed that the queries had brought in clinical and animal-model works (473 of 4,790
   abstracts, 10 %; 187 of 300 for "volatile fatty acids", which retrieved gut short-chain fatty acid physiology).
   They are now left out when the abstracts are downloaded, with a fixed term list (CLINICAL in
   kg_abstracts_amplio.py: patients, clinical, disease, human gut, intestine, infant, obesity, oral cavity, pulmonary,
   lung, cancer, colitis, inflammation, faecal microbiota, mice, rats, dental, periodontal), and each query is filled
   up to 300 with the next most cited works. Rumen works are kept. The decision used only the sources, not any
   result of the new configurations.


## Clarifications of the analysis (2026-11-28, written with kg_protocolo.py before it was run on any real output)

These fix details that sections 3-6 leave open. None of them changes a rule above.

1. Compared groups of a unit = the checker's detail body for that study (group labels and record subset), as in v1.
2. A unit claimed from several questions: in each bootstrap resample its question factor is the mean multiplicity
   of its questions (equal to the question's multiplicity when it has one question; 1 in the data), and its majority
   direction is recomputed from the claims of the drawn questions, weighted by their multiplicity.
3. Resampled studies: those with at least one clear unit in the level set analysed. Questions: all 20.
   p-values: two-sided percentile bootstrap (twice the smaller share of resampled differences <= 0 or >= 0).
4. The primary contrast is tested alone at alpha 0.05, without adjustment. Holm is applied to the three secondary
   contrasts, separately for agreement and for units per question. The v1 pairs re-analysed with the new rules form
   a separate exploratory family, with its own Holm adjustment.
5. Units per question = decided clear units of a configuration per question, a unit counting once for each question
   that claimed it.
6. Magnitude: one observation per claim x study; levels direct + indirect only. "N-fold" is turned into
   (N - 1) x 100 % (an N-fold drop into -(1 - 1/N) x 100 %) before the interval rules are applied. The sign comes
   from the text ("+", "-", "decrease", "increase"...) or, if absent, from the claim's direction. Magnitudes in
   absolute units (e.g. mL/g) are counted as not parsable. The midpoint of an open interval is its bound. The log
   ratio is computed only when observed and claimed change have the same sign; the share with opposite sign or
   zero change is reported.

## Notes on the runs (facts, not deviations)

- Broad graph: 4 of 4,793 abstract chunks could not be extracted (the model's answer was not valid JSON) and are
  missing from the graph.
- kg_agente_full.py: the embedding batch size was lowered from 128 to 16 so that it fits in the memory of the laptop
  used. Embeddings, and therefore retrieval and outputs, do not depend on the batch size.
- The broad extraction and the full agent run were each started twice by mistake; the duplicate processes were
  stopped and each step was run again once from the start. The model-call cache made the rerun repeat the same
  answers; the outputs used are those of the single complete run.

## Deviation 3

3. 2026-11-28, after the confirmatory runs and the held-out check, before any audit rating: the blind audit of
   section 7 (two authors rating 180 checked claims) is not carried out; by the authors' decision this study has no
   human raters. The sample drawn before the new runs (hashes in audit_sample.sha256) is kept unrated. The checker's
   validity is reported from the earlier LLM audit (Claude Opus 5.5), which section 7 had kept as secondary, and this
   is stated as a limitation.
