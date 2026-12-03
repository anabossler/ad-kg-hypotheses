# PROTOCOL v6 — Experiment I with an experimental knowledge graph

Written on 2 December 2026, after the dry run and before any language-model call of this protocol. Script:
`kg_bmp_ekg.py`. The results of PROTOCOL_v5 (Experiment I) are known. This protocol adds one configuration and
compares it with those finished runs on the same cases.

## Question
Do language models predict the measured BMP of new experiments better when they receive measured results from
comparable experiments, organized as an experimental knowledge graph, than when they receive literature excerpts?
In PROTOCOL_v5 the semantic graph did not help, and no configuration beat the substrate-class median.

## Experimental knowledge graph (EKG)
- **Source.** The curated benchmark records of the development studies only: 551 records from 60 studies published
  before 2025, plus 42 treated-versus-control pairs (`bmp_bench/cases.csv`, `bmp_bench/pairs.csv`). The 46 test
  records (11 studies, 2025 or later) are not in the graph.
- **Nodes.** Study, record (one experiment), substrate, substrate class and treatment family.
- **Edges.** A record belongs to a study, uses a substrate and was treated with a family. The record carries its
  measured BMP (mL CH4/g VS) and its conditions. The substrate belongs to a class. A treatment family changes the BMP
  of a substrate, with the control BMP, the treated BMP and the relative change from the same study.
- **Size (dry run).** 921 nodes and 6,550 edges, written to `bmp_ekg/ekg_edges.csv`.

## Retrieval for a case
Traversal starts from the case's substrate, class and treatment family, never from its measured BMP. It collects, in
this order:
1. records of the same substrate (normalized name) from other studies;
2. treated-versus-control effects of the case's treatment family, same class first;
3. records of the same class whose substrate shares the head word;
4. other records of the same class, ordered by distance in conditions and composition (standardized differences
   over the fields both records have, plus 0.5 if the temperature regime differs).

Retrieval stops at 6,000 characters (the excerpt budget of `rag`) or 20 records. At most 4 records come from any one
study. Records of the case's own study are never used.

Dry run on the test cases:
- 0 own-study records reached any context.
- Median context size 3,958 characters.
- 14 of 46 cases have records of the same substrate.
- No test case has a treated-versus-control effect of its own family: most test records have no family label.

## Configurations
- **`ekg`.** Llama 3.3 70B with the prompt of `llm`/`rag` from PROTOCOL_v5. The literature excerpts are replaced by
  the EKG evidence. Temperature 0.7. Three runs per test case (median of the runs) and one run per case of the
  60-case development sample (same sample and seed as PROTOCOL_v5).
- **`ekg_median`.** The median measured BMP of the records retrieved for the case, with no language model. It tells
  whether the model adds anything beyond the retrieved values.
- **Compared with:**
  - the finished PROTOCOL_v5 runs `llm`, `rag`, `agent_full_nograph` and `graph_agent_full`
    (`bmp_llm/predictions.csv`);
  - the reference models (`bmp_bench/baselines/predictions.csv`).

## Analysis (test set, 46 cases, 11 studies)
- **Metrics.** MAE, RMSE and R² with 95 % intervals from 2,000 bootstrap resamples of studies.
- **Primary contrast.** Absolute error of `ekg` minus `rag`: same pipeline and same budget, with measured evidence
  instead of text.
- **Secondary contrasts.** `ekg` − `llm`, `ekg` − curated class median, `ekg` − curated Random Forest and
  `ekg` − `ekg_median`, with Holm correction over the four.
- **Exploratory.** The development sample (the models may have read those articles, and the graph contains other
  records of the same studies' substrates) and the MAE by substrate class.

## Cost and stopping
- **Cost.** Dry run: 198 calls, about 0.17 $ at list price. Run with `--max-usd 1`.
- **Interruption.** If the provider stops serving the model, the run stops and the cached calls are kept. Any change
  of model is a recorded deviation.

## Not in this protocol
Generating hypotheses with the EKG (Experiment II) needs a separate protocol. Hypotheses would be generated and
checked with the same database, so the studies must be split between the graph and the assessment, as in the
feedback analysis.
