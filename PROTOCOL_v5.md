# Protocol v5 — Experiment I, step 3: language models predicting the measured BMP

**Status: FROZEN 2026-12-01, before any model call of this step.** Script: `kg_bmp_llm.py` (committed with this file).
Steps 1 and 2 (benchmark `kg_bmp_benchmark.py`, reference models `kg_bmp_baselines.py`) were run on 2026-11-30 without
model calls; their results were seen before this protocol was written, which is why the reference to beat is named here.

## 1. Question
Can the language-model configurations of Experiment II predict the measured ultimate methane yield (BMP, mL CH4/g VS) of
experiments they have not seen, better than the reference models of step 2? Does the knowledge graph help the agent?

## 2. Cases
- Source: `bmp_bench/cases.csv`, built from the hand-curated database `agriwaste_derived_LOTE20260720C_1.db`.
- **Test (confirmatory):** all 46 `test_temporal` cases (11 studies: DOI in `heldout.txt` or published in 2025 or later).
  They are published in 2025 or later (a few appeared online in late 2024), at or after the training cutoff of the
  generator (google/gemini-2.5-flash, January 2025); they are outside the literature corpus and both graphs, and were
  never used to train or tune any model.
- **Dev sample (exploratory):** one case per dev study (60 cases), the one with the lowest
  `sha1("20261201:" + case_id)`. These articles are older than the generator's cutoff: the model may have read them.
- The model never sees the BMP nor the variables excluded in step 1 (biodegradability, CH4 %, Rmax, lag, removals,
  process-state variables).

## 3. What the model sees
The annotated conditions of the case: substrate and its class, the treatment label as written in the study,
co-substrate, inoculum, reactor, temperature regime and °C, TS, VS/TS, inoculum-to-substrate ratio, C/N, initial pH,
retention time or test duration, the theoretical methane potential from the elemental composition (Buswell; it does not
use the measured BMP), and the composition in % of TS. Only the fields with a value are listed (`describe()`).

## 4. Configurations
The configurations of Experiment II, with the same model, retrieval and context budget; only the requested output
changes (one number with a two-sentence rationale, JSON).
| Configuration | Calls per case and run | Context |
|---|---|---|
| `llm` | 1 | none |
| `rag` | 1 | 6 BM25 excerpts (1,500-character passages, ≤2 per article, 1,200 characters each), as `rag` in `kg_agentes.py` |
| `graph_agent_full` | planner, evaluator, engineer, corroborator | `kg_agente_full.agent_context` called unchanged: dense excerpts, domain subgraph, paths over the domain and broad graphs; 12,000 characters |
| `agent_full_nograph` | engineer, corroborator (planner and evaluator shared with the graph agent) | the same agent without the graph; the budget filled with more excerpts |
The corroborator receives 6 dense excerpts retrieved for the case and the draft rationale (≤1 per article, 1,000
characters each) and may keep or correct the number.

## 5. The case's own article is never visible
For each study, its documents are found in the full-text corpus (key equal to the normalized DOI, or the DOI or the first
10 words of the title in the first 6,000 characters) and in the abstracts of the broad graph (DOI or title).
- Their passages are removed from the BM25 and dense indexes for that case.
- In both graphs each relation keeps only the other documents (n_docs recounted); a relation supported only by the
  article is dropped; an evidence sentence that came from the article is replaced by one from another document.
- Studies in `heldout.txt` and `corpus_exclude.txt` are outside the corpus and graphs already (as in Experiment II).
The dry run reports, per study, the documents matched, the relations dropped, and checks that no excerpt of the article
can be retrieved. Studies with no matching document are reported (their article was not in the corpus).

## 6. Runs and prediction
- google/gemini-2.5-flash through OpenRouter, temperature 0.7 (as Experiment II), JSON output, every call cached.
- 3 runs per test case and configuration; 1 run per dev case (cost). The prediction is the median of the valid runs.
- A run is valid if it returns a number between 1 and 1,500 mL CH4/g VS. A case with no valid run is predicted with the
  median BMP of the dev cases (289.8) and counted as missing; missing counts are reported per configuration.

## 7. Analysis
- Per configuration and set (test; dev sample): MAE, RMSE, R², with 95 % intervals from a bootstrap over studies
  (2,000 resamples, seed 20261201); MAE by substrate class; median spread between runs.
- Reference models (step 2, `bmp_bench/baselines/predictions.csv`) on the same cases: on test, trained on all dev cases;
  on the dev sample, out-of-fold predictions of the cross-validation grouped by study. The reference for the secondary
  contrasts is **`curated|median_class`** (median BMP of the substrate class), the best curated-only model on test
  (MAE 124.4; Random Forest 142.1).
- Contrasts: difference of absolute errors A − B, mean over cases, paired, bootstrap over studies; two-sided
  p = 2·min(share of resamples ≤ 0, share ≥ 0).
  - **Primary (test):** `graph_agent_full − agent_full_nograph`.
  - **Secondary (test, Holm over the five):** `llm`, `rag`, `agent_full_nograph`, `graph_agent_full` each − `curated|median_class`; `rag − llm`.
  - The dev sample is analysed the same way and reported as exploratory (possible memorization).
  - Treated–control pairs whose two cases are evaluated (4 on test): direction accuracy, exploratory.

## 8. Reading the results
- Primary: the graph helps if the upper bound of the 95 % interval is below 0, harms if the lower bound is above 0;
  otherwise inconclusive.
- Secondary: a configuration beats the class median if its Holm-adjusted p < 0.05 with a negative difference.
- With 11 test studies the intervals will be wide; an inconclusive result is reported as such, with its interval.
- The step-2 finding that no model reaches R² > 0 on the test studies (distribution shift: median 210 vs 290 in dev)
  is the context: R² is reported, but the decisions use the contrasts above.

## 9. Cost and execution
`python3 kg_bmp_llm.py --dry-run` (no calls: sample, exclusion checks, context sizes, cost estimate from the token use of
Experiment II), then `--run --max-usd <budget>`; a stop at the budget or at a 402 is resumed from the cache with the same
command. `--analyze` recomputes the analysis from `bmp_llm/predictions_runs.jsonl` without calls.
Outputs: `bmp_llm/predictions.csv`, `predictions_runs.jsonl`, `summary.json`.

## 10. Deviations
Any change after the commit of this protocol (271c4a9, tag `protocol-v5-frozen`) is dated and justified here.

**Deviation 1 (2026-12-01, before any successful model call).** The first call of `--run` returned HTTP 404:
OpenRouter retired `google/gemini-2.5-flash` on 2026-12-01 ("no provider serves this model anymore"). No prediction was
made with it. The generator is replaced by **`meta-llama/llama-3.3-70b-instruct`**, the second generator of
Experiment II (protocol v3, configurations `llama_*`), with the same agents, prompts, retrieval, budget, temperature 0.7,
runs, cases, exclusions and analysis. Consequences:
- Llama 3.3 70B was trained on data up to December 2023, so every test study (2025 or later) is after its cutoff
  (section 2 named the Gemini cutoff, January 2025).
- The comparison with Experiment II is with its Llama arm, not with the Gemini arm.
- The cost guard uses the cost reported by OpenRouter when present, otherwise the list price on 2026-12-01
  (0.59 / 0.79 $ per million prompt / completion tokens).
- The script now stops with the HTTP status and message on any HTTP error (the 404 had stopped it with a traceback).
