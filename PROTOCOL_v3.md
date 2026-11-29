# PROTOCOL v3: second generator (Llama 3.3 70B)

Frozen on 2026-11-29, before any call to the second generator. Commit this file, `kg_generador2.py` and
`kg_protocolo_v3.py` together; the commit hash is the registration. The confirmatory study of PROTOCOL_v2 and its
results are not changed by this protocol and are reported separately.

## 1. Question

Does the effect of the knowledge graph inside the full agent, and the judges' view of it, depend on the generating
model? The second generator is Llama 3.3 70B Instruct, the model that builds the graphs and runs the agents in
GraphAgents (Stewart et al., ACS Materials Au 2026). This is an evaluation of the same designs with the generator of the
reference system, not a replication of GraphAgents: our graphs, corpus, prompts and checker are unchanged.

## 2. What changes and what does not

- Changes: the generating model of three configurations, `llm_concrete`, `graph_agent_full` and `agent_full_nograph`
  (single call; planner, evaluator, engineer and corroborator), from `google/gemini-2.5-flash` to
  `meta-llama/llama-3.3-70b-instruct` (OpenRouter identifier checked on 2026-11-29; listed price 0.10 $ per million
  input tokens and 0.32 $ per million output tokens). The new configurations are named `llama_llm_concrete`,
  `llama_graph_agent_full` and `llama_agent_full_nograph`.
- Unchanged: the 20 questions, 5 runs, 3 hypotheses per run, temperature 0.7, prompts, graphs (`grafo_v1_fus`,
  `grafo_amplio_fus`, not rebuilt), corpus and exclusions, embeddings, retrieval, context budgets, claim extraction
  (`google/gemini-2.5-flash`, temperature 0, the extractor of every earlier run), checker, database release and
  held-out studies, the three judges (`openai/gpt-4o-mini`, `qwen/qwen-2.5-72b-instruct`, `deepseek/deepseek-chat`).
- No other configuration, architecture, question or model is added.

## 3. Procedure

1. Technical pilot: `kg_generador2.py --questions-limit 2 --runs 1`. It checks that the model answers in JSON and
   measures the cost per task. Its results are not analysed and do not change the design; its calls are cached and are
   part of the full run (identical prompts).
2. Full run: 20 questions x 5 runs x 3 configurations (900 hypotheses), with a spending guard (`--max-usd`) and a
   credit limit on the API key. Calls are cached; an interrupted run resumes.
3. Judges: `kg_juez.py --out agentes_llama` on the 900 new hypotheses with the three judges above, blind to
   configuration and generator.
4. Analysis: `kg_protocolo_v3.py`, unchanged after this commit.

Budget rule: the total available is about 2 EUR. If the pilot projects a cost for steps 2 and 3 above the remaining
credit, the run is not started and this is reported. If the run stops before completion, only descriptive results of
the completed tasks are reported, labelled incomplete; no contrast is tested on a partial run. Tasks that still fail
after retries are listed and counted.

## 4. Analysis (kg_protocolo_v3.py)

Units, levels, significance rule and bootstrap as in PROTOCOL_v2 and `kg_protocolo.py`: unique experimental comparison
units (study x variable x test x compared groups, without direction), majority direction per configuration with ties
dropped, correlation votes only if Spearman p < 0.10, primary level set direct + indirect; direct only and general
reported as sensitivity. Bootstrap crossed over studies and questions, 10,000 resamples, seed 20261129.

Agreement contrasts, in points:

- Primary: `llama_graph_agent_full - llama_agent_full_nograph`, two-sided, alpha 0.05, unadjusted. 95 % CI excludes 0:
  effect; CI inside [-10, +10]: no effect larger than 10 points; otherwise inconclusive.
- Secondary, Holm over the three: the generator x graph interaction
  `(llama_graph_agent_full - llama_agent_full_nograph) - (graph_agent_full - agent_full_nograph)`;
  `llama_graph_agent_full - llama_llm_concrete`; `llama_llm_concrete - llm_concrete`.
- Reported without a new test: `graph_agent_full - agent_full_nograph` (the PROTOCOL_v2 primary) on the same resamples.
- The same contrasts in distinct units per question.

Baselines, independent of which configurations are analysed: the majority direction of the same outcome and test, and
the L2 logistic regression of `kg_linea_ml.py`, both trained on the clear database comparisons of the other studies
(leave one study out). Each configuration's agreement minus each baseline on the units both decide, with the same
bootstrap. The leave-one-study-out majority of `kg_protocolo.py`, which is computed from the units the analysed
configurations claim, is not used as a baseline here.

Judges: mean of the three judges per hypothesis (only hypotheses scored by all three), per-question means, paired
differences over the 20 questions with a bootstrap over questions (10,000 resamples): the primary contrast, the
generator x graph interaction and the two other secondary contrasts, for specificity, plausibility and novelty, Holm over
the three criteria within each contrast.

## 5. Reporting

Results go to a separate section and to `results/protocol_v3_*`, labelled as an evaluation with a second generator
registered after the PROTOCOL_v2 results were known. Any change to this protocol after the first call to the second
generator is recorded below as a deviation, with its date and reason.

## Deviations

(none)
