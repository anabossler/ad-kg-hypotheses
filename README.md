# LLM-generated hypotheses for anaerobic digestion, checked against measured data

Code for the article: Anna Bossler, Carlos Bañón, Andrés Fullana. *Checking LLM-generated hypotheses against measured data: no observed advantage of a literature knowledge graph in anaerobic digestion*. Manuscript, 2026.

- Full outputs (hypotheses, claims, judge scores, evidence units, knowledge graph): Zenodo, DOI **TODO**
- Article: **TODO**

## What is here, and what is not

Here: the scripts, the 20 design questions (`preguntas.csv`), the held-out and exclusion lists, the corpus lists
(DOIs and metadata only) and the aggregated results of the article (`results/`).

Not here:
- the full texts of the 134 articles of the graph corpus (publisher copyright); `corpus_select.csv` lists them;
- the model-call caches, which contain excerpts of those texts;
- the verified measurement database (ref. 20 of the article): **TODO availability**;
- any API key. Scripts that call models read an OpenRouter key from the environment variable `SAIA_API_KEY`.

## Requirements

Python 3.9 or later, then `pip install -r requirements.txt`. Model calls go through OpenRouter
(Gemini 2.5 Flash for generation; GPT-4o-mini, Qwen 2.5 72B and DeepSeek-Chat as judges).

## Scripts, in run order

| # | script | what it does |
|---|---|---|
| 1 | `resumenes_openalex.py` | (no docstring) |
| 2 | `kg_corpus_select.py` | Select the full texts that go into the graph (no API calls). |
| 3 | `kg_corpus_check.py` | Check the full-text corpus before building the graph (no API calls). |
| 4 | `kg_construir.py` | Build an anaerobic-digestion knowledge graph from full texts (papers-md) and abstracts. |
| 5 | `kg_fusionar.py` | Merge equivalent nodes and normalise relations of the anaerobic-digestion graph (no API calls). |
| 6 | `kg_anclar.py` | Anchor knowledge-graph nodes to the verified database (ad-verifiable-db v1.0). |
| 7 | `kg_checker.py` | Shared checker: the verified database, the anchoring of free-text claims, the scope rules and the |
| 8 | `kg_comprobar.py` | Check signed graph relations against the verified database (the "checker", first version). |
| 9 | `kg_calibrar.py` | Calibrate the evidence check: how often does it accept a sentence in the WRONG chunk? |
| 10 | `kg_diagnostico.py` | Diagnose evidence matching on an existing graph run, from the cache only (no API calls). |
| 11 | `kg_agentes.py` | Hypothesis generation with and without the knowledge graph, checked against the verified database (RQ1, RQ3). |
| 12 | `kg_agentes_pliegues.py` | graph_check without circularity: feedback from one half of the studies, evaluation on the other half. |
| 13 | `kg_agente_grafo.py` | graph_agent: a multi-agent use of the knowledge graph, close to GraphAgents (Stewart et al. 2026). |
| 14 | `kg_juez.py` | Blind judging of the generated hypotheses by LLM judges through the API (RQ3). |
| 15 | `kg_evidencia.py` | Evidence-unit analysis and graded verdicts (no model calls, no cost). |
| 16 | `kg_solape.py` | Overlap between the graph corpus and the checker database (no model calls). |
| 17 | `kg_revision.py` | Analyses asked for by the meta-review (no model calls, no cost). Run in the kg folder: |
| 18 | `kg_rq2.py` | RQ2: do the hypotheses predict studies nobody saw? |
| 19 | `kg_ideas.py` | Candidate hypotheses worth testing in the lab, from the pipeline. |

## Commands used for the article

```bash
read -s "K?OpenRouter key: "; export SAIA_API_KEY="$K"; unset K     # zsh; never put the key in a file

# knowledge graph from the full texts (evaluation articles left out)
python3 kg_construir.py --exclude heldout.txt corpus_exclude.txt --out grafo_v1
# node merging and anchoring to the database: see python3 kg_fusionar.py --help, python3 kg_anclar.py --help

# five generator configurations, 20 questions x 5 runs
python3 kg_agentes.py --configs llm rag graph graph_concrete llm_concrete --runs 5 --out agentes_v2
# graph agent, and the same agent without the graph
python3 kg_agente_grafo.py --runs 5 --base agentes_v2 --out agentes_v3
python3 kg_agente_grafo.py --no-graph --runs 5 --base agentes_v3 --out agentes_v4
# three LLM judges
python3 kg_juez.py --out agentes_v4 --configs llm rag graph graph_concrete llm_concrete graph_agent agent_nograph \
    --judges openai/gpt-4o-mini qwen/qwen-2.5-72b-instruct deepseek/deepseek-chat

# evidence units, corpus overlap, revision analyses, held-out pilot (no model calls)
python3 kg_evidencia.py
python3 kg_solape.py
python3 kg_evidencia.py --only-studies evidencia/studies_not_in_corpus.txt --tag _not_in_corpus
python3 kg_evidencia.py --only-studies evidencia/studies_in_corpus.txt --tag _in_corpus
python3 kg_revision.py
python3 kg_rq2.py

# candidate experiments
python3 kg_ideas.py existentes
python3 kg_ideas.py nuevas --runs 2
```

Model outputs vary between calls, so a rerun of the generation steps gives new hypotheses. The outputs analysed in
the article are in the Zenodo deposit; the analysis steps (from `kg_evidencia.py` on) run on those files without
model calls. `kg_rq2.py` and other scripts that check claims again also need the database.

## Licence

Code: MIT (see `LICENSE`). Data deposit: see its own README.

## How to cite

See `CITATION.cff`.
