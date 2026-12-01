# Experiment II — case studies: selection rule

**Status: FROZEN 2026-12-01, before any case was selected or read.** Script: `kg_casos.py` (committed with this file).
Pending item of protocol v2 ("three case studies with a criterion fixed beforehand"). The case studies illustrate the
pipeline and its checks; they are not evidence for any contrast.

## Pool
The 300 hypotheses of `graph_agent_full` (primary arm of protocol v2) in `agentes_v5/hypotheses.jsonl`
(20 questions × 5 runs × 3 hypotheses). A hypothesis is `{qid}-graph_agent_full-r{run}-h{i}`, as in `kg_novedad.py`;
its claims are the rows of `agentes_v5/claims.csv` with the same question, configuration, run and hypothesis number,
with the verdicts of the checker as recorded (no re-checking).

## Categories
- **Supported:** at least one claim with verdict `supported` from at least 2 independent studies, and no claim
  `contradicted`.
- **Contradicted:** at least one claim with verdict `contradicted` from at least 2 studies, and no claim `supported`.
  If no hypothesis qualifies, at least 1 study.
- **No data:** at least one extracted claim, and no claim with a verdict other than `no_data` (the database cannot
  judge the hypothesis), and at least one concept pair of the hypothesis first studied in 2025–26
  (`novedad/hypotheses.csv`, `has_confirmed = 1`, Experiment III.5). If none qualifies, without the last condition.

## Selection
Categories in the order contradicted, supported, no data. Within a category, the hypothesis with the lowest
`sha1("20261201-cases:" + id)` whose question has not been used by an earlier category (three different questions).
The rule used (strict or fallback) is reported. No replacement after reading: the three selected cases are reported
whatever they show, including extraction or checking errors.

## What is reported per case
Question; final hypothesis and rationale; the engineer's draft before the corroborator; keywords, metrics, matched
graph nodes and the graph paths shown to the engineer; every claim with its status, level, verdict, number of studies
and the database evidence; the concept pairs and their category from III.5; the judges' mean scores; and the three
hypotheses of `agent_full_nograph` for the same question and run with their verdicts. Output: `casos/casos.md`,
`casos/casos.json`.
