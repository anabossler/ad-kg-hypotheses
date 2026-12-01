# Exploratory analysis: research communities and bridges (Experiment III)

Written and committed on 1 December 2026, before the analysis was run. **Exploratory and post hoc.** The idea came
after all confirmatory results of PROTOCOL_v4 were known. In an earlier study (Bossler, Fullana and Bas 2026, *European
Journal of Futures Research* 14:38), vocabularies derived from the bridges between research communities of a
literature graph improved the coverage of synthetic Delphi panels. Here we ask whether the same mesoscale structure
says anything about the new combinations of concepts in anaerobic digestion. No model calls; cost 0. Script:
`kg_puentes.py`.

## Data
- Co-occurrence graph of the works up to 2024 (`enlaces/graph_2024.pkl`, from `kg_enlaces.py` at e2cd892): 19,507
  concepts, 752,533 edges.
- New links of 2025–2026 and the 2,000,000 weighted negative pairs, built exactly as in the test step of
  `kg_enlaces.py` (t = 1, seed 20261201).
- Concept pairs of the 3,900 Experiment II hypotheses (`novedad/pairs.csv`, from `kg_novedad.py` at 04dc56c). Only
  non-known pairs (open or confirmed) whose two concepts are unconnected nodes of the 2024 graph are used. Pairs whose
  display name maps to more than one node are left out and counted.

## Definitions
- Communities: Louvain (networkx `louvain_communities`), unweighted graph up to 2024, resolution 1.0, seed 20261201.
  Sensitivity: resolution 0.5 and 2.0.
- Bridge pair: the two concepts lie in different communities. Within pair: same community.
- Adamic–Adar bins: edges at the 50th, 80th, 90th, 95th, 99th and 99.9th weighted percentiles of the Adamic–Adar score
  among the negative pairs (unconnected pairs).

## Analyses
A. **Literature.** In each Adamic–Adar bin, the rate of a new link in 2025–2026 for bridge and for within pairs.
   Summary: Mantel–Haenszel rate ratio (bridge / within). Below 1 means the field grows inside communities more than
   the local score alone predicts; above 1, across them.

B. **Hypotheses.**
   1. Per configuration, the share of bridge pairs among the hypothesis pairs, compared with the share expected for
      literature pairs in the same Adamic–Adar bins (ratio observed / expected).
   2. Pooled over configurations, the share of bridge and of within hypothesis pairs that were confirmed (first
      studied together in 2025–2026), compared with the rate of literature pairs with the same bin and the same bridge
      status (ratio observed / expected).

C. **Graph effect.** Share of bridge pairs, `graph_agent_full − agent_full_nograph` and
   `llama_graph_agent_full − llama_agent_full_nograph`. Paired bootstrap over questions (2,000 resamples), two-sided p,
   Holm correction over the two contrasts.

All results are reported, whatever their direction, as exploratory. They do not change any confirmatory result.
