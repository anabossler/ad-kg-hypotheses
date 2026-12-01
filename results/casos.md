# Experiment II, case studies (graph_agent_full; rule in CASE_STUDIES.md)

## contradicted (strict rule): Q10-graph_agent_full-r1-h3

**Question Q10.** How does the inoculum-to-substrate ratio affect methane yield and production rate in BMP tests?

**Hypothesis.** When using an inoculum where specific contributions of the methanogenic community are to be evaluated, increasing the inoculum-to-substrate ratio (ISR) from 0.5 to 2.0 (VS basis) in mesophilic BMP tests with high-protein substrates like gelatine could be important for interpreting methane yield and production rate, especially if VFA concentrations are present in the inoculum.

**Rationale.** High-protein substrates can lead to rapid volatile fatty acid (VFA) accumulation. A higher ISR from an inoculum with better buffering capacity helps maintain stable pH conditions, preventing VFA inhibition and ensuring efficient methane production.

**Engineer's draft (before the corroborator).** When using an inoculum with low buffering capacity (e.g., from an acidic digester), increasing the inoculum-to-substrate ratio (ISR) from 0.5 to 2.0 (VS basis) in mesophilic BMP tests with high-protein substrates like gelatine will prevent process inhibition and increase methane yield by at least 20%, compared to lower ISRs where VFA accumulation might occur.

**Keywords** ['Inoculum source', 'Substrate composition', 'Degradation pathways', 'Microbial community', 'Volatile fatty acids', 'Buffering capacity']; **metrics** ['Methane yield', 'Methane production rate', 'Lag phase']; **matched nodes** {"Inoculum source": ["inoculum source", 1.0], "Substrate composition": ["substrate composition", 1.0], "Degradation pathways": ["degradation pathway", 0.946], "Microbial community": ["microbial community", 1.0], "Volatile fatty acids": ["volatile fatty acid", 0.967], "Buffering capacity": ["buffering capacity", 1.0], "Methane yield": ["methane yield", 1.0], "Methane production rate": ["methane production rate", 1.0], "Lag phase": ["lag phase", 1.0]}

**Graph paths shown to the engineer**

```
Paths in the knowledge graphs between the keywords and metrics; each step is "source --relation--> target [number of documents]", and * marks a relation from the second graph, built from abstracts of neighbouring fields; one evidence fragment per step:
- inoculum source <--used_for-- manure [1] --has_property--> buffering capacity [2] <--increases-- c/n ratio [1] --increases--> methane yield [2]
    "followed by biowaste, manure and brewery sources (2)"
    "thanks to the high buffer capacity of manure, even with fluctuations, the pH levels remained within the optimal pH range"
    "increases the buffer capacity"
    "the optimum C/N range has commonly been reported for an efficient use of nutrients and maximum methane yield in anaerobic digesters"
- inoculum source <--used_for-- manure [1] --part_of--> trace element [1] --increases--> methane production rate [1]
    "followed by biowaste, manure and brewery sources (2)"
    "Manure contributes nitrogen, trace elements and buffering components"
    "the methane production rate was higher already in the early part of the feeding cycle in digester DTE37"
- substrate composition --causes--> methane yield [1]
    "The maximum methane yield was observed at 35°C (0.12 m3CH /kgVS) because of the suitable type and composition of substrate, microbial compos"
- substrate composition --compared_with--> inoculum [1] --improves--> microbial activity [1] <--increases-- trace element [1] --increases--> methane production rate [1]
    "It indicated that the inoculum played a more important role in determining the microbial community structure than substrate composition in d"
    "improved microbial activity resulting from inoculum addition to the batch reactor."
    "addition of TE) influenced the prevailing acetate concentration, possibly due to increased microbial activity or growth of a more proficient"
    "the methane production rate was higher already in the early part of the feeding cycle in digester DTE37"
- substrate composition <--correlates_with-- community structure [1*] <--causes-- feedstock [1] <--used_for-- xylan [1] --decreases--> lag phase [1]
    "the correlation between substrate composition and community structure has not been well established."
    "feedstock is the primary determinant of community structure"
    "xylan is more stable and useful than starch and cellulose as feedstock."
    "This study showed that xylan is useful as feedstock in order to decrease the lag phase"
- degradation pathway <--other-- rice straw [1*] --other--> c/n ratio [1] --increases--> methane yield [2]
    "but had no effect on the degradation pathway during the later methanogenic phase."
    "by adding RS to the DM-CM mixtures in order to adjust the C/N ratio to 25"
    "the optimum C/N range has commonly been reported for an efficient use of nutrients and maximum methane yield in anaerobic digesters"
- degradation pathway <--other-- rice straw [1*] --increases--> methane production rate [1*]
    "but had no ef
```

**Claims checked against the curated database**

| factor | direction | outcome | substrate | status | level | verdict | studies | evidence |
|---|---|---|---|---|---|---|---|---|
| inoculum-to-substrate ratio | increases | methane yield | gelatine | checked | all | mixed | 6 | Edwiges_2018__10.1016/j.wasman.2017.05.030: 0 rho=0.01 (n=12) / Raposo_2011: + rho=0.35 (n=6) / Feng_2013: - rho=-0.94 (n=6) / Kaur_2021: + rho=0.89 (n=7) / Korai_2018: - rho=-0.98 (n=10) / Jyoti Kain |
| inoculum-to-substrate ratio | increases | methane production rate | gelatine | checked | all | contradicted | 4 | Edwiges_2018__10.1016/j.wasman.2017.05.030: + rho=0.43 (n=12) / Feng_2013: - rho=-0.60 (n=6) / Kaur_2021: 0 rho=0.16 (n=7) / Jyoti Kainthola_2019: - rho=-0.80 (n=5) |

**Concept pairs (Experiment III.5)**: gelatine + high protein substrate: open; gelatine + inoculum to substrate ratio: open; gelatine + mesophilic: open; gelatine + methane yield: known (2012); gelatine + methanogenic community: open; gelatine + production rate: open; gelatine + volatile fatty acid: known (2022); high protein substrate + inoculum to substrate ratio: open; high protein substrate + mesophilic: open; high protein substrate + methane yield: confirmed (2025); high protein substrate + methanogenic community: open; high protein substrate + production rate: open; high protein substrate + volatile fatty acid: open; inoculum to substrate ratio + mesophilic: confirmed (2026); inoculum to substrate ratio + methane yield: known (2005); inoculum to substrate ratio + methanogenic community: known (2015); inoculum to substrate ratio + production rate: known (2022); inoculum to substrate ratio + volatile fatty acid: known (2013); mesophilic + methane yield: known (1993); mesophilic + methanogenic community: known (2015); mesophilic + production rate: confirmed (2025); mesophilic + volatile fatty acid: known (1985); methane yield + methanogenic community: known (2016); methane yield + production rate: known (1986); methane yield + volatile fatty acid: known (1997); methanogenic community + production rate: open; methanogenic community + volatile fatty acid: known (2009); production rate + volatile fatty acid: known (2014)

**Judges (mean)**: {"plausibility": 4.33, "novelty": 3.0, "specificity": 4.0, "relevance": 5.0, "useful": 1.0}

**Same question and run without the graph (agent_full_nograph)**

1. For easily biodegradable substrates like glucose, varying the inoculum-to-substrate ratio (ISR) between 1 and 4 (VS basis) in mesophilic BMP tests will have an insignificant impact (less than 5% change) on the total methane yield. — verdicts {'threshold_or_optimum_claim': 1}
2. For lignocellulosic biomass (e.g., corn stover), increasing the inoculum-to-substrate ratio (ISR) from 1 to 3 (VS basis) in mesophilic BMP tests will increase the methane production rate by 15-20%, but the total methane yield will show a less pronounced increase (less than 10%). — verdicts {'contradicted': 2}
3. Increasing the inoculum-to-substrate ratio (ISR) in mesophilic BMP tests of food waste will decrease the lag phase, but the specific magnitude of the decrease is not consistently supported by the provided literature for a 50% reduction from 28 to 13 days. — verdicts {'mixed': 1}


## supported (strict rule): Q06-graph_agent_full-r2-h3

**Question Q06.** Does mechanical size reduction increase the methane yield of agricultural residues?

**Hypothesis.** Mechanical size reduction of agricultural residues, such as sugarcane bagasse, to increase surface area will increase methane yield by approximately 10-20% in mesophilic anaerobic digestion tests.

**Rationale.** Increased surface area due to size reduction improves contact between the substrate and microorganisms, enhancing biomethanation. This facilitates faster hydrolysis and acidogenesis, key steps in the anaerobic digestion process, and an increased degradation rate of lignocelluloses is known to improve biogas production.

**Engineer's draft (before the corroborator).** For agricultural residues with high lignocellulosic content, mechanical size reduction will improve overall biodegradability, leading to an increase in total biogas production by 5-15% compared to untreated residues in continuous flow reactors operating at 37°C.

**Keywords** ['particle size', 'surface area', 'lignocellulose content', 'hydrolysis rate', 'enzyme accessibility', 'bioreactor rheology']; **metrics** ['methane yield', 'biogas production', 'volatile solids reduction']; **matched nodes** {"particle size": ["particle size", 1.0], "surface area": ["surface area", 1.0], "lignocellulose content": ["lignocellulosic content", 0.954], "hydrolysis rate": ["hydrolysis rate", 1.0], "enzyme accessibility": ["enzyme accessibility", 1.0], "bioreactor rheology": ["rheology", 0.773], "methane yield": ["methane yield", 1.0], "biogas production": ["biogas production", 1.0], "volatile solids reduction": ["volatile solid reduction", 0.956]}

**Graph paths shown to the engineer**

```
Paths in the knowledge graphs between the keywords and metrics; each step is "source --relation--> target [number of documents]", and * marks a relation from the second graph, built from abstracts of neighbouring fields; one evidence fragment per step:
- particle size --increases--> hydrolysis [1] <--improves-- thermophilic digestion [2] --increases--> methane yield [1]
    "a decrease in particle size may increase the hydrolysis and acidogenesis"
    "advantages of thermophilic digestion involve faster hydrolysis and acidogenesis"
    "combined with a higher methane yield as well as a shorter hydraulic retention time of the biomass"
- particle size --increases--> acidogenesis [1] <--inhibits-- co-digestion of gm and crs [1] --improves--> biogas production [1]
    "a decrease in particle size may increase the hydrolysis and acidogenesis"
    "and inhibits the acidogenesis process"
    "These data showed that the co-digestion of GM and CRs greatly improved biodegradability and biogas production at most mixing ratios compared"
- particle size --increases--> acidogenesis [1] <--improves-- ultrasound procedure [1] --causes--> volatile solid degradation [1]
    "a decrease in particle size may increase the hydrolysis and acidogenesis"
    "Chen L. et al. (2008) examined impacts of ultrasound procedure on hydrolysis and acidogenesisoforganicwasteandreported53%degradationin volat"
    "Chen L. et al. (2008) examined impacts of ultrasound procedure on hydrolysis and acidogenesisoforganicwasteandreported53%degradationin volat"
- surface area --improves--> contact with microorganism [1] --increases--> biomethanation [1] <--increases-- alkaline pretreatment [1] --increases--> methane yield [1]
    "increased surface area for improved contact with microorganism for enhanced biomethanation"
    "improved contact with microorganism for enhanced biomethanation"
    "optimized the conditions of alkaline pretreatment of sugarcane bagasse and filter mud to enhance biomethanation"
    "As shown in Fig. 1, the straws pretreated by acid and alkaline had significantly increased methane yields"
- surface area <--increases-- milling grinding and chipping [1] --improves--> biodegradability [1] <--improves-- co-digestion of gm and crs [1] --improves--> biogas production [1]
    "Milling, grinding and chipping increases the surface area, improving biodegradability and solubility"
    "Milling, grinding and chipping increases the surface area, improving biodegradability and solubility"
    "These data showed that the co-digestion of GM and CRs greatly improved biodegradability and biogas production at most mixing ratios compared"
    "These data showed that the co-digestion of GM and CRs greatly improved biodegradability and biogas production at most mixing ratios compared"
- surface area <--increases-- popping pretreatment [1*] --improves--> saccharification [1*] <--decreases-- klason lignin [1*] <--part_of-- loss of volatile lower molecular weight compound [1]
    "Howeve
```

**Claims checked against the curated database**

| factor | direction | outcome | substrate | status | level | verdict | studies | evidence |
|---|---|---|---|---|---|---|---|---|
| mechanical size reduction | increases | methane yield | agricultural residues | checked | all | supported | 2 | Oliwit_2020: + mechanical: 202 (n=1) vs control 170 (n=1) / Ewunie_2021: + mechanical: 350 (n=1) vs control 201 (n=1) |

**Concept pairs (Experiment III.5)**: agricultural residue + mechanical size reduction: confirmed (2025); agricultural residue + mesophilic anaerobic digestion: confirmed (2025); agricultural residue + methane yield: known (2006); agricultural residue + sugarcane bagasse: known (2011); agricultural residue + surface area: confirmed (2025); mechanical size reduction + mesophilic anaerobic digestion: open; mechanical size reduction + methane yield: open; mechanical size reduction + sugarcane bagasse: confirmed (2025); mechanical size reduction + surface area: open; mesophilic anaerobic digestion + methane yield: known (1999); mesophilic anaerobic digestion + sugarcane bagasse: known (2019); mesophilic anaerobic digestion + surface area: known (2011); methane yield + sugarcane bagasse: known (2012); methane yield + surface area: known (2018); sugarcane bagasse + surface area: open

**Judges (mean)**: {"plausibility": 5.0, "novelty": 3.0, "specificity": 4.33, "relevance": 5.0, "useful": 1.0}

**Same question and run without the graph (agent_full_nograph)**

1. Mechanical size reduction of agricultural residues, specifically lignocellulosic biomass like barley straw and wheat straw, to particle sizes between 0.2 cm and 5.0 cm will increase methane yield by 19-84% in anaerobic digestion, compared to unreduced material. (Rationale: Smaller particle sizes increase the surface area available for microbial attack, enhancing hydrolysis rates and enzyme accessibility to complex lignocellulosic structures. This facilitates a more complete degradation of organic matter into methane.) — verdicts {'threshold_or_optimum_claim': 1}
2. Pre-treatment of agricultural residues through grinding and milling to reduce biomass particle size will lead to an improvement in the digestibility of biomass by exposing more biodegradable organic matter, leading to a higher conversion efficiency of volatile solids into biogas and methane. — verdicts {'outcome_not_in_database': 2}
3. Mechanical size reduction of agricultural residues will lead to improved bioreactor rheology, resulting in a reduction in viscosity and prevention of floating layers in anaerobic digesters, indirectly supporting higher methane production. — verdicts {'outcome_not_in_database': 3, 'supported': 1}


## no data (strict rule): Q15-graph_agent_full-r1-h2

**Question Q15.** How can the lag phase of methane production be shortened for slowly degradable substrates?

**Hypothesis.** Co-digestion of high-fat, high-protein slowly degradable substrates (e.g., ensilaged fish waste) with an alkaline organic material (e.g., cow manure) in a mesophilic continuous stirred-tank reactor (CSTR) will shorten the lag phase of methane production and improve volatile solids reduction, compared to mono-digestion.

**Rationale.** Co-digestion improves nutrient balance and dilutes toxic compounds like ammonia and long-chain fatty acids (LCFAs), which are known inhibitors of methanogens and anaerobic digestion. This leads to reduced microbial growth retardation and a faster onset of methane production.

**Engineer's draft (before the corroborator).** Co-digestion of high-fat, high-protein slowly degradable substrates (e.g., ensilaged fish waste) with an alkaline organic material (e.g., cow manure) at a substrate-to-inoculum (S/I) ratio of 0.50 in a mesophilic continuous stirred-tank reactor (CSTR) will shorten the lag phase of methane production by at least 50% (from approximately 20-25 days to 10-12 days) and improve volatile solids reduction by 10-15%, compared to mono-digestion.

**Keywords** ['microbial community', 'hydrolytic enzymes', 'pre-treatment methods', 'co-digestion strategies', 'operational parameters', 'trace element supplementation']; **metrics** ['methane yield', 'lag phase duration', 'volatile solids reduction']; **matched nodes** {"microbial community": ["microbial community", 1.0], "hydrolytic enzymes": ["hydrolytic enzyme", 0.964], "pre-treatment methods": ["efficient and selective pre-treatment", 0.864], "co-digestion strategies": ["co-digestion approach", 0.926], "operational parameters": ["operational parameter", 0.942], "trace element supplementation": ["supplementing trace element", 0.942], "methane yield": ["methane yield", 1.0], "lag phase duration": ["lag phase duration", 1.0], "volatile solids reduction": ["volatile solid reduction", 0.956]}

**Graph paths shown to the engineer**

```
Paths in the knowledge graphs between the keywords and metrics; each step is "source --relation--> target [number of documents]", and * marks a relation from the second graph, built from abstracts of neighbouring fields; one evidence fragment per step:
- microbial community --decreases--> methane yield [1]
    "The microbial community of their CSTR was not completely acclimated to alkaline condi[ons, as the methane yield in the final stage was only "
- microbial community <--part_of-- methanogenic archaea [2*] <--decreases-- sludge fermentation [1*] <--other-- free ammonia [1*] --increases--> lag phase time [1]
    "We also demonstrate the presence of sequences corresponding to members of halophilic archaea of the divisions Euryarchaeota and Crenarchaeot"
    "sludge fermentation at pH 10 significantly decreased the number of methanogenic archaea"
    "all the processes were affected significantly by FA, pH, or combined FA-pH."
    "the lag-phase time at pH levels of 6.5 to 9.0 increased with an increase in the free ammonia concentrations."
- microbial community <--part_of-- methanogenic archaea [2*] <--increases-- hm3 [1] --has_property--> volatile solid reduction [1]
    "We also demonstrate the presence of sequences corresponding to members of halophilic archaea of the divisions Euryarchaeota and Crenarchaeot"
    "the abundance of the methanogenic archaea was increased by 0.8~1.28 times compared to controls."
    "After 60 days of operation, the VS reduction in the HM3 was 71%"
- hydrolytic enzyme --causes--> degradation of polysaccharide [1] <--other-- firmicutes [1] --increases--> methane yield [1]
    "Thermotogae have been described to release hydrolytic enzymes catalyzing the degradation of polysaccharides into acetate, carbon dioxide and"
    "Firmicutes, followed by Bacteroidetes and Proteobacteria, dominate within the functional context of polysaccharide degradation"
    "the high relative abundance of Firmicutes in the thermophilic sludge (Fig. 2a) compared to the rest of the sludge samples could be the expla"
- hydrolytic enzyme --other--> plant cell wall [1*] <--part_of-- xylan [2*] --decreases--> lag phase [1]
    "A sizable fraction of these hydrolytic enzymes break down plant cell walls"
    "Xylanases are hydrolytic enzymes which cleave the β-1, 4 backbone of the complex plant cell wall polysaccharide xylan."
    "This study showed that xylan is useful as feedstock in order to decrease the lag phase"
- hydrolytic enzyme <--produces-- hydrolytic bacteria [1] --increases--> methane production rate [1] <--increases-- total solid [1] --improves--> volatile solid reduction [2]
    "when hydrolytic bacteria were abundant ... and large amount of hydrolytic enzymes could be observed"
    "the other hydrolytic bacteria increased the methane production rate during the first week without enhancing the final methane yield."
    "reactors with higher TS contents showed higher volumetric biogas and methane production rate."
    "Better perfo
```

**Claims checked against the curated database**

| factor | direction | outcome | substrate | status | level | verdict | studies | evidence |
|---|---|---|---|---|---|---|---|---|
| co-digestion | decreases | lag phase of methane production | high-fat, high-protein slowly degradable substrates (e.g., ensilaged fish waste) | factor_not_in_database |  |  |  |  |
| co-digestion | increases | volatile solids reduction | high-fat, high-protein slowly degradable substrates (e.g., ensilaged fish waste) | factor_not_in_database |  |  |  |  |

**Concept pairs (Experiment III.5)**: alkalineorganicmaterial + co-digestion: new_concept; alkalineorganicmaterial + continuous stirred tank reactor: new_concept; alkalineorganicmaterial + cow manure: new_concept; alkalineorganicmaterial + ensilagedfishwaste: new_concept; alkalineorganicmaterial + highfatsubstrate: new_concept; alkalineorganicmaterial + high protein substrate: new_concept; alkalineorganicmaterial + lag phase: new_concept; alkalineorganicmaterial + mesophilic condition: new_concept; alkalineorganicmaterial + mono-digestion: new_concept; alkalineorganicmaterial + slowly degradable substrate: new_concept; alkalineorganicmaterial + volatile solid reduction: new_concept; co-digestion + continuous stirred tank reactor: known (2013); co-digestion + cow manure: known (2006); co-digestion + ensilagedfishwaste: new_concept; co-digestion + highfatsubstrate: new_concept; co-digestion + high protein substrate: known (2020); co-digestion + lag phase: known (2012); co-digestion + mesophilic condition: known (2003); co-digestion + mono-digestion: known (2010); co-digestion + slowly degradable substrate: open; co-digestion + volatile solid reduction: known (2013); continuous stirred tank reactor + cow manure: known (2014); continuous stirred tank reactor + ensilagedfishwaste: new_concept; continuous stirred tank reactor + highfatsubstrate: new_concept; continuous stirred tank reactor + high protein substrate: open; continuous stirred tank reactor + lag phase: known (2011); continuous stirred tank reactor + mesophilic condition: known (2006); continuous stirred tank reactor + mono-digestion: known (2013); continuous stirred tank reactor + slowly degradable substrate: open; continuous stirred tank reactor + volatile solid reduction: known (2019); cow manure + ensilagedfishwaste: new_concept; cow manure + highfatsubstrate: new_concept; cow manure + high protein substrate: open; cow manure + lag phase: known (1991); cow manure + mesophilic condition: known (2011); cow manure + mono-digestion: known (2019); cow manure + slowly degradable substrate: open; cow manure + volatile solid reduction: known (2019); ensilagedfishwaste + highfatsubstrate: new_concept; ensilagedfishwaste + high protein substrate: new_concept; ensilagedfishwaste + lag phase: new_concept; ensilagedfishwaste + mesophilic condition: new_concept; ensilagedfishwaste + mono-digestion: new_concept; ensilagedfishwaste + slowly degradable substrate: new_concept; ensilagedfishwaste + volatile solid reduction: new_concept; highfatsubstrate + high protein substrate: new_concept; highfatsubstrate + lag phase: new_concept; highfatsubstrate + mesophilic condition: new_concept; highfatsubstrate + mono-digestion: new_concept; highfatsubstrate + slowly degradable substrate: new_concept; highfatsubstrate + volatile solid reduction: new_concept; high protein substrate + lag phase: open; high protein substrate + mesophilic condition: open; high protein substrate + mono-digestion: open; high protein substrate + slowly degradable substrate: open; high protein substrate + volatile solid reduction: open; lag phase + mesophilic condition: known (2016); lag phase + mono-digestion: known (2015); lag phase + slowly degradable substrate: confirmed (2026); lag phase + volatile solid reduction: confirmed (2026); mesophilic condition + mono-digestion: known (2019); mesophilic condition + slowly degradable substrate: open; mesophilic condition + volatile solid reduction: known (1999); mono-digestion + slowly degradable substrate: open; mono-digestion + volatile solid reduction: known (2020); slowly degradable substrate + volatile solid reduction: open

**Judges (mean)**: {"plausibility": 4.67, "novelty": 3.33, "specificity": 4.0, "relevance": 5.0, "useful": 1.0}

**Same question and run without the graph (agent_full_nograph)**

1. For lignocellulosic substrates like animal manure, applying a chemical pre-treatment (e.g., alkaline treatment with NaOH) will reduce the methane production lag phase and enhance the digestibility of the substrate compared to untreated substrate in batch anaerobic digestion at mesophilic temperatures (e.g., 37°C). — verdicts {'factor_not_in_database': 2}
2. Co-digestion of high-fat, high-protein substrates (e.g., fish waste) with an alkaline organic material (e.g., cow manure) will shorten the lag phase of methane production and prevent VFA accumulation compared to mono-digestion of the fatty substrate in batch anaerobic digestion at mesophilic temperatures. — verdicts {'factor_not_in_database': 2}
3. Supplementation with trace elements such as cobalt (0.1-0.5 mg/kg), nickel (1.6-3.0 mg/kg), and iron (0.3-0.6 g/kg) to a low-trace-element substrate will reduce the methane production lag phase by at least 15% and improve overall methane yield by 10-20% in batch anaerobic digestion at mesophilic temperatures. — verdicts {'threshold_or_optimum_claim': 2}

