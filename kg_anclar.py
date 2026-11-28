#!/usr/bin/env python3
"""Anchor knowledge-graph nodes to the verified database (ad-verifiable-db v1.0).

Each graph node can get one or more anchors:
  variable     one of the 42 database variables (methane yield -> bmp_ultimate_ml_g_vs, ph -> ph_initial, ...)
               strength "exact" (the node is the variable) or "related" (ph drop, volatile fatty acid accumulation)
  substrate    database substrates whose name contains the node words (wheat straw -> "Wheat straw, ground", ...)
               and the substrate class those substrates have in the database (majority >= 60 %);
               keyword rule for the class when no database substrate matches
  condition    temperature regime, reactor type, primary inhibitor or functional state of the database records
  treatment    pretreatment or additive family, found in the treatment label / substrate name of the records

Held-out studies (heldout.txt, and every study published in or after --heldout-year) are left out of all counts
and of anchor_map.json, so the checker never sees them.

Outputs in <graph>/anchors/ (graph = the fused graph folder, e.g. grafo_v1_fus):
  anchors.csv       one row per (node, anchor)
  anchor_map.json   node -> anchors with database ids (what the checker agent will use)
  anchor_audit.csv  stratified random sample of anchors to check (correct yes/no)
  stats.json        coverage of nodes and edges

Usage:
  python3 kg_anclar.py --graph grafo_v1_fus --db ../agriwaste_derivadas_20260919.db --heldout heldout.txt
"""
import argparse
import csv
import json
import random
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------- variables
# (regex on the node name, variable code). First match wins, so specific patterns go first.
VAR_RULES = [
    (r"(theoretical|stoichiometric) (bio)?methane (yield|potential)|buswell", "bmp_theoretical_elemental"),
    (r"(maximum |max |specific )?(methane|biogas) production rate|maximum methane production|\brmax\b", "bmp_rmax_ml_g_vs_d"),
    (r"(bio)?methane (yield|potential)|biochemical methane potential|^bmp\b|methane production potential|"
     r"specific methane production|ultimate methane|^(cumulative )?methane production$", "bmp_ultimate_ml_g_vs"),
    (r"\blag (phase|time)\b", "bmp_lag_days"),
    (r"methane (content|concentration|percentage|fraction)|biogas composition|biogas quality", "ch4_content_pct"),
    (r"carbon dioxide (content|concentration|percentage|fraction)", "co2_content_pct"),
    (r"volatile solid (removal|reduction|destruction|degradation|loss)", "vs_removal_pct"),
    (r"chemical oxygen demand (removal|reduction)", "cod_removal_pct"),
    (r"^(total )?volatile solid$|volatile solid content|volatile solid to total solid", "vs_pct"),
    (r"^(total )?solid$|^total solid|dry matter|^dry weight$", "ts_pct"),
    (r"c/n ratio|carbon to nitrogen|carbon-to-nitrogen|carbon/nitrogen", "cn_ratio"),
    (r"inoculum to substrate|substrate to inoculum|inoculum-to-substrate|substrate-to-inoculum|\bi/s\b|\bs/i\b|\bisr\b", "isr"),
    (r"hydraulic retention time|^retention time$|\bhrt\b", "hrt_days"),
    (r"organic loading rate|^loading rate$|\bolr\b", "olr"),
    (r"free ammonia", "fan_reported_mg_l"),
    (r"total ammoni|ammonia nitrogen|ammonium nitrogen|ammonium-nitrogen|ammoniacal|^ammoni(a|um)$|^nh4|\btan\b", "tan_mg_l"),
    (r"kjeldahl", "tkn_g_l"),
    (r"inhibition threshold|inhibitory threshold|threshold of inhibition", "inhibition_threshold"),
    (r"^acetate$|^acetic acid$|^acetate (accumulation|level)$", "vfa_acetic_mg_l"),
    (r"^propionate$|^propionic acid$|^propionate (accumulation|level)$", "vfa_propionic_mg_l"),
    (r"volatile fatty acid|\bvfa\b", "vfa_total_mg_l"),
    (r"alkalinity|buffering capacity|buffer capacity", "alkalinity_mg_caco3_l"),
    (r"chemical oxygen demand|\bcod\b", "cod_g_l"),
    (r"^(acid[- ]insoluble |klason )?lignin$|lignin content", "lignin_pct"),
    (r"^hemicellulose$", "hemicellulose_pct"),
    (r"^cellulose$", "cellulose_pct"),
    (r"^(crude )?protein$", "protein_pct"),
    (r"^(lipid|fat|crude fat|crude lipid)$", "lipid_pct"),
    (r"^(carbohydrate|total carbohydrate)$", "carbohydrate_pct"),
    (r"^nitrogen$|nitrogen content", "N_pct"),
    (r"^sulfur$|sulfur content", "S_pct"),
    (r"^phosphorus$", "P_pct"),
    (r"biodegradability", "biodegradability_apparent"),
    (r"\bph\b(?! meter| electrode| probe| analy)", "ph_initial"),
    (r"(?<!pretreatment )(?<!pyrolysis )(?<!pyrolysi )temperature(?! pretreatment)", "temperature_c"),
]
VAR_SKIP_TYPES = {"method", "microorganism", "inoculum", "reactor_or_process"}
PREFIX_OK = {"total", "initial", "final", "specific", "ultimate", "cumulative", "experimental", "actual", "average",
             "maximum", "overall", "net", "measured", "reported", "mean", "operating", "digestion", "reactor"}
SUFFIX_OK = {"value", "values", "content", "concentration", "level"}
RELATED_ONLY = r"^(cumulative )?methane production$|biogas|pathogen"     # volume, not per g VS; biogas is not methane
COMPOSITION = {"lignin_pct", "hemicellulose_pct", "cellulose_pct", "protein_pct", "lipid_pct", "carbohydrate_pct",
               "vfa_acetic_mg_l", "vfa_propionic_mg_l", "N_pct", "S_pct", "P_pct"}

# ---------------------------------------------------------------- substrates
GENERIC_SUBSTRATE = {"substrate", "biomass", "feedstock", "organic matter", "organic waste", "waste", "residue",
                     "co-substrate", "organic substrate", "mixture", "feed", "raw material", "material", "organic material",
                     "agricultural waste", "agricultural residue", "organic fraction", "solid waste", "wastewater",
                     "organic solid waste", "substrate type", "biodegradable waste", "organic compound", "sludge",
                     "lignocellulosic biomass", "energy crop", "crop residue", "by-product", "byproduct", "plant biomass"}
CLASS_KEYWORDS = [  # used only when no database substrate matches
    (r"manure|slurry|dung|fece|faece|droppings|poultry litter|chicken litter", "manure_slurry"),
    (r"straw|stover|bagasse|husk|hull|\bwood|sawdust|grass|hay\b|lignocellul|switchgrass|miscanthus|corncob|corn cob|"
     r"bran\b|stalk|leaf|leaves|pruning|sisal|hemp|reed|bamboo|paper|cardboard", "lignocellulosic"),
    (r"\bfat\b|\boil\b|grease|lipid|tallow|fog\b|olive mill", "lipid_rich"),
    (r"slaughterhouse|blood|\bfish|casein|protein|meat|feather|gelatin|offal|carcass", "protein_rich"),
    (r"food waste|kitchen|household|municipal|restaurant|canteen", "mixed_complex"),
    (r"fruit|vegetable|peel|pomace|starch|sugar|glucose|molasses|potato|silage|beet|cassava|"
     r"whey|bread|bakery|rice\b|maize\b|corn\b|cereal|vinasse|juice", "carbohydrate_rich"),
]

# ---------------------------------------------------------------- conditions and treatments
TEMP_RULES = [(r"thermophil", "thermophilic"), (r"mesophil", "mesophilic"), (r"psychrophil", "psychrophilic")]
REACTOR_RULES = [(r"continuous(ly)? stirred|\bcstr\b", "CSTR"), (r"semi[- ]?continuous", "semi_continuous"),
                 (r"plug[- ]?flow", "plug_flow"), (r"\bbatch\b", "batch"), (r"covered lagoon", "covered lagoon")]
INHIBITOR_RULES = [("ammonia", r"ammoni|\btan\b|\bfan\b", r"ammon|tan\b|\bfan\b|free ammonia"),
                   ("vfa", r"volatile fatty acid|\bvfa\b|propionate accumulation|acetate accumulation|acidification",
                    r"vfa|propionic|organic_overload"),
                   ("lcfa", r"long[- ]chain fatty acid|\blcfa\b", r"lcfa|long-chain"),
                   ("salt", r"\bsalt|sodium|nacl|salinity", r"nacl|salt|sodium"),
                   ("antibiotic", r"antibiotic|tetracycline|sulfonamide", r"tetracycline|antibiotic"),
                   ("temperature_shock", r"temperature shock", r"temperature")]
STATE_RULES = [(r"process failure|(process|digester|reactor|system|methanogenesis) collapse|collapse of (the )?(process|digester|reactor|methanogen)|souring|digester failure", ("collapsed", "inhibited")),
               (r"\binhibition\b|inhibited|stressed|instability|process imbalance", ("inhibited", "stressed")),
               (r"process stability|stable operation|stable process|^stability$", ("stable",))]
TREATMENT_FAMILIES = [  # (family, regex on the graph node, regex on database labels)
    ("steam_explosion", r"steam explosion|steam-explosion", r"steam[- ]?explo|\bse\b"),
    ("thermal", r"thermal|hydrothermal|autoclav|heat treatment|hot water|liquid hot water|thermo-",
     r"therm|autoclav|hot water|\blhw\b|heat[- ]treat|\d{2,3} ?°c,? \d+ ?(min|h)"),
    ("alkaline", r"alkal|naoh|sodium hydroxide|koh|ca oh 2|calcium hydroxide|\blime|ammonia pretreatment|ammonia fiber",
     r"naoh|koh|ca\(oh\)|alkal|lime|\bnaoh\b|ammonia fiber|afex"),
    ("acid", r"acid pretreatment|acid hydrolysis|acid treatment|h2so4|hcl|sulfuric acid|dilute acid|phosphoric acid|h3po4",
     r"h2so4|hcl|h3po4|acid[- ]?(pre)?treat|dilute acid|sulfuric"),
    ("enzymatic", r"enzym|cellulase|xylanase|laccase", r"enzym|cellulase|xylanase|laccase"),
    ("biological", r"biological pretreatment|fung|white rot|white-rot|microbial pretreatment|bioaugmentation",
     r"fung|white[- ]?rot|biolog|bescii|bioaug"),
    ("ultrasound", r"ultraso|sonicat", r"ultraso|sonicat"),
    ("microwave", r"microwave", r"microwave"),
    ("mechanical", r"mechanical|milling|grinding|chopping|extrusion|particle size|size reduction|comminution",
     r"mill|grind|chopp|extru|particle size|mechanical|\bmm\b"),
    ("ensiling", r"ensil|silage", r"silage|ensil"),
    ("oxidative", r"ozon|peroxide|h2o2|fenton|oxidative", r"ozon|peroxide|h2o2|fenton"),
    ("biochar", r"biochar", r"biochar"),
    ("conductive_carbon", r"activated carbon|granular activated|graphene|carbon cloth|conductive material|carbon nanotube",
     r"activated carbon|\bgac\b|\bpac\b|graphene|carbon cloth|nanotube"),
    ("nanoparticles", r"nanopart|ionp", r"nanopart|ionp|\bnps?\b"),
    ("trace_elements", r"trace element|trace metal|cobalt|nickel|selenium|molybden|\biron\b|^fe\b|magnetite|zero[- ]valent|^ni$|^co$|^se$|^mo$",
     r"trace|cobalt|nickel|selen|molybd|\bfe\b|iron|magnetite|zero[- ]valent|\bzvi\b|fecl"),
]
TREATMENT_TYPES = {"pretreatment", "additive", "other", "method", "operating_condition"}

HELDOUT_NOTE = "held-out studies excluded"


def words(s):
    return [w for w in re.split(r"[^a-z0-9/+]+", s.lower()) if w]


def sing(w):
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is", "as")):
        return w[:-1]
    return w


def norm_words(s):
    s = re.sub(r"^[a-z]{2,5}-[a-z]{2,5}-\d+\s*\|", " ", s.lower())       # LAL-CER-010 | Maize | ...
    return [sing(w) for w in words(s)]


def head_words(s):
    """Main phrase of a database substrate name: before '(', '+', ',', ' and ', ' with ', ' mixture', ':'"""
    s = re.sub(r"^[a-z]{2,5}-[a-z]{2,5}-\d+\s*\|", " ", s.lower())
    s = re.split(r"\(|\+|,|;|:|\||\band\b|\bwith\b|\bmixture\b|\bco-digest|\bspiked\b", s)[0]
    return [sing(w) for w in re.split(r"[^a-z0-9/]+", s) if w]


def contains_seq(hay, needle):
    n = len(needle)
    return n > 0 and any(hay[i:i + n] == needle for i in range(len(hay) - n + 1))


def core_name(name):
    ws = name.split()
    while len(ws) > 1 and ws[0] in PREFIX_OK:
        ws = ws[1:]
    while len(ws) > 1 and ws[-1] in SUFFIX_OK:
        ws = ws[:-1]
    return " ".join(ws)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="grafo_v1_fus")
    ap.add_argument("--db", default="../agriwaste_derivadas_20260919.db")
    ap.add_argument("--heldout", default="heldout.txt")
    ap.add_argument("--heldout-year", type=int, default=2025)
    ap.add_argument("--audit", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    g = Path(a.graph)
    out = g / "anchors"
    out.mkdir(exist_ok=True)

    # ------------------------------------------------------------ database
    con = sqlite3.connect(a.db)
    q = lambda s, *p: con.execute(s, p).fetchall()
    held_dois = set()
    if Path(a.heldout).exists():
        held_dois = {l.strip().lower() for l in open(a.heldout) if l.strip() and not l.startswith("#")}
    held = {sid for sid, doi, yr in q("select id, doi, year from studies")
            if (doi or "").lower() in held_dois or (yr or 0) >= a.heldout_year}
    recs = {}
    for rid, sid, subid, lab, cos, ino, rt, tr, fs, inh in q(
            "select id, study_id, substrate_id, treatment_label, co_substrate, inoculum, reactor_type, "
            "temperature_regime, functional_state, primary_inhibitor from residue_records"):
        if sid in held:
            continue
        recs[rid] = dict(study=sid, sub=subid, label=lab or "", cos=cos or "", ino=ino or "", reactor=rt or "",
                         temp=tr or "", state=fs or "", inhib=inh or "")
    var_id = {code: vid for vid, code in q("select id, code from variables")}
    var_label = dict(q("select code, label from variables"))
    meas = defaultdict(list)                      # record -> [(variable code, derived)]
    for rid, code, der in q("select m.record_id, v.code, m.is_derived from measurements m join variables v on v.id = m.variable_id"):
        if rid in recs:
            meas[rid].append((code, der))
    var_n = Counter(); var_studies = defaultdict(set)
    derived_only = {c for (c,) in q("select code from variables where variable_group = 'derived'")}
    for rid, ms in meas.items():
        for code, der in ms:
            if not der or code in derived_only:
                var_n[code] += 1; var_studies[code].add(recs[rid]["study"])
    classes = dict(q("select id, name from substrate_classes"))
    subs = {sid: dict(name=n, cls=classes.get(c, "unknown"), words=norm_words(n), head=head_words(n))
            for sid, n, c in q("select id, name, substrate_class_id from substrates")}
    sub_recs = defaultdict(list)
    for rid, r in recs.items():
        sub_recs[r["sub"]].append(rid)
    for rid, r in recs.items():
        r["text"] = " ".join([subs[r["sub"]]["name"], r["label"], r["cos"]]).lower()
        r["bmp"] = sum(1 for c, d in meas[rid] if c == "bmp_ultimate_ml_g_vs" and not d)
    print(f"database: {len(recs)} records in {len({r['study'] for r in recs.values()})} studies "
          f"({len(held)} held-out studies left out); {sum(var_n.values())} measurements usable (non-derived; derived only for derived variables)")

    # ------------------------------------------------------------ graph
    nodes = list(csv.DictReader(open(g / "nodes.csv", encoding="utf-8")))
    anchors = []                                  # dicts
    amap = defaultdict(lambda: defaultdict(list))

    def add(node, kind, target, strength, method, rids, detail, ids=None):
        rids = set(rids)
        anchors.append(dict(node=node["node"], type=node["type"], n_docs=int(node["n_docs"]), kind=kind, target=target,
                            strength=strength, method=method, n_records=len(rids),
                            n_studies=len({recs[r]["study"] for r in rids}), detail=detail))
        amap[node["node"]][kind].append(dict(target=target, strength=strength, method=method,
                                             **({"ids": sorted(ids)} if ids else {}), records=len(rids)))

    for nd in nodes:
        name, typ = nd["node"], nd["type"]
        # variables
        if typ not in VAR_SKIP_TYPES and not re.search(r"pathogen", name):
            for pat, code in VAR_RULES:
                if re.search(pat, name):
                    core = core_name(name)
                    m = re.search(pat, core)
                    exact = bool(m) and m.group(0).strip() == core and not re.search(RELATED_ONLY, name)
                    if typ in ("substrate", "co_substrate", "additive") and code in COMPOSITION:
                        exact = False
                    rids = [rid for rid, ms in meas.items() if any(c == code and (not d or c in derived_only) for c, d in ms)]
                    add(nd, "variable", code, "exact" if exact else "related", "name_rule", rids,
                        f"{var_label[code]}; {var_n[code]} measurements, {len(var_studies[code])} studies")
                    break
        # substrates
        if typ in ("substrate", "co_substrate") and name not in GENERIC_SUBSTRATE and len(name) > 2:
            nw = [sing(w) for w in re.split(r"[^a-z0-9/]+", name) if w]
            # the node words must end the main phrase of the database name (wheat straw -> "Steam-exploded wheat straw")
            hit = [sid for sid, s in subs.items() if sub_recs.get(sid) and len(s["head"]) >= len(nw)
                   and s["head"][-len(nw):] == nw and s["head"][-len(nw) - 1:-len(nw)] != ["guinea"] and not (re.search(r"digestate|inocul", s["name"].lower())
                                                           and not re.search(r"digestate|inocul", name))]
            if hit:
                rids = [r for sid in hit for r in sub_recs[sid]]
                cc = Counter(subs[recs[r]["sub"]]["cls"] for r in rids)
                cls, k = cc.most_common(1)[0]
                share = k / sum(cc.values())
                ex = "; ".join(sorted({subs[s]["name"] for s in hit})[:4])
                add(nd, "substrate", "db_substrates", "exact" if len(hit) <= 3 else "related", "db_name", rids,
                    f"{len(hit)} database substrates, e.g. {ex}", ids=hit)
                if share >= 0.6 and cls != "unknown" and sum(cc.values()) >= 3:
                    add(nd, "substrate_class", cls, f"{share:.0%}", "db_majority", rids, f"class shares {dict(cc)}")
            else:
                for pat, cls in CLASS_KEYWORDS:
                    if re.search(pat, name) and not re.search(r"mixture|mixing|including|supplemented|co-digest|together with", name):
                        rids = [r for r in recs if subs[recs[r]["sub"]]["cls"] == cls]
                        add(nd, "substrate_class", cls, "keyword", "keyword", rids, f"no database substrate named '{name}'")
                        break
        # conditions
        if typ != "microorganism":
            for pat, val in TEMP_RULES:
                if re.search(pat, name) and not re.search(r"\b[a-z] thermophil|methano|bacter|bioaugment|archae|culture|consorti", name):
                    rids = [r for r, x in recs.items() if x["temp"].startswith(val)]
                    add(nd, "temperature_regime", val, "exact", "name_rule", rids, "residue_records.temperature_regime")
                    break
            if typ in ("reactor_or_process", "operating_condition", "method", "other"):
                for pat, val in REACTOR_RULES:
                    if re.search(pat, name):
                        rids = [r for r, x in recs.items() if x["reactor"].startswith(val)]
                        add(nd, "reactor_type", val, "exact", "name_rule", rids, "residue_records.reactor_type")
                        break
            if typ in ("inhibitor", "operating_condition", "property", "outcome", "other"):
                for fam, pat, dbpat in INHIBITOR_RULES:
                    if re.search(pat, name) and (typ == "inhibitor" or re.search(r"inhibit|toxic|accumul", name)):
                        rids = [r for r, x in recs.items() if re.search(dbpat, x["inhib"].lower())]
                        add(nd, "primary_inhibitor", fam, "exact", "name_rule", rids, "residue_records.primary_inhibitor")
                        break
                for pat, vals in STATE_RULES:
                    if re.search(pat, name):
                        rids = [r for r, x in recs.items() if x["state"] in vals]
                        add(nd, "functional_state", "/".join(vals), "related", "name_rule", rids,
                            "residue_records.functional_state")
                        break
        # pretreatments and additives
        if typ in TREATMENT_TYPES or typ == "pretreatment":
            if typ != "pretreatment" and typ != "additive" and not re.search(r"pretreat|treatment|addition|supplement", name):
                continue
            if re.search(r"buffer|coagulant|fertili|reagent|standard|kit\b|medium", name):
                continue
            for fam, pat, dbpat in TREATMENT_FAMILIES:
                if re.search(pat, name):
                    rids = [r for r, x in recs.items() if re.search(dbpat, x["text"])]
                    studies = {recs[r]["study"] for r in rids}
                    add(nd, "treatment", fam, "exact" if typ in ("pretreatment", "additive") else "related",
                        "label_text", rids, f"{len(rids)} records with '{fam}' in label/substrate, {len(studies)} studies")
                    break

    # ------------------------------------------------------------ outputs
    cols = ["anchor_id", "node", "type", "n_docs", "kind", "target", "strength", "method", "n_records", "n_studies", "detail"]
    for i, an in enumerate(anchors, 1):
        an["anchor_id"] = f"A{i:05d}"
    with open(out / "anchors.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(anchors)
    json.dump({"note": HELDOUT_NOTE, "heldout_study_ids": sorted(held), "nodes": amap},
              open(out / "anchor_map.json", "w"), indent=1)

    # stratified audit sample
    rng = random.Random(a.seed)
    strata = defaultdict(list)
    for an in anchors:
        k = an["kind"] if an["kind"] in ("substrate", "substrate_class", "treatment") else (
            f"variable_{an['strength']}" if an["kind"] == "variable" else "condition")
        if an["kind"] == "substrate_class":
            k += "_keyword" if an["method"] == "keyword" else "_db"
        strata[k].append(an)
    quota = {"variable_exact": .22, "variable_related": .18, "substrate": .2, "substrate_class_db": .1,
             "substrate_class_keyword": .08, "condition": .1, "treatment": .12}
    sample = []
    for k, f in quota.items():
        pool = strata.get(k, [])
        sample += [dict(an, stratum=k) for an in rng.sample(pool, min(len(pool), round(f * a.audit)))]
    with open(out / "anchor_audit.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["anchor_id", "stratum", "node", "type", "kind", "target", "strength", "detail", "correct (yes/no)", "note"])
        for an in sample:
            w.writerow([an["anchor_id"], an["stratum"], an["node"], an["type"], an["kind"], an["target"], an["strength"],
                        an["detail"], "", ""])

    # coverage
    anchored = {an["node"] for an in anchors}
    strong = {an["node"] for an in anchors if an["strength"] not in ("related", "keyword")}
    ndocs = {nd["node"]: int(nd["n_docs"]) for nd in nodes}
    by_type = defaultdict(lambda: [0, 0])
    for nd in nodes:
        by_type[nd["type"]][0] += 1; by_type[nd["type"]][1] += nd["node"] in anchored
    edges = list(csv.DictReader(open(g / "edges.csv", encoding="utf-8")))
    QUANT = {"increases", "decreases", "improves", "inhibits", "produces", "causes", "affects", "correlates_with"}
    both = sum(e["source"] in anchored and e["target"] in anchored for e in edges)
    one = sum(e["source"] in anchored or e["target"] in anchored for e in edges)
    qe = [e for e in edges if e["relation"] in QUANT]
    qboth = sum(e["source"] in anchored and e["target"] in anchored for e in qe)
    var_links = Counter(an["target"] for an in anchors if an["kind"] == "variable")
    stats = {
        "database": {"records_used": len(recs), "studies_used": len({r['study'] for r in recs.values()}),
                     "heldout_studies_excluded": len(held)},
        "nodes": len(nodes), "nodes_anchored": len(anchored), "nodes_anchored_strong": len(strong),
        "mentions_share_anchored": round(sum(ndocs[n] for n in anchored) / sum(ndocs.values()), 3),
        "nodes_in_2plus_docs_anchored": f"{sum(1 for n in anchored if ndocs[n] >= 2)}/{sum(1 for v in ndocs.values() if v >= 2)}",
        "anchors_by_kind": dict(Counter(an["kind"] for an in anchors)),
        "anchors_by_kind_strength": dict(Counter(f"{an['kind']}:{an['strength'] if an['kind'] != 'substrate_class' else an['method']}" for an in anchors)),
        "by_node_type": {t: f"{v[1]}/{v[0]}" for t, v in sorted(by_type.items(), key=lambda x: -x[1][0])},
        "edges": len(edges), "edges_both_ends_anchored": both, "edges_one_end_anchored": one,
        "effect_edges": len(qe), "effect_edges_both_ends_anchored": qboth,
        "graph_nodes_per_variable": dict(var_links.most_common()),
        "variables_without_graph_node": sorted(set(var_id) - set(var_links)),
        "audit_sample": len(sample),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"\nwritten: {out}/anchors.csv, anchor_map.json, anchor_audit.csv, stats.json")


if __name__ == "__main__":
    main()
