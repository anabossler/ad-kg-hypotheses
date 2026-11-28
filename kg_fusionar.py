"""Merge equivalent nodes and normalise relations of the anaerobic-digestion graph (no API calls).

  python3 kg_fusionar.py --graph grafo_v1                       # lexical rules only
  python3 kg_fusionar.py --graph grafo_v1 --embed st            # + candidate pairs by meaning (sentence-transformers)
  python3 kg_fusionar.py --graph grafo_v1 --embed st --tau 0.90 # + apply semantic merges above the chosen threshold

Stage 1, lexical (deterministic, every merge is written to merges.csv with its rule):
  acronym   "volatile fatty acids (VFAs)", "VFAs", "VFA" -> volatile fatty acid; CH4 -> methane, ... (curated list
            plus acronyms defined in the node names themselves); only upper-case tokens are expanded
  synonym   acetic acid -> acetate, sulphate -> sulfate, fibre -> fiber, ...
  value     numbers moved out of the name: "OLR of 4.5 kg m-3 d-1" -> organic loading rate (value kept)
  modifier  leading high/higher/low/lower/increased/... removed and kept as a qualifier; for a target node
            after produces/causes/other, a comparative turns the relation into increases / decreases
  measure   trailing concentration/level/content/amount removed ("ammonia concentration" -> ammonia)
  process   trailing "process" removed when the rest is a node of its own ("AD process" -> anaerobic digestion)
  plural    singular form, without breaking taxa (Firmicutes, Clostridiales stay as they are)
  spelling  spaces and hyphens ignored when comparing ("pre-treatment" = "pretreatment")
Stage 2, semantic (optional): nearest neighbours by embedding; a pair is a candidate only if it passes guards
  (no opposite terms such as mesophilic/thermophilic, same numbers, not two different organisms);
  merge_candidates.csv holds a sample per similarity band to be judged by hand (column same: yes/no);
  with --tau the pairs above the threshold are merged into the most frequent node (no chains).
Relations: the model's own verbs (relation_raw) are mapped to the controlled list; "affects" (unsigned effect)
  is added; X uses/contains/includes Y are turned around.
"""
import argparse, collections, csv, json, math, random, re, sys, unicodedata
from pathlib import Path

CURATED = {  # acronym / formula -> expansion (expanded only where the original token is upper case or a formula)
    "ad": "anaerobic digestion", "acod": "anaerobic co-digestion", "vfa": "volatile fatty acid",
    "lcfa": "long chain fatty acid", "bmp": "biochemical methane potential", "olr": "organic loading rate",
    "hrt": "hydraulic retention time", "srt": "solids retention time", "ts": "total solid", "vs": "volatile solid",
    "cod": "chemical oxygen demand", "scod": "soluble chemical oxygen demand", "tcod": "total chemical oxygen demand",
    "tan": "total ammonia nitrogen", "fan": "free ammonia nitrogen", "diet": "direct interspecies electron transfer",
    "iht": "interspecies hydrogen transfer", "gac": "granular activated carbon", "uasb": "upflow anaerobic sludge blanket",
    "cstr": "continuously stirred tank reactor", "ofmsw": "organic fraction of municipal solid waste",
    "msw": "municipal solid waste", "fw": "food waste", "was": "waste activated sludge", "isr": "inoculum to substrate ratio",
    "saob": "syntrophic acetate oxidizing bacteria", "srb": "sulfate reducing bacteria", "tvfa": "total volatile fatty acid",
    "ch4": "methane", "co2": "carbon dioxide", "h2": "hydrogen", "h2s": "hydrogen sulfide", "nh3": "ammonia",
    "nh4": "ammonium", "o2": "oxygen", "c/n": "c/n ratio", "anmbr": "anaerobic membrane bioreactor",
    "wwtp": "wastewater treatment plant", "ww": "wastewater", "sma": "specific methanogenic activity",
}
SYNONYMS = [(r"\bacetic acid\b", "acetate"), (r"\bpropionic acid\b", "propionate"), (r"\bbutyric acid\b", "butyrate"),
            (r"\bvaleric acid\b", "valerate"), (r"\bcaproic acid\b", "caproate"), (r"\blactic acid\b", "lactate"),
            (r"\bformic acid\b", "formate"), (r"sulph", "sulf"), (r"\bfibre", "fiber"), (r"\bcarbon dioxide gas\b", "carbon dioxide"),
            (r"\bmethane gas\b", "methane"), (r"\bbio-?gas\b", "biogas"), (r"\bco-?digestion\b", "co-digestion")]
POS = {"higher", "increased", "enhanced", "improved", "greater", "better", "elevated", "more", "increasing", "raised"}
NEG = {"lower", "reduced", "decreased", "less", "diminished", "poorer", "decreasing", "declining"}
ABS = {"high", "highest", "low", "lowest", "maximum", "minimum", "max", "min", "excessive", "poor", "good", "optimal", "optimum"}
FIXED_AFTER = {"performance", "voltage", "pressure", "rate", "strength", "throughput", "resolution", "density", "molecular"}
WRAP_PREFIX = [  # "<prefix> of X" / "X <suffix>" -> X, the prefix kept as a qualifier
    ("increase", "+"), ("increases", "+"), ("increase in", "+"), ("increase of", "+"), ("enhancement of", "+"),
    ("decrease", "-"), ("decrease in", "-"), ("decrease of", "-"), ("reduction", "-"), ("reduction in", "-"), ("reduction of", "-"),
    ("addition of", "addition"), ("supplementation of", "addition"), ("dosing of", "addition"),
    ("relative abundance of", "abundance"), ("abundance of", "abundance"), ("prevalence of", "abundance"),
    ("numbers of", "abundance"), ("number of", "abundance")]
WRAP_SUFFIX = {"addition": "addition", "supplementation": "addition", "dosing": "addition", "abundance": "abundance"}
MEASURE = {"concentration", "concentrations", "level", "levels", "content", "contents", "amount", "amounts"}
TAXON_SUFFIX = ("ales", "etes", "utes", "aceae", "ota", "eae", "obia", "idia")
CONTRAST = [{"mesophilic", "thermophilic", "psychrophilic", "hyperthermophilic"}, {"acid", "alkaline", "alkali", "basic"},
            {"aerobic", "anaerobic"}, {"before", "after"}, {"with", "without"}, {"raw", "untreated", "pretreated", "treated"},
            {"total", "free", "soluble", "particulate", "dissolved"}, {"dry", "wet"}, {"initial", "final"},
            {"batch", "continuous", "semi-continuous"}, {"hydrogenotrophic", "acetoclastic", "aceticlastic", "methylotrophic"},
            {"single", "two", "two-stage", "single-stage", "mono"}, {"mesophilic", "thermophilic"},
            {"cattle", "cow", "dairy", "pig", "swine", "poultry", "chicken", "sheep", "goat", "horse"},
            {"acetate", "propionate", "butyrate", "valerate", "formate", "lactate", "caproate"},
            {"methane", "hydrogen", "carbon", "nitrogen", "oxygen", "sulfur"}]
RELATIONS = ["increases", "decreases", "inhibits", "improves", "causes", "requires", "produces", "consumes", "is_a",
             "part_of", "used_for", "measured_by", "has_property", "correlates_with", "compared_with", "affects", "other"]
REL_MAP = {
    "increases": "enhances enhance promotes promote accelerates stimulates facilitates increased increase boosts raises elevates favors favours",
    "decreases": "reduces reduce removes lowers mitigates decreased decrease diminishes minimizes alleviates attenuates avoids",
    "inhibits": "prevents hinders limits restricts suppresses impairs hampers blocks retards inhibited",
    "affects": "affects influences determines impacts controls regulates modulates changes governs",
    "causes": "leads_to leads to results_in results in induces triggers",
    "produces": "provides releases generates yields forms converted_into converted_to achieves",
    "part_of": "involved_in contributes_to contributes plays_a_role_in participates_in responsible_for",
    "measured_by": "calculated_by measured_using determined_by analyzed_by",
    "correlates_with": "indicates associated_with related_to linked_to",
    "used_for": "used_for used for",
}
REL_MAP = {v: k for k, vs in REL_MAP.items() for v in vs.split()} | {"leads to": "causes", "results in": "causes", "used for": "used_for"}
REVERSE_PART = {"contains", "includes", "composed_of", "comprises", "consists_of"}
USE_VERBS = {"uses", "utilizes", "degrades", "ferments", "oxidizes", "metabolizes", "converts", "convert"}


def norm(s):
    s = unicodedata.normalize("NFKC", s or "").lower().replace("−", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s%./+-]", " ", s)).strip()


def singular(w):
    if w in ("gases", "species", "series"):
        return {"gases": "gas"}.get(w, w)
    if w.endswith(TAXON_SUFFIX) or len(w) <= 4 or not w.endswith("s") or w.endswith(("ss", "us", "is", "as", "ys")) or (w.endswith("os") and w not in ("ratios", "scenarios")):
        return {"gases": "gas", "species": "species", "series": "series"}.get(w, w)
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith(("sses", "xes", "ches", "shes")):
        return w[:-2]
    return w[:-1]


def learn_acronyms(labels):
    """'volatile fatty acids (VFAs)' -> vfa: volatile fatty acid, when the letters match the initials."""
    found = collections.defaultdict(collections.Counter)
    for lab in labels:
        for m in re.finditer(r"([A-Za-z][A-Za-z\- ]{3,80}?)\s*\(([A-Z][A-Za-z0-9]{1,8}?)s?\)", lab or ""):
            words, ab = m.group(1).lower().replace("-", " ").split(), m.group(2).lower()
            for k in range(len(ab), 0, -1):
                cand = words[-k:] if k <= len(words) else None
                if cand and "".join(w[0] for w in cand) == ab:
                    found[ab][" ".join(singular(w) for w in cand)] += 1
                    break
    return {ab: c.most_common(1)[0][0] for ab, c in found.items() if len(ab) >= 3 and c.most_common(1)[0][1] >= 1}


def canon(label, key, acr, rules, ntype=""):
    """Return (canonical name, qualifier) and record the rules applied."""
    lab = unicodedata.normalize("NFKC", label or key)
    lab = re.sub(r"\(([A-Z][A-Za-z0-9]{1,8}?)s?\)", lambda m: " " if m.group(1).lower() in acr or m.group(1).lower() in CURATED else m.group(0), lab)
    value = None
    m0 = re.match(r"\s*(\d+(?:[.,]\d+)?\s*%)\s+(?=[A-Za-z])", lab)                   # "6% NaOH pretreatment"
    if m0:
        value = m0.group(1); lab = lab[m0.end():]; rules.add("value")
    if lab != (label or key):
        rules.add("acronym")
    toks_orig = re.findall(r"[A-Za-z0-9\u0370-\u03ff+/\-]+(?:[.,]\d+)*", lab)
    out = []
    for t in toks_orig:
        tl = t.lower()
        base = tl[:-1] if re.fullmatch(r"[A-Z0-9]{2,}s", t) else tl        # VFAs -> vfa
        is_acr = t.isupper() or bool(re.search(r"\d", t)) or re.fullmatch(r"[A-Z0-9]{2,}s", t)
        if is_acr and (base in CURATED or base in acr):
            out.append(CURATED.get(base) or acr[base]); rules.add("acronym")
        else:
            out.append(tl)
    ws = " ".join(out).split()                                            # "C/N ratio ratios" -> "c/n ratio"
    s = " ".join(w for i, w in enumerate(ws) if i == 0 or singular(w) != singular(ws[i - 1]))
    s = norm(s)
    for pat, rep in SYNONYMS:
        s2 = re.sub(pat, rep, s)
        if s2 != s:
            rules.add("synonym"); s = s2
    # numeric values out of the name
    m = re.search(r"\s(?:of|at|=|was|were|with|to|from|by|about|approx)\s+[<>~]?\s*\d", s) or \
        re.search(r"\s[<>~]?\d+(?:[.,]\d+)?\s*(?:%|c\b|k\b|mg|g\b|kg|l\b|ml|m3|mm|mol|mmol|d\b|day|h\b|hr|min|rpm|ppm|kpa|bar|mj|kwh)", s) or \
        re.match(r"(ph)\s+\d", s) and re.search(r"\s\d", s)
    if m and len(re.sub(r"[^a-z]", "", s[:m.start()])) >= 2 and not re.search(r"\b(?:than|between|above|below)$", s[:m.start()].strip()):
        value = ((value + " ") if value else "") + s[m.start():].strip(); s = s[:m.start()].strip(); rules.add("value")
    # leading modifiers
    qual = []
    toks = s.split()
    while len(toks) > 1 and toks[0] in POS | NEG | ABS and toks[1] not in FIXED_AFTER | {"and", "or"} and "than" not in toks and s not in acr.values() and s not in CURATED.values():
        qual.append(toks.pop(0))
    if qual:
        rules.add("modifier")
    for pre, q in sorted(WRAP_PREFIX, key=lambda x: -len(x[0])):     # "addition of biochar" -> biochar (+ qualifier)
        pt = pre.split()
        if len(toks) > len(pt) and toks[:len(pt)] == pt:
            toks = toks[len(pt):]; qual.append({"+": "higher", "-": "lower"}.get(q, q)); rules.add("wrapper"); break
    if len(toks) > 1 and toks[-1] in WRAP_SUFFIX:
        qual.append(WRAP_SUFFIX[toks.pop()]); rules.add("wrapper")
    toks = [t for t in toks if t not in ("sp", "spp", "sp.", "spp.")] or toks
    # trailing measure words
    if len(toks) > 1 and toks[-1] in MEASURE and not re.search(r"(?:ic|al|ous|ive|ary|ble)$", toks[-2]):
        toks.pop(); rules.add("measure")
        if len(toks) > 1 and toks[-1] == "of":
            toks.pop()
    if len(toks) > 2 and toks[0] in MEASURE and toks[1] == "of":
        toks = toks[2:]; rules.add("measure")
    while len(toks) > 1 and toks[0] in {"the", "a", "an", "of", "for", "to", "in", "and", "or"}:
        toks.pop(0)
    if toks and ntype != "microorganism":
        w = singular(toks[-1])
        if w != toks[-1]:
            toks[-1] = w; rules.add("plural")
    return " ".join(toks) or norm(label or key), qual, value


BAG_STOP = {"of", "the", "for", "in", "to", "with", "on", "by", "from", "at", "into"}
BAG_NEUTRAL = {"value", "values", "process", "processes", "system", "systems", "technique", "techniques",
               "very", "overall", "important", "significant"}
BAG_SUFFIX = (("ization", "iz"), ("isation", "iz"), ("izing", "iz"), ("ized", "iz"), ("ation", "at"), ("ating", "at"),
              ("ated", "at"), ("ing", ""), ("es", ""), ("s", ""))


def bag_stem(w):
    for suf, rep in BAG_SUFFIX:
        if len(w) >= len(suf) + 3 and w.endswith(suf) and not (suf in ("s", "es") and w.endswith(("ss", "us", "is", "as"))):
            return w[:-len(suf)] + rep
    return w


def bag(name, do_stem=True):
    """Order-free key: 'hydrolysis of cellulose' = 'cellulose hydrolysis'; 'X system' = 'X'; light stemming
    (optimization = optimizing, organics = organic) but not for organisms; 'a/b' kept in order (s/i vs i/s)."""
    out = set()
    xs = [x for x in re.split(r"[^a-z0-9\u0370-\u03ff/+\-]+", name.lower()) if x and x not in BAG_STOP]
    if sum(len(x) for x in xs if x not in BAG_NEUTRAL) >= 3:          # "p value" stays "p value"
        xs = [x for x in xs if x not in BAG_NEUTRAL]
    for x in xs:
        parts = [bag_stem(y) if do_stem else y for y in x.split("/") if y]
        out.add("/".join(parts))
    return frozenset(out)


def compact(s):
    return re.sub(r"[\s\-]+", "", s)


def contrast_clash(a, b):
    ta, tb = set(a.split()), set(b.split())
    for grp in CONTRAST:
        x, y = ta & grp, tb & grp
        if x and y and x != y:
            return True
        if (x and not y) or (y and not x):
            if grp & {"mesophilic", "thermophilic", "psychrophilic"} or grp & {"acid", "alkaline", "alkali"}:
                return True
    na, nb = re.findall(r"\d+(?:\.\d+)?", a), re.findall(r"\d+(?:\.\d+)?", b)
    return na != nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="grafo_v1")
    ap.add_argument("--out", default=None)
    ap.add_argument("--embed", choices=["none", "st", "tfidf"], default="none")
    ap.add_argument("--st-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--tau", type=float, default=None, help="apply semantic merges with similarity >= tau")
    ap.add_argument("--min-sim", type=float, default=0.80)
    a = ap.parse_args()
    g = Path(a.graph).expanduser(); out = Path(a.out or f"{g}_fus"); out.mkdir(parents=True, exist_ok=True)

    nodes = {r["node"]: r for r in csv.DictReader(open(g / "nodes.csv", encoding="utf-8"))}
    prov = [json.loads(l) for l in open(g / "provenance.jsonl", encoding="utf-8")]
    acr = learn_acronyms(r["label"] for r in nodes.values())

    # ---- stage 1: lexical canonical names
    info = {}
    for k, r in nodes.items():
        rules = set()
        name, qual, value = canon(r["label"], k, acr, rules, r.get("type", ""))
        info[k] = {"name": name, "qual": qual, "value": value, "rules": rules}
    by_name = collections.Counter(compact(v["name"]) for v in info.values())
    for k, v in info.items():                     # "X process" -> X only when X exists on its own
        t = v["name"].split()
        if len(t) > 1 and t[-1] in ("process", "processes") and by_name.get(compact(" ".join(t[:-1]))):
            v["name"] = " ".join(t[:-1]); v["rules"].add("process")
    groups = collections.defaultdict(list)
    for k, v in info.items():
        groups[compact(v["name"])].append(k)
    canon_of = {}
    for ck, ks in groups.items():
        rep = max(ks, key=lambda k: (int(nodes[k]["n_docs"]), -len(info[k]["name"])))
        for k in ks:
            canon_of[k] = info[rep]["name"]
    # stage 1b: same words in another order / with a neutral word ("hydrolysis of cellulose" = "cellulose hydrolysis")
    weight, ctype = collections.Counter(), {}
    for k, c in canon_of.items():
        weight[c] += int(nodes[k]["n_docs"]); ctype.setdefault(c, collections.Counter())[nodes[k]["type"]] += 1
    bags = collections.defaultdict(list)
    for c in weight:
        micro = ctype[c].most_common(1)[0][0] == "microorganism"
        b = bag(c, do_stem=not micro)
        if b:
            bags[(b, micro)].append(c)
    to_bag = {}
    for cs in bags.values():
        if len(cs) > 1:
            root = max(cs, key=lambda c: (weight[c], c.split()[0] not in BAG_STOP, -len(c)))
            for c in cs:
                if c != root:
                    to_bag[c] = root
    for k, c in canon_of.items():
        if c in to_bag:
            canon_of[k] = to_bag[c]; info[k]["rules"].add("word-order")

    # ---- stage 2: semantic candidates (optional)
    sem_merge = {}
    if a.embed != "none":
        names = sorted(set(canon_of.values()))
        ndocs = collections.Counter()
        for k, c in canon_of.items():
            ndocs[c] += int(nodes[k]["n_docs"])
        ntype = {}
        for k, c in canon_of.items():
            ntype.setdefault(c, collections.Counter())[nodes[k]["type"]] += int(nodes[k]["n_docs"])
        if a.embed == "st":
            from sentence_transformers import SentenceTransformer
            X = SentenceTransformer(a.st_model).encode(names, batch_size=256, normalize_embeddings=True, show_progress_bar=True)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.preprocessing import normalize
            X = normalize(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=1).fit_transform(names))
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=min(8, len(names)), metric="cosine").fit(X)
        dist, idx = nn.kneighbors(X)
        pairs = {}
        for i, (ds, js) in enumerate(zip(dist, idx)):
            for d, j in zip(ds[1:], js[1:]):
                s = 1 - d
                if s < a.min_sim or i == j:
                    continue
                x, y = sorted((names[i], names[j]))
                pairs[(x, y)] = max(pairs.get((x, y), 0), s)
        cand = []
        for (x, y), s in pairs.items():
            tx, ty = ntype[x].most_common(1)[0][0], ntype[y].most_common(1)[0][0]
            RANK = {"genus", "phylum", "order", "class", "family", "species", "strain", "the", "members", "member", "of"}
            taxa_x, taxa_y = set(x.split()) - RANK, set(y.split()) - RANK
            blocked = contrast_clash(x, y) or ((tx == "microorganism") != (ty == "microorganism")) or \
                (tx == ty == "microorganism" and taxa_x != taxa_y)
            cand.append({"a": x, "b": y, "similarity": round(float(s), 3), "blocked_by_guard": int(blocked),
                         "type_a": tx, "type_b": ty, "docs_a": ndocs[x], "docs_b": ndocs[y]})
        rng = random.Random(20261125)
        sample = []
        for lo in (0.80, 0.85, 0.90, 0.93, 0.96):
            hi = {0.80: .85, 0.85: .90, 0.90: .93, 0.93: .96, 0.96: 1.01}[lo]
            pool = [c for c in cand if lo <= c["similarity"] < hi and not c["blocked_by_guard"]]
            sample += [dict(c, band=f"{lo:.2f}-{min(hi, 1):.2f}", same="") for c in rng.sample(pool, min(30, len(pool)))]
        with open(out / "merge_candidates.csv", "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sample[0]) if sample else ["a"]); w.writeheader(); w.writerows(sample)
        with open(out / "all_candidates.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(cand[0]) if cand else ["a"]); w.writeheader(); w.writerows(cand)
        if a.tau is not None:
            target = {}
            for c in sorted(cand, key=lambda c: -c["similarity"]):
                if c["blocked_by_guard"] or c["similarity"] < a.tau:
                    continue
                big, small = (c["a"], c["b"]) if ndocs[c["a"]] >= ndocs[c["b"]] else (c["b"], c["a"])
                if small in target or big in target or small in target.values():
                    continue                                 # no chains: each node merges at most once, into a root
                target[small] = big
            sem_merge = target
        print(f"semantic candidates >= {a.min_sim}: {len(cand)} ({sum(c['blocked_by_guard'] for c in cand)} blocked by guards); "
              f"sample to judge: {out / 'merge_candidates.csv'}")
    final = {k: sem_merge.get(c, c) for k, c in canon_of.items()}

    # ---- relations and edges
    rel_stats = collections.Counter(); edges = collections.defaultdict(list)
    for p in prov:
        s, t = final.get(p["source"], p["source"]), final.get(p["target"], p["target"])
        rel, raw = p["relation"], str(p.get("relation_raw") or p["relation"]).strip().lower()
        rkey = raw.replace(" ", "_")
        if rel == "other":
            if raw in REVERSE_PART or rkey in REVERSE_PART:
                s, t, rel = t, s, "part_of"
            elif raw in USE_VERBS:
                st = nodes.get(p["source"], {}).get("type")
                if st == "microorganism":
                    rel = "consumes"
                elif raw in ("uses", "utilizes"):
                    s, t, rel = t, s, "used_for"
            elif raw == "depends_on":
                s, t, rel = t, s, "affects"
            else:
                rel = REL_MAP.get(raw) or REL_MAP.get(rkey) or "other"
            rel_stats["other -> " + rel] += 1
        tq = info.get(p["target"], {}).get("qual", [])
        if rel in ("produces", "causes", "other") and tq:
            if tq[0] in POS:
                rel = "increases"; rel_stats["comparative target -> increases"] += 1
            elif tq[0] in NEG:
                rel = "decreases"; rel_stats["comparative target -> decreases"] += 1
        if s == t:
            rel_stats["dropped: source = target after merging"] += 1; continue
        q = [f"{lab}: {' '.join(info[k]['qual'])}" for lab, k in (("source", p["source"]), ("target", p["target"])) if info.get(k, {}).get("qual")]
        q += [f"{lab} value: {info[k]['value']}" for lab, k in (("source", p["source"]), ("target", p["target"])) if info.get(k, {}).get("value")]
        edges[(s, rel, t)].append(dict(p, source_original=p["source"], target_original=p["target"], qualifiers="; ".join(q)))

    # ---- outputs
    members = collections.defaultdict(list)
    for k, c in final.items():
        members[c].append(k)
    node_docs = collections.defaultdict(set)
    for (s, rel, t), ps in edges.items():
        for p in ps:
            node_docs[s].add(p["doc"]); node_docs[t].add(p["doc"])
    with open(out / "nodes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["node", "type", "n_docs", "n_aliases", "aliases"])
        for c, ks in sorted(members.items(), key=lambda x: -len(node_docs[x[0]])):
            ty = collections.Counter()
            for k in ks:
                ty[nodes[k]["type"]] += int(nodes[k]["n_docs"])
            w.writerow([c, ty.most_common(1)[0][0], len(node_docs[c]), len(ks), " | ".join(sorted({nodes[k]["label"] for k in ks}))[:2000]])
    with open(out / "edges.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["source", "relation", "target", "n_docs", "n_mentions", "docs", "conditions", "qualifiers", "evidence_example", "evidence_match"])
        rank = {"exact": 0, "squashed": 1, "near": 2, "gapped": 3}
        for (s, rel, t), ps in sorted(edges.items(), key=lambda x: -len({p["doc"] for p in x[1]})):
            best = min(ps, key=lambda p: rank.get(p["evidence_match"], 9))
            w.writerow([s, rel, t, len({p["doc"] for p in ps}), len(ps), ";".join(sorted({p["doc"] for p in ps})),
                        ";".join(sorted({p["condition"] for p in ps if p.get("condition")}))[:500],
                        ";".join(sorted({p["qualifiers"] for p in ps if p["qualifiers"]}))[:500], best["evidence"], best["evidence_match"]])
    with open(out / "provenance.jsonl", "w", encoding="utf-8") as fh:
        for (s, rel, t), ps in edges.items():
            for p in ps:
                fh.write(json.dumps(dict(p, source=s, relation=rel, target=t), ensure_ascii=False) + "\n")
    with open(out / "merges.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["original", "label", "canonical", "rules", "semantic"])
        for k in nodes:
            if final[k] != k:
                w.writerow([k, nodes[k]["label"], final[k], "+".join(sorted(info[k]["rules"])) or "spelling", int(canon_of[k] in sem_merge)])

    # random sample of merges for expert checking (one row per original node merged)
    merged = [k for k in nodes if final[k] != k]
    rng = random.Random(20261125)
    smp = rng.sample(merged, min(100, len(merged)))
    with open(out / "merge_audit.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["merge_id", "original_name", "merged_into", "rule", "correct (yes/no)", "note"])
        for i, k in enumerate(smp, 1):
            w.writerow([f"M{i:03d}", nodes[k]["label"], final[k], "+".join(sorted(info[k]["rules"])) or "spelling", "", ""])

    # connectivity
    adj = collections.defaultdict(set)
    for (s, rel, t) in edges:
        adj[s].add(t); adj[t].add(s)
    seen, comps = set(), []
    for v in adj:
        if v in seen:
            continue
        stack, size = [v], 0
        seen.add(v)
        while stack:
            x = stack.pop(); size += 1
            for y in adj[x]:
                if y not in seen:
                    seen.add(y); stack.append(y)
        comps.append(size)
    comps.sort(reverse=True)
    rules_count = collections.Counter(r for k in nodes if final[k] != k for r in (info[k]["rules"] or {"spelling"}))
    deg = collections.Counter({v: len(n) for v, n in adj.items()})
    stats = {"nodes_before": len(nodes), "nodes_after": len(members), "edges_before": len({(p['source'], p['relation'], p['target']) for p in prov}),
             "edges_after": len(edges), "mentions": len(prov), "merged_original_nodes": sum(final[k] != k for k in nodes),
             "merges_by_rule": dict(rules_count), "semantic_merges": len(sem_merge), "relations": dict(rel_stats),
             "relation_counts_after": dict(collections.Counter(r for (_, r, _) in edges)),
             "nodes_in_2plus_docs": sum(len(d) >= 2 for d in node_docs.values()),
             "edges_in_2plus_docs": sum(len({p['doc'] for p in ps}) >= 2 for ps in edges.values()),
             "largest_component": comps[0] if comps else 0, "components": len(comps),
             "degree1_nodes": sum(1 for d in deg.values() if d == 1),
             "top_nodes": [f"{v} ({d})" for v, d in deg.most_common(25)],
             "acronyms_learned": dict(sorted(acr.items())[:80])}
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in stats.items() if k not in ("acronyms_learned",)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
