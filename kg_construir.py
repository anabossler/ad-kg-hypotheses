"""Build an anaerobic-digestion knowledge graph from full texts (papers-md) and abstracts.

Every edge keeps its provenance (document, chunk) and a verbatim evidence fragment, and an
edge is kept only if that fragment is found in the chunk it came from.  Model calls are
cached per chunk, so a run can be stopped and resumed without paying twice.

  python3 kg_construir.py --dry-run                              # documents, chunks, cost estimate
  python3 kg_construir.py --limit 5                              # small paid test
  python3 kg_construir.py                                        # full texts only
  python3 kg_construir.py --abstracts ~/ad_kg/abstracts_openalex.jsonl --max-abstracts 5000
  python3 kg_construir.py --wos savedrecs*.txt                   # Web of Science export(s)
  python3 kg_construir.py --exclude heldout.txt                  # keep evaluation articles out

Outputs in --out (default ~/ad_kg): nodes.csv, edges.csv (with provenance), graph.graphml,
stats.json and audit_sample.csv (random edges with their evidence, for expert checking).
API key: SAIA_API_KEY or OPENROUTER_API_KEY (environment or .env), as in the pipeline.
"""
import argparse, concurrent.futures as cf, csv, glob, hashlib, json, math, os, random, re, sys, time, unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HOME = Path.home()
URL = "https://openrouter.ai/api/v1/chat/completions"
NODE_TYPES = ["substrate", "co_substrate", "pretreatment", "inoculum", "reactor_or_process",
              "operating_condition", "microorganism", "inhibitor", "additive", "property",
              "outcome", "mechanism", "method", "other"]
RELATIONS = ["increases", "decreases", "inhibits", "improves", "causes", "requires",
             "produces", "consumes", "is_a", "part_of", "used_for", "measured_by",
             "has_property", "correlates_with", "compared_with", "other"]
SKIP_SECTIONS = re.compile(r"^#+\s*(references|bibliography|acknowledg|funding|declaration|conflict|author contrib|data availability|supplementary)", re.I)

PROMPT = """You extract a knowledge graph about anaerobic digestion from a scientific text.
Return JSON: {"edges": [{"source": str, "source_type": str, "relation": str, "target": str,
"target_type": str, "condition": str|null, "evidence": str}]}.
Rules:
- Nodes are short noun phrases for domain concepts (e.g. "food waste", "thermal pretreatment",
  "free ammonia", "methane yield", "methanogenic archaea"). No numbers as nodes, no citations,
  no authors, no figure or table labels.
- source_type/target_type from: %s.
- relation from: %s.
- condition: experimental context that qualifies the edge (e.g. "thermophilic", "ISR 2"), or null.
- evidence: a verbatim fragment of the text (at most 30 words) that states the relation.
  Copy it exactly; an edge whose evidence is not in the text is discarded.
- Extract what the text states as a finding or as established knowledge, not speculation.
- Only relations about anaerobic digestion and biogas/methane production: substrates and their
  composition, pretreatments, inocula, reactors and operating conditions, microbiology,
  inhibition, additives, process outcomes and measurement methods. Skip unrelated background
  (policy, climate, markets, other bioprocesses or products), bibliography entries and table rows.
- At most 25 edges. If nothing relevant, return {"edges": []}.

TEXT:
""" % (", ".join(NODE_TYPES), ", ".join(RELATIONS))

# --scope broad: the second, broad graph (graph_agent_full).  Same schema and rules, but the text comes from fields
# next to anaerobic digestion, and the relations kept are those that could inform it.  The default PROMPT (and its
# cache) is unchanged.
PROMPT_BROAD = PROMPT.replace(
    "You extract a knowledge graph about anaerobic digestion from a scientific text.",
    "You extract a knowledge graph from a scientific text in a field next to anaerobic digestion\n"
    "(anaerobic microbiology, lignocellulose chemistry, thermochemical conversion and char, fermentation,\n"
    "waste and wastewater treatment).").replace(
    """- Only relations about anaerobic digestion and biogas/methane production: substrates and their
  composition, pretreatments, inocula, reactors and operating conditions, microbiology,
  inhibition, additives, process outcomes and measurement methods. Skip unrelated background
  (policy, climate, markets, other bioprocesses or products), bibliography entries and table rows.""",
    """- Only relations that could inform anaerobic digestion: composition and structure of biomass and wastes,
  pretreatments and what they change (lignin, cellulose, crystallinity, particle size, solubilisation),
  microorganisms and their metabolism, syntrophy and electron transfer, inhibitors and toxicity, additives
  and materials (char, conductive materials, trace elements), fermentation products and operating conditions.
  Skip policy, climate, markets, economics, bibliography entries and table rows.""")
assert "field next to anaerobic digestion" in PROMPT_BROAD and "could inform anaerobic digestion" in PROMPT_BROAD


# ---------------------------------------------------------------- input
def norm_doi(d):
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", (d or "").strip().lower()).replace("/", "_")


def load_docs(a):
    docs = {}
    for f in sorted(Path(a.md_dir).expanduser().glob("*.md")):
        docs[f.stem] = {"id": f.stem, "kind": "fulltext", "text": f.read_text(encoding="utf-8", errors="ignore")}
    n_abs = 0
    for path in a.abstracts or []:
        for line in open(Path(path).expanduser(), encoding="utf-8"):
            if a.max_abstracts and n_abs >= a.max_abstracts:
                break
            w = json.loads(line)
            key = norm_doi(w.get("doi")) or w["id"]
            if key in docs:
                continue
            docs[key] = {"id": key, "kind": "abstract", "text": f"# {w.get('title') or ''}\n\n{w['abstract']}"}
            n_abs += 1
    for pattern in a.wos or []:
        for path in glob.glob(str(Path(pattern).expanduser())):
            rows = csv.DictReader(open(path, encoding="utf-8-sig", errors="ignore"), delimiter="\t")
            for r in rows:
                if a.max_abstracts and n_abs >= a.max_abstracts:
                    break
                ab = (r.get("AB") or "").strip()
                if len(ab) < 200:
                    continue
                key = norm_doi(r.get("DI")) or (r.get("UT") or "").strip()
                if not key or key in docs:
                    continue
                docs[key] = {"id": key, "kind": "abstract", "text": f"# {r.get('TI') or ''}\n\n{ab}"}
                n_abs += 1
    if a.exclude:
        raw = []                                   # several files allowed; "# ..." comments ignored
        for fn in a.exclude:
            raw += [x for x in (l.split("#")[0].strip().lower() for l in open(Path(fn).expanduser())) if x]
        keys = {norm_doi(x) for x in raw} | set(raw)
        hit, kept_docs = set(), {}
        for k, v in docs.items():
            # a full text may be named by an OpenAlex id: also look for the DOI on its first page
            head = v["text"][:6000].lower() if v["kind"] == "fulltext" else ""
            kl = k.lower()
            match = next((x for x in raw if norm_doi(x) == kl or x == kl or (head and "/" in x and x in head)), None)
            if match:
                hit.add(match)
            else:
                kept_docs[k] = v
        docs = kept_docs
        print(f"exclude lists: {len(raw)} entries, {len(hit)} found and left out; not present in the corpus: "
              f"{sorted(set(raw) - hit) or 'none'}")
    return docs


# a full bibliography entry: volume(issue):pages, volume:first-last page, or a DOI
BIB = re.compile(r"\b\d{1,4}\s*\(\d{1,3}\)\s*[:,]\s*[A-Za-z]?\d{1,6}|\b\d{1,4}\s*:\s*[A-Za-z]?\d{1,6}\s*[\u2013-]\s*[A-Za-z]?\d{1,6}\b"
                 r"|\bdoi\s*[:.]?\s*10\.\d{4,}", re.I)
BIB_MAX = 12   # a chunk with this many bibliography entries is a reference list (unmarked or mixed into columns)


def is_bibliography(chunk):
    return len(BIB.findall(chunk)) >= BIB_MAX


def chunks(text, size, keep_bib=False):
    parts, cur, skip = [], "", False
    for block in re.split(r"\n(?=#)", text):
        head = block.lstrip().splitlines()[0] if block.strip() else ""
        if head.startswith("#"):
            skip = bool(SKIP_SECTIONS.match(head))
        if skip:
            continue
        while len(block) > size:
            cut = block.rfind("\n", 0, size)
            cut = cut if cut > size // 2 else size
            if cur:
                parts.append(cur); cur = ""
            parts.append(block[:cut]); block = block[cut:]
        if len(cur) + len(block) > size and cur:
            parts.append(cur); cur = ""
        cur += ("\n" if cur else "") + block
    if cur.strip():
        parts.append(cur)
    out = []
    for p in parts:
        if len(p.strip()) <= 150:
            continue
        if keep_bib or not is_bibliography(p):
            out.append(p); continue
        # reference list: keep the text before the first entry (e.g. the conclusions) if it is substantial
        cut = p.rfind("\n", 0, BIB.search(p).start())
        if cut > 1000 and not is_bibliography(p[:cut]):
            out.append(p[:cut])
    return out


# ---------------------------------------------------------------- model
def api_key():
    for k in ("SAIA_API_KEY", "OPENROUTER_API_KEY"):
        if os.getenv(k):
            print(f"API key from environment variable {k}")
            return os.getenv(k)
    for f in [Path.cwd() / ".env", HOME / "schema-miner/anaerobic-digestion/.env", HOME / "schema-miner/.env"]:
        if f.exists():
            for line in f.read_text().splitlines():
                m = re.match(r"\s*(SAIA_API_KEY|OPENROUTER_API_KEY)\s*=\s*['\"]?([^'\"\s]+)", line)
                if m:
                    print(f"API key from {f} ({m.group(1)})")
                    return m.group(2)
    sys.exit("No API key (SAIA_API_KEY / OPENROUTER_API_KEY).")


def call_llm(text, model, key):
    import requests
    body = {"model": model, "temperature": 0, "max_tokens": 8000,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": PROMPT + text}]}
    for attempt in range(5):
        r = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=180)
        if r.status_code in (429, 500, 502, 503):
            time.sleep(3 * (attempt + 1)); continue
        if r.status_code == 402:
            raise RuntimeError("402 Payment Required: OpenRouter credit exhausted")
        r.raise_for_status()
        d = r.json()
        content = d["choices"][0]["message"]["content"]
        content = re.sub(r"^```(json)?|```$", "", content.strip(), flags=re.M)
        return json.loads(content), d.get("usage", {})
    raise RuntimeError("model call failed after retries")


# ---------------------------------------------------------------- graph
def norm_text(s):
    s = (s or "").lower().replace("−", "-").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s%./+-]", " ", s)).strip()


# --- evidence matching, tolerant to PDF-to-markdown artefacts
# level "exact":    normalised evidence is a substring of the normalised chunk
# level "squashed": same after deleting every non-alphanumeric character, so that
#                   "PHBasfinalproducts", "diges- tion", CH<sub>4</sub>, $\mathrm{CH}_4$, CH₄ all match
# level "near":     >= 90 % of the evidence words (3+ chars) occur in order within a
#                   window barely longer than the evidence (OCR slips, a dropped word)
# level "gapped":   the same within a window up to 3x the evidence: two-column PDFs whose
#                   lines were interleaved by the conversion to markdown
# near and gapped also require every number of the evidence to be inside the window
def squash(s):
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"</?[a-z]+[^>]*>", "", s)          # <sub>, <sup>, <br>, <span ...>
    s = re.sub(r"\\[a-z]+", "", s)                 # \mathrm, \text, \alpha ...
    return re.sub(r"[\W_]+", "", s)


def words3(s):
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"</?[a-z]+[^>]*>", "", s); s = re.sub(r"\\[a-z]+", "", s)
    return [t for t in re.split(r"[\W_]+", s) if len(t) >= 3]


def near_match(ev, hay_sq, frac=0.9, slack=1.3, extra=20, max_hits=300):
    ts = words3(ev)
    if len(ts) < 4:
        return False
    nums = [re.sub(r"\D", "", n) for n in re.findall(r"\d+(?:[.,]\d+)?", unicodedata.normalize("NFKC", ev))]
    need = math.ceil(frac * len(ts)); span = int(len(squash(ev)) * slack) + extra
    for si in range(len(ts) - need + 1):          # first word(s) may be the missing ones
        start = 0
        for _ in range(max_hits):
            p = hay_sq.find(ts[si], start)
            if p < 0:
                break
            pos, found = p + len(ts[si]), 1
            for t in ts[si + 1:]:
                q = hay_sq.find(t, pos, p + span)
                if q >= 0:
                    found, pos = found + 1, q + len(t)
            if found >= need and all(n in hay_sq[max(0, p - 40):p + span] for n in nums):
                return True
            start = p + 1
    return False


def evidence_match(ev, hay, hay_sq):
    if norm_text(ev) in hay:
        return "exact"
    if squash(ev) in hay_sq:
        return "squashed"
    if near_match(ev, hay_sq):
        return "near"
    if near_match(ev, hay_sq, slack=3.0, extra=60):
        return "gapped"
    return None


STOP = set("the of a an and or in on at to by for with from was were is are be been has have had "
           "than that which this these those as into during after before under while when".split())


def table_like(ev):
    """Table rows / numeric fragments are not statements of a relation."""
    if "|" in ev:
        return True
    toks = [t.strip("()[],;:") for t in ev.split()]
    toks = [t for t in toks if t]
    if not toks:
        return True
    alpha = [t for t in toks if re.fullmatch(r"[A-Za-z]{2,}", t)]
    numeric = [t for t in toks if re.fullmatch(r"[\d.,%\u00b1+\-\u2013/]+|\[\d+([,\-\u2013]\d+)*\]", t)]
    if len(alpha) < 3 or len(numeric) / len(toks) >= 0.4:
        return True
    return not any(t.lower() in STOP for t in alpha)   # no function word: a list, not a sentence


IRREG = {"gases": "gas", "biogases": "biogas", "leaves": "leaf", "potatoes": "potato", "tomatoes": "tomato",
         "species": "species", "series": "series", "data": "data", "kinetics": "kinetics",
         "economics": "economics", "mass": "mass", "biomass": "biomass", "lees": "lees"}


def singular(w):
    if w in IRREG:
        return IRREG[w]
    if len(w) <= 4 or not w.endswith("s") or w.endswith(("ss", "us", "is", "as", "os", "ys")):
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"                          # properties -> property
    if w.endswith(("sses", "xes", "ches", "shes", "zzes")):
        return w[:-2]                                # processes -> process, ashes -> ash
    return w[:-1]                                    # residues -> residue, acids -> acid


def node_key(name):
    k = norm_text(name)
    k = re.sub(r"^(the|a|an) ", "", k)
    if not k:
        return k
    *head, last = k.split(" ")
    return " ".join(head + [singular(last)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md-dir", default=str(HOME / "schema-miner/anaerobic-digestion/papers-md"))
    ap.add_argument("--abstracts", nargs="*")
    ap.add_argument("--wos", nargs="*")
    ap.add_argument("--max-abstracts", type=int, default=0)
    ap.add_argument("--exclude", nargs="*", help="files listing DOIs or document ids to leave out")
    ap.add_argument("--out", default=str(HOME / "ad_kg"))
    ap.add_argument("--model", default="google/gemini-2.5-flash")
    ap.add_argument("--chunk-chars", type=int, default=6000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="first N documents only")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--scope", choices=["ad", "broad"], default="ad",
                    help="ad: anaerobic-digestion graph (default); broad: the second graph from neighbouring fields")
    ap.add_argument("--price-in", type=float, default=0.30, help="USD per million input tokens")
    ap.add_argument("--price-out", type=float, default=2.50, help="USD per million output tokens")
    a = ap.parse_args()
    if a.scope == "broad":
        global PROMPT
        PROMPT = PROMPT_BROAD
        print("scope: broad (prompt for neighbouring fields)")

    out = Path(a.out).expanduser(); cache = out / "cache"; cache.mkdir(parents=True, exist_ok=True)
    docs = load_docs(a)
    if a.limit:
        docs = dict(list(docs.items())[:a.limit])
    jobs = []
    for d in docs.values():
        for i, c in enumerate(chunks(d["text"], a.chunk_chars)):
            h = hashlib.sha1((a.model + PROMPT + c).encode()).hexdigest()[:16]
            jobs.append((d["id"], d["kind"], i, c, cache / f"{h}.json"))
    todo = [j for j in jobs if not j[4].exists()]
    bib = [(d["id"], c) for d in docs.values() for c in chunks(d["text"], a.chunk_chars, keep_bib=True) if is_bibliography(c)]
    with open(out / "skipped_bibliography.txt", "w", encoding="utf-8") as fh:
        for doc, c in bib:
            fh.write(f"===== {doc} ({len(BIB.findall(c))} entries)\n{c[:600]}\n\n")
    print(f"chunks skipped as reference lists: {len(bib)} (first lines of each in {out / 'skipped_bibliography.txt'})")
    kinds = Counter(d["kind"] for d in docs.values())
    tin = sum((len(PROMPT) + len(j[3])) / 4 for j in todo); tout = 1600 * len(todo)   # measured: ~1,560 output tokens per chunk
    print(f"documents: {dict(kinds)}; chunks: {len(jobs)} ({len(jobs) - len(todo)} cached, {len(todo)} to call)")
    print(f"estimated cost of the calls left: ~{tin/1e6:.1f}M input + ~{tout/1e6:.1f}M output tokens "
          f"= ~${tin/1e6*a.price_in + tout/1e6*a.price_out:.2f} with {a.model}")
    if a.dry_run:
        return

    key = api_key() if todo else None; errors = Counter(); usage = Counter()   # all cached: no key, no cost
    def work(j):
        doc, kind, i, text, path = j
        try:
            res, u = call_llm(text, a.model, key)
            path.write_text(json.dumps({"doc": doc, "kind": kind, "chunk": i, "result": res, "usage": u}))
            return u, None
        except RuntimeError as e:
            if "402" in str(e):
                raise
            return {}, type(e).__name__
        except Exception as e:  # malformed JSON, network: skip chunk, retry on next run
            code = getattr(getattr(e, "response", None), "status_code", None)
            return {}, f"HTTP {code}" if code else type(e).__name__
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(work, j) for j in todo]
        for n, f in enumerate(cf.as_completed(futs), 1):
            u, err = f.result()
            usage.update({k: v for k, v in (u or {}).items() if isinstance(v, (int, float))})
            if err:
                errors[err] += 1
            if n % 25 == 0 or n == len(futs):
                print(f"  {n}/{len(futs)} chunks; errors {dict(errors)}", flush=True)

    # ---- assemble the graph from the cache (all chunks of the selected documents)
    nodes = {}; edges = defaultdict(list); proposed = kept = 0; reasons = Counter(); levels = Counter(); reasons_other = Counter()
    texts = {(j[0], j[2]): j[3] for j in jobs}
    for doc, kind, i, text, path in jobs:
        if not path.exists():
            continue
        rec = json.loads(path.read_text())
        hay = norm_text(text); hay_sq = squash(text)
        for e in (rec["result"] or {}).get("edges", []) if isinstance(rec["result"], dict) else []:
            proposed += 1
            s, t, rel, ev = e.get("source"), e.get("target"), e.get("relation"), e.get("evidence") or ""
            if not s or not t or not rel:
                reasons["incomplete"] += 1; continue
            rel_raw = rel
            if rel not in RELATIONS:
                rel = "other"; reasons_other[str(rel_raw)] += 1
            if len(norm_text(ev)) < 15 or table_like(ev):
                reasons["evidence_table_or_short"] += 1; continue
            level = evidence_match(ev, hay, hay_sq)
            if not level:
                reasons["evidence_not_in_text"] += 1; continue
            ks, kt = node_key(s), node_key(t)
            if not ks or not kt or ks == kt or re.fullmatch(r"[\d\s.%,-]+", ks + kt):
                reasons["bad_node"] += 1; continue
            kept += 1; levels[level] += 1
            for k, name, typ in ((ks, s, e.get("source_type")), (kt, t, e.get("target_type"))):
                n = nodes.setdefault(k, {"names": Counter(), "types": Counter(), "docs": set()})
                n["names"][name.strip()] += 1; n["types"][typ if typ in NODE_TYPES else "other"] += 1; n["docs"].add(doc)
            edges[(ks, rel, kt)].append({"doc": doc, "kind": kind, "chunk": i, "condition": e.get("condition"), "evidence": ev.strip(),
                                       "evidence_match": level, "relation_raw": rel_raw})

    with open(out / "nodes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["node", "label", "type", "n_docs"])
        for k, n in nodes.items():
            w.writerow([k, n["names"].most_common(1)[0][0], n["types"].most_common(1)[0][0], len(n["docs"])])
    with open(out / "edges.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["source", "relation", "target", "n_docs", "n_mentions", "docs", "conditions",
                                        "evidence_example", "evidence_match", "relation_raw"])
        rank = {"exact": 0, "squashed": 1, "near": 2, "gapped": 3}
        for (s, rel, t), ps in edges.items():
            best = min(ps, key=lambda p: rank[p["evidence_match"]])
            w.writerow([s, rel, t, len({p["doc"] for p in ps}), len(ps), ";".join(sorted({p["doc"] for p in ps})),
                        ";".join(sorted({p["condition"] for p in ps if p["condition"]})), best["evidence"],
                        best["evidence_match"], ";".join(sorted({str(p["relation_raw"]) for p in ps}))])
    with open(out / "provenance.jsonl", "w", encoding="utf-8") as fh:
        for (s, rel, t), ps in edges.items():
            for p in ps:
                fh.write(json.dumps({"source": s, "relation": rel, "target": t, **p}, ensure_ascii=False) + "\n")
    try:
        import networkx as nx
        G = nx.MultiDiGraph()
        for k, n in nodes.items():
            G.add_node(k, label=n["names"].most_common(1)[0][0], type=n["types"].most_common(1)[0][0], n_docs=len(n["docs"]))
        for (s, rel, t), ps in edges.items():
            G.add_edge(s, t, relation=rel, n_docs=len({p["doc"] for p in ps}), evidence=ps[0]["evidence"])
        nx.write_graphml(G, out / "graph.graphml")
    except ImportError:
        print("networkx not installed: graph.graphml skipped (CSV files are complete)")

    rng = random.Random(20261124)
    flat = [(s, rel, t, p) for (s, rel, t), ps in edges.items() for p in ps]
    sample = rng.sample(flat, min(300, len(flat)))
    with open(out / "audit_sample.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["audit_id", "doc", "kind", "source", "relation", "target", "condition", "evidence", "evidence_match",
                    "G1_supported(yes/partial/no)", "G2_error_type", "G3_notes"])
        for n, (s, rel, t, p) in enumerate(sample, 1):
            w.writerow([f"KG-{n:03d}", p["doc"], p["kind"], s, rel, t, p["condition"] or "", p["evidence"], p["evidence_match"], "", "", ""])

    stats = {"documents": dict(kinds), "chunks": len(jobs), "chunks_missing": sum(not j[4].exists() for j in jobs),
             "edges_proposed": proposed, "edges_kept": kept, "kept_by_evidence_match": dict(levels),
             "rejected": dict(reasons), "relations_mapped_to_other": dict(reasons_other.most_common(15)), "nodes": len(nodes), "distinct_edges": len(edges),
             "model": a.model, "usage_this_run": dict(usage), "errors_this_run": dict(errors)}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
