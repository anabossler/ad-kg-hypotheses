#!/usr/bin/env python3
"""Confirmatory configurations of protocol v2: dense_rag, graph_agent_full and its matched control agent_full_nograph.

dense_rag
  The same as rag (kg_agentes.py): same passages (1,500 characters), k = 6, at most 2 per article, 1,200 characters
  each, same prompt; only the retriever changes from BM25 to dense embeddings.

graph_agent_full, a closer reimplementation of GraphAgents (Stewart et al. 2026), for every question and run:
  1. planner (1 call): up to 3 sub-questions;
  2. evaluator (1 call): design keywords (factors, substrates, mechanisms) and metrics (measured outcomes);
  3. hybrid retrieval (no call): dense retrieval of literature passages for the question, the sub-questions and the
     keywords; the domain subgraph is the set of graph relations extracted from the sections (6,000-character chunks
     of kg_construir.py) those passages come from, found through provenance.jsonl;
  4. keyword-to-node matching (no call) by embedding over the union of the domain graph and the broad graph;
  5. traversal (no call) between every pair of matched nodes: the 5 shortest simple paths, the first 3 paths of a
     depth-first search (strongest relations first) and one breadth-first path that stops at the first node close in
     meaning to the target keyword; at most 4 steps, the 12 strongest relations of each node, hubs only as endpoints;
  6. engineer (1 call): 3 hypotheses from the excerpts, the subgraph and the paths;
  7. corroborator (1 call): dense excerpts for each hypothesis; keeps, corrects or leaves each one;
  8. claim extraction (1 call) and the checker, exactly as in kg_agentes.py.

agent_full_nograph is the same agent without the graph: same model, prompts, planner, evaluator, retrieval,
corroborator and context budget. Steps 3 (subgraph), 4 and 5 are skipped and the budget they would take is filled with
more literature excerpts from the same ranking. Planner and evaluator calls are shared by the two configurations (same
prompt and cache tag), so both start each run from the same plan and keywords.

The other configurations are read from --base (hypotheses.jsonl), not regenerated; the model cache of --base is shared,
and --out/cache links to it so that kg_juez.py --out <out> reuses the judgements.
Outputs in --out: hypotheses.jsonl (all configurations), claims.csv, summary.json, paired.json, agent_example.txt.
The analysis of protocol v2 is done by the analysis script, not by paired.json (a quick look only).

Usage:
  python3 kg_agente_full.py --dry-run                       # no model calls: indexes, example paths, context sizes
  python3 kg_agente_full.py --runs 1 --questions-limit 2    # first paid try
  python3 kg_agente_full.py --runs 5                        # full: 20 questions x 5 runs x 3 configurations
Needs: pip install sentence-transformers  (models are downloaded once from Hugging Face)
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kg_agentes import (CTX_RAG, EXTRACT, GEN, GENERIC_NODES, HOME, LLM, SIGNED, USE_CTX,  # noqa: E402
                        USE_CTX_CONCRETE, CheckDB, check_claims, fmt_hyps, squeeze)
from kg_agente_grafo import CORROBORATE  # noqa: E402

NEW = ["dense_rag", "graph_agent_full", "agent_full_nograph"]
EMB_PASSAGES = "sentence-transformers/multi-qa-MiniLM-L6-cos-v1"   # trained for query -> passage search
EMB_NODES = "sentence-transformers/all-MiniLM-L6-v2"               # short phrase <-> short phrase
BUDGET = 12000            # characters of context for the engineer, both full configurations
SUB_BUDGET = 3000         # of which, at most, the domain subgraph
PATH_BUDGET = 4200        # and the paths
EXCERPT_CHARS = 1200
SUB_CHUNKS = 8            # sections (6,000-character chunks) whose relations form the domain subgraph
MAX_KEYWORDS = 6
MAX_METRICS = 3
MATCH_MIN = 0.55          # cosine keyword -> node
SEM_STOP = 0.60           # cosine node -> target keyword that stops the breadth-first search
MAX_STEPS = 4             # 5 nodes, as the depth-first search of GraphAgents
BRANCH = 12               # strongest relations followed from each node
HUB_DEGREE = 250          # nodes with more relations are endpoints only
N_SHORTEST = 5
N_DFS = 3
MAX_ENUM = 300            # paths enumerated per pair before ranking
MAX_SHOW = 12

PLAN = """You are the planner of a team that answers design questions in anaerobic digestion with the scientific
literature and knowledge graphs built from it.

Design question: {question}

Break the question into at most 3 sub-questions that, answered together, answer it. Each sub-question is one sentence.
Return only JSON: {{"sub_questions": ["...", ...]}}"""

EVALUATE = """You are the evaluator of a team that answers design questions in anaerobic digestion.

Design question: {question}
Sub-questions from the planner:
{subqs}

List what a good answer must be built from and judged on, as short noun phrases (1 to 4 words, no numbers):
- "keywords": design factors, substrates and mechanisms involved, 3 to 6;
- "metrics": the measured outcomes that decide whether a design works, 1 to 3.
Return only JSON: {{"keywords": [...], "metrics": [...]}}"""

ENGINEER = """You are an expert in anaerobic digestion and biogas production, the engineer of a team that answers
design questions.

Design question: {question}
Sub-questions from the planner:
{subqs}
Keywords: {keywords}. Metrics: {metrics}.

{context}
Reason across the material above: it can point to a mechanism or to a less obvious factor.
Propose exactly 3 distinct, testable hypotheses that answer the question. For each one give:
- "hypothesis": one or two sentences that state the expected direction of the effect and, where you can, its size
  and the conditions (substrate, temperature regime, type of test);
- "rationale": the mechanism, at most two sentences.
{use_context}Return only JSON: {{"hypotheses": [{{"hypothesis": "...", "rationale": "..."}}, ...]}}"""

H_EXCERPTS = "Excerpts from the scientific literature:\n"
H_SUB = ("Relations of the knowledge graph extracted from the sections of the retrieved passages "
         "(source --relation--> target [number of documents] \"evidence\"):\n")
H_PATHS = ("Paths in the knowledge graphs between the keywords and metrics; each step is "
           "\"source --relation--> target [number of documents]\", and * marks a relation from the second graph, built "
           "from abstracts of neighbouring fields; one evidence fragment per step:\n")


# ---------------------------------------------------------------- embeddings
class Embedder:
    """sentence-transformers, normalized vectors; matrices cached as .npy by content hash"""
    def __init__(self, name, cache_dir):
        self.name = name; self.cache = Path(cache_dir); self.cache.mkdir(parents=True, exist_ok=True)
        self.model = None; self.lock = threading.Lock(); self.memo = {}

    def _model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.name)
        return self.model

    def matrix(self, texts, label):
        h = hashlib.sha1(json.dumps([self.name, texts]).encode()).hexdigest()[:16]
        f = self.cache / f"{label}_{h}.npy"
        if f.exists():
            return np.load(f)
        print(f"embedding {len(texts)} {label} with {self.name} (once; cached in {f})", flush=True)
        with self.lock:
            M = self._model().encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=True)
        M = np.asarray(M, dtype=np.float32); np.save(f, M)
        return M

    def vec(self, text):
        if text not in self.memo:
            with self.lock:
                self.memo[text] = np.asarray(self._model().encode([text], normalize_embeddings=True)[0], dtype=np.float32)
        return self.memo[text]


class Dense:
    """the interface of kg_agentes.BM25: top(query, k, per_doc) over dicts with doc and text"""
    def __init__(self, docs, emb, label):
        self.docs = docs; self.emb = emb
        self.M = emb.matrix([d["text"] for d in docs], label)

    def order(self, query):
        return np.argsort(-(self.M @ self.emb.vec(query)), kind="stable")

    def top(self, query, k=6, per_doc=2):
        out, per = [], Counter()
        for i in self.order(query):
            d = self.docs[i]
            if per[d["doc"]] >= per_doc:
                continue
            out.append(d); per[d["doc"]] += 1
            if len(out) >= k:
                break
        return out

    def merged(self, queries, n, per_doc=2):
        """round robin over the rankings of several queries, no repeats, at most per_doc passages per article"""
        orders = [iter(self.order(q)) for q in queries if q.strip()]
        out, seen, per = [], set(), Counter()
        while orders and len(out) < n:
            for it in list(orders):
                for i in it:
                    d = self.docs[i]
                    if i in seen or per[d["doc"]] >= per_doc:
                        continue
                    seen.add(i); per[d["doc"]] += 1; out.append(d)
                    break
                else:
                    orders.remove(it)
                if len(out) >= n:
                    break
        return out


# ---------------------------------------------------------------- graphs
def weight(e):
    return math.log1p(int(e["n_docs"] or 0)) + (1 if e["relation"] in SIGNED else 0)


class Graphs:
    """union of the domain graph and the broad graph (same node names after kg_fusionar.py are the same node)"""
    def __init__(self, domain, broad, emb):
        self.edges, self.types = [], {}
        for origin, gdir in (("domain", domain), ("broad", broad)):
            if not gdir:
                continue
            for r in csv.DictReader(open(Path(gdir) / "nodes.csv", encoding="utf-8")):
                self.types.setdefault(r["node"], r.get("type", ""))
            for e in csv.DictReader(open(Path(gdir) / "edges.csv", encoding="utf-8")):
                if e["source"] != e["target"]:
                    e["origin"] = origin; self.edges.append(e)
        self.n_by_origin = Counter(e["origin"] for e in self.edges)
        adj = defaultdict(list)
        for e in self.edges:
            adj[e["source"]].append((e["target"], e)); adj[e["target"]].append((e["source"], e))
        self.degree = {n: len(v) for n, v in adj.items()}
        # the BRANCH strongest relations of each node, one per neighbour
        self.cap = {}
        for n, lst in adj.items():
            best = {}
            for v, e in sorted(lst, key=lambda x: -weight(x[1])):
                if v not in GENERIC_NODES and v not in best:
                    best[v] = e
                if len(best) >= BRANCH:
                    break
            self.cap[n] = list(best.items())
        self.rcap = defaultdict(list)
        for u, lst in self.cap.items():
            for v, e in lst:
                self.rcap[v].append((u, e))
        self.names = sorted(n for n in self.degree if n not in GENERIC_NODES)
        self.pos = {n: i for i, n in enumerate(self.names)}
        self.emb = emb
        self.N = emb.matrix(self.names, "nodes")

    def match(self, phrase):
        if not phrase.strip():
            return None
        s = self.N @ self.emb.vec(phrase)
        i = int(np.argmax(s))
        return (self.names[i], round(float(s[i]), 3)) if s[i] >= MATCH_MIN else None

    def expandable(self, n, start):
        return n == start or self.degree.get(n, 0) <= HUB_DEGREE

    def dist_to(self, t):
        d = {t: 0}; dq = deque([t])
        while dq:
            x = dq.popleft()
            if d[x] >= MAX_STEPS or not self.expandable(x, t):
                continue
            for u, _ in self.rcap.get(x, []):
                if u not in d:
                    d[u] = d[x] + 1; dq.append(u)
        return d

    def enumerate(self, s, t):
        """simple paths s -> t of at most MAX_STEPS steps, depth first with the strongest relations first"""
        dist = self.dist_to(t)
        if s not in dist:
            return []
        found = []
        stack = [(s, [], {s})]
        while stack and len(found) < MAX_ENUM:
            u, path, on = stack.pop()
            if u == t:
                found.append(path); continue
            if len(path) >= MAX_STEPS or not self.expandable(u, s):
                continue
            nxt = [(v, e) for v, e in self.cap.get(u, []) if v not in on and len(path) + 1 + dist.get(v, 99) <= MAX_STEPS]
            for v, e in reversed(nxt):          # the strongest is popped first
                stack.append((v, path + [(u, e, v)], on | {v}))
        return found

    def semantic_bfs(self, s, target_phrase):
        tv = self.emb.vec(target_phrase)
        prev = {s: None}; depth = {s: 0}; dq = deque([s])
        while dq:
            u = dq.popleft()
            if u != s and u in self.pos and float(self.N[self.pos[u]] @ tv) >= SEM_STOP:
                path = []
                while prev[u] is not None:
                    p, e = prev[u]; path.append((p, e, u)); u = p
                return path[::-1]
            if depth[u] >= MAX_STEPS or not self.expandable(u, s):
                continue
            for v, e in self.cap.get(u, []):
                if v not in prev:
                    prev[v] = (u, e); depth[v] = depth[u] + 1; dq.append(v)
        return []

    def pair_paths(self, s, t, t_phrase):
        allp = self.enumerate(s, t)
        score = lambda p: sum(weight(e) for _, e, _ in p) / len(p)
        shortest = sorted(allp, key=lambda p: (len(p), -score(p)))[:N_SHORTEST]
        dfs = allp[:N_DFS]
        sem = self.semantic_bfs(s, t_phrase)
        return dict(shortest=shortest, dfs=dfs, semantic=[sem] if sem else [])


def path_key(p):
    return tuple((u, e["relation"], v) for u, e, v in p)


def fmt_path(p):
    def step(u, e, v):
        star = "*" if e["origin"] == "broad" else ""
        arrow = f" --{e['relation']}--> " if u == e["source"] else f" <--{e['relation']}-- "
        return f"{arrow}{v} [{e['n_docs']}{star}]"
    head = p[0][0] + "".join(step(u, e, v) for u, e, v in p)
    ev = "".join(f"\n    \"{squeeze(e['evidence_example'])[:140]}\"" for _, e, _ in p)
    return f"- {head}{ev}"


class Provenance:
    """(document, chunk) -> relations of the domain graph extracted from that chunk"""
    def __init__(self, gdir):
        edges = {(e["source"], e["relation"], e["target"]): e
                 for e in csv.DictReader(open(Path(gdir) / "edges.csv", encoding="utf-8"))}
        self.by_chunk = defaultdict(list)
        for line in open(Path(gdir) / "provenance.jsonl", encoding="utf-8"):
            p = json.loads(line)
            e = edges.get((p["source"], p["relation"], p["target"]))
            if e is not None and p["source"] != p["target"]:
                self.by_chunk[(p["doc"], int(p["chunk"]))].append(dict(e, evidence_here=p.get("evidence") or ""))

    def subgraph(self, keys):
        seen, out = set(), []
        for k in keys:
            for e in self.by_chunk.get(k, []):
                key = (e["source"], e["relation"], e["target"])
                if key in seen or (e["source"] in GENERIC_NODES and e["target"] in GENERIC_NODES):
                    continue
                seen.add(key); out.append(e)
        return sorted(out, key=lambda e: (e["relation"] in SIGNED, int(e["n_docs"] or 0)), reverse=True)


def fill(lines, budget):
    out, n = [], 0
    for x in lines:
        if n + len(x) + 1 > budget:
            break
        out.append(x); n += len(x) + 1
    return out


# ---------------------------------------------------------------- the agent
def agent_context(cfg, question, plan, ev, idx, prov, graphs):
    """context for the engineer; the same retrieval and budget for both full configurations"""
    subqs = [str(x) for x in plan.get("sub_questions", [])][:3]
    keywords = [str(x) for x in ev.get("keywords", [])][:MAX_KEYWORDS]
    metrics = [str(x) for x in ev.get("metrics", [])][:MAX_METRICS]
    queries = [question] + subqs + [" ".join(keywords + metrics)]
    ranked = idx.merged(queries, n=BUDGET // EXCERPT_CHARS + SUB_CHUNKS)
    info = dict(sub_questions=subqs, keywords=keywords, metrics=metrics)
    sub_lines, path_lines = [], []
    if cfg == "graph_agent_full":
        keys = list(dict.fromkeys((d["doc"], d["chunk"]) for d in ranked))[:SUB_CHUNKS]
        sub = prov.subgraph(keys)
        sub_lines = fill([f"- {e['source']} --{e['relation']}--> {e['target']} [{e['n_docs']}] "
                          f"\"{squeeze(e['evidence_here'] or e['evidence_example'])[:160]}\"" for e in sub],
                         SUB_BUDGET - len(H_SUB))
        matched = {}
        for ph in keywords + metrics:
            m = graphs.match(ph)
            if m:
                matched[ph] = m
        terms = [(ph, matched[ph][0]) for ph in keywords + metrics if ph in matched]
        pairs = [(a, b) for a in terms for b in terms if a[0] in keywords and b[0] in metrics and a[1] != b[1]]
        pairs += [(a, b) for i, a in enumerate(terms) for b in terms[i + 1:]
                  if a[0] in keywords and b[0] in keywords and a[1] != b[1]]
        uniq = {}
        for (pa, na), (pb, nb) in pairs:              # one pair per pair of nodes, whatever the order
            uniq.setdefault(frozenset((na, nb)), ((pa, na), (pb, nb)))
        pairs = list(uniq.values())
        per_pair, kinds = [], Counter()
        for (pa, na), (pb, nb) in pairs:
            pp = graphs.pair_paths(na, nb, pb)
            for k, v in pp.items():
                kinds[k] += len(v)
            # within a pair: shortest, depth-first, semantic, then the next shortest and depth-first ones
            seq = [x for grp in zip(*[pp["shortest"] + [None] * N_SHORTEST, pp["dfs"] + [None] * N_SHORTEST,
                                      pp["semantic"] + [None] * N_SHORTEST]) for x in grp if x]
            if seq:
                per_pair.append(seq)
        chosen, seen = [], set()
        while per_pair and len(chosen) < MAX_SHOW:          # round robin across pairs
            for seq in list(per_pair):
                while seq and path_key(seq[0]) in seen:
                    seq.pop(0)
                if not seq:
                    per_pair.remove(seq); continue
                p = seq.pop(0); seen.add(path_key(p)); chosen.append(p)
                if len(chosen) >= MAX_SHOW:
                    break
        path_lines = fill([fmt_path(p) for p in chosen], PATH_BUDGET - len(H_PATHS))
        info.update(matched=matched, n_pairs=len(pairs), paths_found=dict(kinds), n_paths_shown=len(path_lines),
                    n_subgraph=len(sub), n_subgraph_shown=len(sub_lines),
                    broad_steps_shown=sum(1 for p in chosen[:len(path_lines)] for _, e, _ in p if e["origin"] == "broad"),
                    sub_chunks=[f"{d}#{c}" for d, c in keys])
    used = (len(H_SUB) + sum(len(x) + 1 for x in sub_lines) if sub_lines else 0) + \
           (len(H_PATHS) + sum(len(x) + 1 for x in path_lines) if path_lines else 0)
    # excerpts fill what is left; the last one is cut to the budget, so both configurations get the same length
    room = BUDGET - used - len(H_EXCERPTS)
    ex_lines = []
    for i, d in enumerate(ranked, 1):
        x = f"[{i}] {squeeze(d['text'])[:EXCERPT_CHARS]}"
        if len(x) + 1 > room:
            if room > 200:
                ex_lines.append(x[:room - 1])
            break
        ex_lines.append(x); room -= len(x) + 1
    parts = [H_EXCERPTS + "\n".join(ex_lines)]
    if sub_lines:
        parts.append(H_SUB + "\n".join(sub_lines))
    if path_lines:
        parts.append(H_PATHS + "\n".join(path_lines))
    context = "\n\n".join(parts) + "\n"
    info.update(n_excerpts=len(ex_lines), excerpts=[ranked[i]["doc"] for i in range(len(ex_lines))],
                chars=dict(excerpts=sum(len(x) + 1 for x in ex_lines), subgraph=sum(len(x) + 1 for x in sub_lines),
                           paths=sum(len(x) + 1 for x in path_lines), total=len(context)))
    return context, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="preguntas.csv")
    ap.add_argument("--questions-limit", type=int, default=0)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--configs", nargs="*", default=NEW, choices=NEW)
    ap.add_argument("--model", default="google/gemini-2.5-flash")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--graph", default="grafo_v1_fus", help="domain graph (full texts), with provenance.jsonl")
    ap.add_argument("--broad", default="grafo_amplio_fus", help="broad graph (abstracts of neighbouring fields)")
    ap.add_argument("--md-dir", default=str(HOME / "schema-miner/anaerobic-digestion/papers-md"))
    ap.add_argument("--exclude", nargs="*", default=["heldout.txt", "corpus_exclude.txt"])
    ap.add_argument("--db", default="../agriwaste_derivadas_20260919.db")
    ap.add_argument("--heldout", default="heldout.txt")
    ap.add_argument("--base", default="agentes_v4")
    ap.add_argument("--out", default="agentes_v5")
    ap.add_argument("--emb-cache", default="emb_cache")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=20261128)
    a = ap.parse_args()

    qs = list(csv.DictReader(open(a.questions, encoding="utf-8")))
    if a.questions_limit:
        qs = qs[:a.questions_limit]
    full = [c for c in a.configs if c != "dense_rag"]
    n_calls = len(qs) * a.runs * (2 * ("dense_rag" in a.configs) + (2 if full else 0) + 3 * len(full))
    print(f"{len(qs)} questions x {a.runs} runs x {a.configs}: about {n_calls} model calls "
          f"(~{n_calls * 0.0025:.2f} $ with gemini-2.5-flash); cached calls are free")

    import kg_construir as K
    docs = K.load_docs(SimpleNamespace(md_dir=a.md_dir, abstracts=None, wos=None, max_abstracts=0, exclude=a.exclude))
    emb_p, emb_n = Embedder(EMB_PASSAGES, a.emb_cache), Embedder(EMB_NODES, a.emb_cache)
    dense = idx = prov = graphs = None
    if "dense_rag" in a.configs:
        pieces = [dict(doc=k, text=c) for k, d in docs.items() for c in K.chunks(d["text"], 1500)]
        dense = Dense(pieces, emb_p, "passages1500")
        print(f"dense_rag index: {len(docs)} articles, {len(pieces)} passages (the passages of rag)")
    if full:
        # passages inside the 6,000-character chunks of kg_construir.py, so that each passage knows its chunk
        sec = [dict(doc=k, chunk=ci, text=p) for k, d in docs.items()
               for ci, c in enumerate(K.chunks(d["text"], 6000)) for p in K.chunks(c, 1500)]
        idx = Dense(sec, emb_p, "passages_in_chunks")
        print(f"agent index: {len(sec)} passages")
    if "graph_agent_full" in a.configs:
        prov = Provenance(a.graph)
        graphs = Graphs(a.graph, a.broad, emb_n)
        hit = sum(1 for d in idx.docs if (d["doc"], d["chunk"]) in prov.by_chunk) / max(1, len(idx.docs))
        print(f"graphs: {dict(graphs.n_by_origin)} relations, {len(graphs.names)} nodes; "
              f"passages whose section has relations: {hit:.0%}")

    if a.dry_run:
        for q in qs[:3]:
            words = [w for w in re.findall(r"[a-z][a-z\-]{3,}", q["question"].lower())][:6]
            plan = {"sub_questions": [q["question"]]}
            ev = {"keywords": words[:-1], "metrics": ["methane yield"]}
            for cfg in full:
                ctx, info = agent_context(cfg, q["question"], plan, ev, idx, prov, graphs)
                print(f"\n== {q['id']} {cfg} (keywords from the question's words, no planner): "
                      f"{json.dumps({k: v for k, v in info.items() if k not in ('excerpts', 'sub_chunks')})}")
                if cfg == "graph_agent_full":
                    print(ctx[ctx.find(H_PATHS):][:1500] if H_PATHS in ctx else "(no paths)")
            if dense:
                print(f"{q['id']} dense_rag: " + "; ".join(d["doc"] for d in dense.top(q["question"])))
        return

    base = Path(a.base); out = Path(a.out)
    if not (base / "hypotheses.jsonl").exists() or not (base / "cache").is_dir():
        sys.exit(f"{base}/hypotheses.jsonl or {base}/cache not found: --base must be the run with the other configurations")
    out.mkdir(exist_ok=True)
    if not (out / "cache").exists():
        os.symlink((base / "cache").resolve(), out / "cache")
    llm = LLM(a.model, base / "cache", K.api_key())
    cdb = CheckDB(a.db, a.heldout)

    def task(q, cfg, run):
        question = q["question"]
        if cfg == "dense_rag":
            items = "\n".join(f"[{i}] {squeeze(d['text'])[:1200]}" for i, d in enumerate(dense.top(question), 1))
            hyps = llm(GEN.format(question=question, context=CTX_RAG.format(items=items), use_context=USE_CTX),
                       a.temperature, f"gen-dense_rag-run{run}").get("hypotheses", [])[:3]
            claims = llm(EXTRACT.format(hypotheses=fmt_hyps(hyps)), 0, "extract").get("claims", [])
            return dict(qid=q["id"], config=cfg, run=run, hypotheses=hyps, claims=check_claims(cdb, claims))
        plan = llm(PLAN.format(question=question), a.temperature, f"full-plan-run{run}")
        subqs = "\n".join(f"- {s}" for s in plan.get("sub_questions", [])[:3]) or "- (none)"
        ev = llm(EVALUATE.format(question=question, subqs=subqs), a.temperature, f"full-evaluate-run{run}")
        context, info = agent_context(cfg, question, plan, ev, idx, prov, graphs)
        draft = llm(ENGINEER.format(question=question, subqs=subqs, keywords=", ".join(info["keywords"]) or "-",
                                    metrics=", ".join(info["metrics"]) or "-", context=context,
                                    use_context=USE_CTX_CONCRETE),
                    a.temperature, f"full-engineer-{cfg}-run{run}").get("hypotheses", [])[:3]
        seen, ex = set(), []
        for h in draft:
            for d in idx.top(h.get("hypothesis", "") + " " + h.get("rationale", ""), k=2, per_doc=1):
                if d["doc"] + d["text"][:50] not in seen:
                    seen.add(d["doc"] + d["text"][:50]); ex.append(d)
        excerpts = "\n".join(f"[{i}] {squeeze(d['text'])[:1000]}" for i, d in enumerate(ex, 1))
        hyps = llm(CORROBORATE.format(question=question, hypotheses=fmt_hyps(draft), excerpts=excerpts),
                   a.temperature, f"full-corroborate-{cfg}-run{run}").get("hypotheses", [])[:3]
        claims = llm(EXTRACT.format(hypotheses=fmt_hyps(hyps)), 0, "extract").get("claims", [])
        return dict(qid=q["id"], config=cfg, run=run, hypotheses=hyps, claims=check_claims(cdb, claims),
                    agent=dict(info, plan=plan, evaluator=ev, draft=draft, context=context,
                               corroborator_excerpts=[d["doc"] for d in ex]))

    recs = []
    # planner and evaluator first for graph_agent_full, so that agent_full_nograph finds them in the cache
    order = {"dense_rag": 0, "graph_agent_full": 1, "agent_full_nograph": 2}
    jobs = [(q, cfg, run) for q in qs for run in range(1, a.runs + 1) for cfg in a.configs]
    phases = [[j for j in jobs if order[j[1]] < 2], [j for j in jobs if order[j[1]] == 2]]
    for phase in phases:
        with ThreadPoolExecutor(a.workers) as exe:
            futs = {exe.submit(task, *j): j for j in phase}
            for i, f in enumerate(as_completed(futs), 1):
                try:
                    recs.append(f.result())
                except RuntimeError as e:
                    if "402" in str(e):
                        sys.exit(f"stopped: {e}; re-run after topping up, finished calls are cached")
                    print(f"  {futs[f][0]['id']} {futs[f][1]} run {futs[f][2]}: {e}")
                if i % 20 == 0:
                    print(f"  {i}/{len(phase)}; calls {dict(llm.calls)}", flush=True)

    # ------------------------------------------------------------ merge with the other configurations
    others = [json.loads(l) for l in open(base / "hypotheses.jsonl", encoding="utf-8")]
    qids = {q["id"] for q in qs}
    others = [r for r in others if r["config"] not in a.configs and r["qid"] in qids and r["run"] <= a.runs]
    allrecs = sorted(others + recs, key=lambda r: (r["qid"], r["config"], r["run"]))
    with open(out / "hypotheses.jsonl", "w", encoding="utf-8") as fh:
        for r in allrecs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "agent_example.txt", "w", encoding="utf-8") as fh:
        for r in sorted((r for r in recs if "agent" in r), key=lambda r: (r["qid"], r["run"], r["config"]))[:6]:
            ag = r["agent"]
            fh.write(f"== {r['qid']} {r['config']} run {r['run']}\nplan {json.dumps(ag['plan'])}\n"
                     f"evaluator {json.dumps(ag['evaluator'])}\nmatched {json.dumps(ag.get('matched', {}))}\n"
                     f"chars {ag['chars']}\n{ag['context']}\n\n")

    cols = ["qid", "config", "run", "h", "factor", "factor_kind", "direction", "outcome", "substrate", "magnitude",
            "conditions", "shape", "status", "level", "variable", "test", "verdict", "n_studies", "votes_for",
            "votes_against", "details"]
    rows = [dict({k: "" for k in cols}, qid=r["qid"], config=r["config"], run=r["run"], **c)
            for r in allrecs for c in r["claims"]]
    with open(out / "claims.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

    def summarize(rs):
        st = Counter(r["status"] for r in rs)
        ver = Counter(r["verdict"] for r in rs if r["status"] == "checked")
        dec = ver["supported"] + ver["contradicted"]
        wd = st["checked"] - ver["no_data"]
        return dict(claims=len(rs), checkable_share=round(st["checked"] / len(rs), 3) if rs else None,
                    with_data_share=round(wd / len(rs), 3) if rs else None,
                    supported_of_decided=round(ver["supported"] / dec, 3) if dec else None,
                    verdicts=dict(ver), levels=dict(Counter(r["level"] for r in rs if r["status"] == "checked")))

    def agent_stats(cfg):
        ags = [r["agent"] for r in recs if r["config"] == cfg]
        if not ags:
            return None
        m = lambda f: round(sum(f(x) for x in ags) / len(ags), 1)
        s = dict(runs=len(ags), excerpts=m(lambda x: x["n_excerpts"]), chars_total=m(lambda x: x["chars"]["total"]),
                 chars_excerpts=m(lambda x: x["chars"]["excerpts"]))
        if cfg == "graph_agent_full":
            s.update(matched=m(lambda x: len(x["matched"])), pairs=m(lambda x: x["n_pairs"]),
                     paths_shown=m(lambda x: x["n_paths_shown"]), subgraph_shown=m(lambda x: x["n_subgraph_shown"]),
                     broad_steps_shown=m(lambda x: x["broad_steps_shown"]),
                     no_paths_share=round(sum(x["n_paths_shown"] == 0 for x in ags) / len(ags), 3))
        return s

    configs = sorted({r["config"] for r in allrecs})
    summary = {"questions": len(qs), "runs": a.runs, "calls": dict(llm.calls), "usage": dict(llm.usage),
               "agents": {c: agent_stats(c) for c in full}, "by_config": {}}
    for cfg in configs:
        rs = [r for r in rows if r["config"] == cfg]
        s = summarize(rs)
        nh = sum(len(r["hypotheses"]) for r in allrecs if r["config"] == cfg)
        s["hypotheses"] = nh; s["claims_per_hypothesis"] = round(len(rs) / nh, 2) if nh else None
        summary["by_config"][cfg] = s
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # ------------------------------------------------------------ quick look only (the protocol analysis is separate)
    def per_q(cfg, metric):
        by = defaultdict(list)
        for r in rows:
            if r["config"] != cfg:
                continue
            if metric == "with_data":
                by[r["qid"]].append(r["status"] == "checked" and r["verdict"] != "no_data")
            elif r["status"] == "checked" and r["verdict"] in ("supported", "contradicted"):
                by[r["qid"]].append(r["verdict"] == "supported")
        return {k: sum(v) / len(v) for k, v in by.items() if v}

    rng = random.Random(a.seed)
    paired = {}
    for x, y in [("graph_agent_full", "agent_full_nograph"), ("dense_rag", "rag"),
                 ("graph_agent_full", "graph_agent"), ("agent_full_nograph", "agent_nograph")]:
        if x not in configs or y not in configs:
            continue
        d = {}
        for metric in ("with_data", "supported_of_decided"):
            px, py = per_q(x, metric), per_q(y, metric)
            ks = sorted(set(px) & set(py))
            if len(ks) < 3:
                continue
            diffs = [px[k] - py[k] for k in ks]
            bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(2000))
            d[metric] = dict(diff_points=round(100 * sum(diffs) / len(diffs), 1),
                             ci95=[round(100 * bs[50], 1), round(100 * bs[1949], 1)], questions=len(ks))
        paired[f"{x} - {y}"] = d
    (out / "paired.json").write_text(json.dumps(paired, indent=2))

    print(json.dumps({"calls": summary["calls"], "agents": summary["agents"]}, indent=2))
    for cfg in configs:
        s = summary["by_config"][cfg]
        print(f"{cfg:20s} claims/hyp {s['claims_per_hypothesis']}  checkable {s['checkable_share']}  "
              f"with data {s['with_data_share']}  supported of decided {s['supported_of_decided']}")
    print(json.dumps(paired, indent=2))
    cost = summary["usage"].get("cost")
    print(f"\ncost of this run: {cost:.3f} $" if cost is not None else "")
    print(f"written: {out}/hypotheses.jsonl, claims.csv, summary.json, paired.json, agent_example.txt")


if __name__ == "__main__":
    main()
