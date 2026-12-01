#!/usr/bin/env python3
"""Experiment I, step 3 (protocol v5): language models predict the measured BMP of the benchmark cases.

Cases: bmp_bench/cases.csv (kg_bmp_benchmark.py). Evaluated: every test_temporal case (46, studies of 2025 or later)
and a fixed dev sample (one case per dev study, the one with the lowest sha1(seed:case_id); 60 cases).
The model sees the annotated conditions of the case (never the BMP or the leaking variables) and returns one number.

Configurations (the agents of Experiment II, kg_agente_full.py, unchanged except the output):
  llm                 the model alone (one call)
  rag                 the model with 6 BM25 excerpts of the full-text corpus, as rag in kg_agentes.py (one call)
  graph_agent_full    planner, evaluator, dense retrieval, domain subgraph, keyword-to-node matching and paths over the
                      domain and broad graphs, engineer, corroborator; retrieval, traversal and context budget are those
                      of kg_agente_full.agent_context, called as it is
  agent_full_nograph  the same agent without the graph; the budget is filled with more excerpts (as in Experiment II)
The planner and evaluator calls are shared by the two agents (same prompt and cache tag).

The case's own article is removed from everything the model can read:
  - the passages of the full-text corpus (BM25 and dense) whose document is the article: the document key equals the
    normalized DOI, or the DOI or the first 10 words of the title appear in its first 6,000 characters;
  - the relations of the domain graph and of the broad graph: each relation keeps only the documents that are not the
    article (n_docs is recounted); a relation supported only by the article is dropped; an evidence sentence that came
    from the article is replaced by one from another document;
  - the broad graph's own abstract of the article (DOI or title match in abstracts_amplio.jsonl).
Studies in heldout.txt and corpus_exclude.txt are already outside the corpus and the graphs (as in Experiment II).

Runs: 3 per test case and configuration, 1 per dev case, at temperature 0.7 (as Experiment II); the prediction is the
median of the valid runs. A run is valid if it returns a number between 1 and 1,500 mL CH4/g VS. A case with no valid run gets the median
BMP of the dev cases and is counted as missing.

Analysis (written to <out>/summary.json and printed):
  MAE, RMSE, R2 per configuration with 95 % intervals (bootstrap over studies, 2,000 resamples), on the test cases and
  on the dev sample; the reference models of step 2 on the same cases (bmp_bench/baselines/predictions.csv);
  paired contrasts of the absolute error (A - B, mean over cases; bootstrap over studies; two-sided p).
  Primary (test): graph_agent_full - agent_full_nograph.
  Secondary (test, Holm): llm, rag, agent_full_nograph and graph_agent_full - curated median by class; rag - llm.
  The dev sample is reported the same way but is exploratory: the model may have read those articles in training.
  Treated-control pairs with both cases evaluated: direction accuracy (exploratory).

Usage:
  python3 kg_bmp_llm.py --dry-run                    # no model calls: sample, exclusion, context sizes, cost
  python3 kg_bmp_llm.py --run --max-usd 3            # every call cached in <out>/cache; stops when this session has
                                                     # spent the budget; re-running continues from the cache
  python3 kg_bmp_llm.py --analyze                    # analysis only, from the cache (no calls)
"""
import argparse
import csv
import hashlib
import json
import random
import re
import statistics
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kg_agente_full as F  # noqa: E402
import kg_construir as K  # noqa: E402
from kg_agente_full import (BUDGET, EMB_NODES, EMB_PASSAGES, EVALUATE, PLAN, Dense, Embedder, Graphs,  # noqa: E402
                            Provenance, agent_context)
from kg_agentes import BM25, GENERIC_NODES, HOME, LLM, sing, squeeze, toks  # noqa: E402

CONFIGS = ["llm", "rag", "graph_agent_full", "agent_full_nograph"]
PRICE = {"google/gemini-2.5-flash": (0.30, 2.50),           # $ per million prompt / completion tokens (OpenRouter)
         "meta-llama/llama-3.3-70b-instruct": (0.59, 0.79)}  # list price on 2026-12-01; the run uses usage.cost if given
LO, HI = 1.0, 1500.0
REF = "curated|median_class"
SECONDARY = [("llm", REF), ("rag", REF), ("agent_full_nograph", REF), ("graph_agent_full", REF), ("rag", "llm")]
PRIMARY = ("graph_agent_full", "agent_full_nograph")
BASELINES = ["curated|median_global", "curated|median_class", "curated|random_forest", "curated|xgboost",
             "curated+automatic|median_class", "curated+automatic|random_forest"]

CLASS_TEXT = {"manure_slurry": "manure or slurry", "lignocellulosic": "lignocellulosic biomass",
              "mixed_complex": "mixed or complex waste", "unknown": "not classified"}
NUM_TEXT = [("ts_pct", "total solids (TS)", "% of fresh matter"), ("vs_ts", "volatile solids / total solids", ""),
            ("isr", "inoculum to substrate ratio", "g VS/g VS"), ("cn_ratio", "C/N ratio", ""),
            ("ph_initial", "initial pH", ""), ("hrt_days", "retention time or test duration", "days"),
            ("bmp_theoretical_elemental", "theoretical methane potential from the elemental composition (Buswell)",
             "mL CH4/g VS")]
COMP = [("C_pct_ts", "C"), ("H_pct_ts", "H"), ("N_pct_ts", "N"), ("O_pct_ts", "O"), ("S_pct_ts", "S"),
        ("lignin_pct_ts", "lignin"), ("cellulose_pct_ts", "cellulose"), ("hemicellulose_pct_ts", "hemicellulose"),
        ("protein_pct_ts", "protein"), ("lipid_pct_ts", "lipid"), ("carbohydrate_pct_ts", "carbohydrate")]

ASK = ("Predict the ultimate methane yield measured in this experiment, in mL CH4 per g of volatile solids added "
       "(mL CH4/g VS).\nGive one number, your best estimate, not a range.\n")
OUT = 'Return only JSON: {{"bmp": <number>, "rationale": "<at most two sentences>"}}'

PREDICT = """You are an expert in anaerobic digestion and biogas production.

An anaerobic digestion experiment was run under these conditions:
{case}
{context}
""" + ASK + "{use_context}" + OUT
CTX_RAG = "\nExcerpts from the scientific literature (other studies, not this experiment):\n{items}\n"
USE_RAG = "Use the excerpts where they help; do not cite references.\n"

QUESTION = "Predict the ultimate methane yield (mL CH4/g VS) of this anaerobic digestion experiment:\n{case}"

ENGINEER = """You are an expert in anaerobic digestion and biogas production, the engineer of a team that predicts the
outcome of experiments.

Task: {question}
Sub-questions from the planner:
{subqs}
Keywords: {keywords}. Metrics: {metrics}.

{context}
Reason across the material above: it can point to a mechanism or to a less obvious factor. The material comes from
other studies, not from this experiment. Do not cite references.
""" + ASK + OUT

CORROBORATE = """You predicted the ultimate methane yield of this anaerobic digestion experiment:
{case}
Prediction: {bmp} mL CH4/g VS. Rationale: {rationale}

Excerpts from the scientific literature retrieved for this prediction (other studies, not this experiment):
{excerpts}

Check the prediction against the excerpts. Keep it where they support it or do not address it; correct it where they
show that it is too high or too low for this substrate and these conditions. Do not cite or mention the excerpts.
""" + OUT


# ---------------------------------------------------------------- cases
def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fmt(v):
    return f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"


def describe(c):
    lines = [f"- substrate: {c['substrate']} (class: {CLASS_TEXT.get(c['substrate_class'], c['substrate_class'])})"]
    if c["treatment"].strip():
        lines.append(f"- treatment or condition, as labelled in the study: {c['treatment']}")
    if c["co_substrate"].strip():
        lines.append(f"- co-substrate: {c['co_substrate']}")
    if c["inoculum"].strip():
        lines.append(f"- inoculum: {c['inoculum']}")
    if c["reactor"]:
        lines.append(f"- reactor: {c['reactor']}")
    t = fnum(c["temperature_c"])
    if c["temperature_regime"] or t is not None:
        lines.append("- temperature: " + ", ".join(x for x in (c["temperature_regime"], f"{fmt(t)} °C" if t is not None
                                                                 else "") if x))
    for k, name, unit in NUM_TEXT:
        v = fnum(c[k])
        if v is not None:
            lines.append(f"- {name}: {fmt(v)}" + (f" {unit}" if unit else ""))
    comp = [f"{name} {fmt(fnum(c[k]))}" for k, name in COMP if fnum(c[k]) is not None]
    if comp:
        lines.append("- composition (% of TS): " + ", ".join(comp))
    return "\n".join(lines)


def select(cases, seed, per_study=2):
    test = [c for c in cases if c["split"] == "test_temporal"]
    by = defaultdict(list)
    for c in cases:
        if c["split"] == "dev":
            by[c["study_key"]].append(c)
    h = lambda c: hashlib.sha1(f"{seed}:{c['case_id']}".encode()).hexdigest()
    dev = [c for sk in sorted(by) for c in sorted(by[sk], key=h)[:per_study]]
    return test, dev


def parse_bmp(out):
    v = out.get("bmp") if isinstance(out, dict) else None
    if isinstance(v, str):
        m = re.search(r"-?\d+(\.\d+)?", v.replace(",", ""))
        v = float(m.group()) if m else None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if LO <= v <= HI else None


# ---------------------------------------------------------------- the case's own article
def words(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).split()


def title_key(title):
    w = words(title)
    return " ".join(w[:10]) if len(w) >= 6 else ""


def own_docs(study, docs, heads):
    """keys of the corpus documents that are the study's article"""
    doi = (study["doi"] or "").strip().lower()
    nd = K.norm_doi(doi) if doi else ""
    tk = title_key(study["title"])
    out = set()
    for k in docs:
        kl = k.lower()
        raw, normd = heads[k]
        if (nd and kl == nd) or (doi and doi in raw) or (tk and tk in normd):
            out.add(k)
    return out


def own_abstracts(study, abstracts):
    doi = (study["doi"] or "").strip().lower()
    nd = K.norm_doi(doi) if doi else ""
    tk = title_key(study["title"])
    return {key for key, (d, t) in abstracts.items() if (nd and d == nd) or (tk and title_key(t) == tk)}


class Evidence:
    """(source, relation, target) -> [(doc, evidence)] from provenance.jsonl, to replace an evidence sentence"""
    def __init__(self, gdirs):
        self.by = defaultdict(list)
        for g in gdirs:
            p = Path(g) / "provenance.jsonl"
            if g and p.exists():
                for line in open(p, encoding="utf-8"):
                    r = json.loads(line)
                    self.by[(r["source"], r["relation"], r["target"])].append((r["doc"], r.get("evidence") or ""))


def edge_docs(e):
    return set(x for x in (e.get("docs") or "").split(";") if x)


def adjust(e, removed, evid):
    """the relation without the removed documents; None if nothing is left"""
    ds = edge_docs(e)
    hit = ds & removed
    if not hit:
        return e
    left = ds - hit
    if not left:
        return None
    e = dict(e, n_docs=str(len(left)), docs=";".join(sorted(left)))
    ev = evid.by.get((e["source"], e["relation"], e["target"]), [])
    if any(d in hit and x == e.get("evidence_example") for d, x in ev):
        e["evidence_example"] = next((x for d, x in ev if d in left and x), "")
    if e.get("evidence_here") and any(d in hit and x == e["evidence_here"] for d, x in ev):
        e["evidence_here"] = ""
    return e


class GraphView(Graphs):
    """kg_agente_full.Graphs over the same nodes and embeddings, without the removed documents"""
    def __init__(self, base, removed, evid):
        self.types, self.emb, self.names, self.pos, self.N = base.types, base.emb, base.names, base.pos, base.N
        self.edges = [x for x in (adjust(e, removed, evid) for e in base.edges) if x is not None]
        self.n_by_origin = Counter(e["origin"] for e in self.edges)
        adj = defaultdict(list)
        for e in self.edges:
            adj[e["source"]].append((e["target"], e)); adj[e["target"]].append((e["source"], e))
        self.degree = {n: len(v) for n, v in adj.items()}
        self.cap = {}
        for n, lst in adj.items():
            best = {}
            for v, e in sorted(lst, key=lambda x: -F.weight(x[1])):
                if v not in GENERIC_NODES and v not in best:
                    best[v] = e
                if len(best) >= F.BRANCH:
                    break
            self.cap[n] = list(best.items())
        self.rcap = defaultdict(list)
        for u, lst in self.cap.items():
            for v, e in lst:
                self.rcap[v].append((u, e))
        self.alive = np.array([n in self.degree for n in self.names])

    def match(self, phrase):
        if not phrase.strip():
            return None
        s = np.where(self.alive, self.N @ self.emb.vec(phrase), -1.0)
        i = int(np.argmax(s))
        return (self.names[i], round(float(s[i]), 3)) if s[i] >= F.MATCH_MIN else None


class ProvView:
    def __init__(self, base, removed, evid):
        self.base, self.removed, self.evid = base, removed, evid
        self.by_chunk = base.by_chunk

    def subgraph(self, keys):
        out = [x for x in (adjust(e, self.removed, self.evid) for e in self.base.subgraph(keys)) if x is not None]
        return sorted(out, key=lambda e: (e["relation"] in F.SIGNED, int(e["n_docs"] or 0)), reverse=True)


class DenseView:
    """kg_agente_full.Dense without the passages of the excluded documents"""
    def __init__(self, dense, excl):
        self.d, self.excl, self.docs = dense, excl, dense.docs

    def top(self, query, k=6, per_doc=2):
        out, per = [], Counter()
        for i in self.d.order(query):
            d = self.docs[i]
            if d["doc"] in self.excl or per[d["doc"]] >= per_doc:
                continue
            out.append(d); per[d["doc"]] += 1
            if len(out) >= k:
                break
        return out

    def merged(self, queries, n, per_doc=2):
        orders = [iter(self.d.order(q)) for q in queries if q.strip()]
        out, seen, per = [], set(), Counter()
        while orders and len(out) < n:
            for it in list(orders):
                for i in it:
                    d = self.docs[i]
                    if i in seen or d["doc"] in self.excl or per[d["doc"]] >= per_doc:
                        continue
                    seen.add(i); per[d["doc"]] += 1; out.append(d)
                    break
                else:
                    orders.remove(it)
                if len(out) >= n:
                    break
        return out


class BM25Ex(BM25):
    def top(self, query, k=6, per_doc=2, excl=frozenset()):
        q = [sing(w) for w in toks(query)]
        scores = []
        for i, t in enumerate(self.tf):
            s = sum(self.idf.get(w, 0) * t[w] * (self.k1 + 1) /
                    (t[w] + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)) for w in q if w in t)
            scores.append((s, i))
        out, per = [], Counter()
        for s, i in sorted(scores, reverse=True):
            d = self.docs[i]
            if d["doc"] in excl or per[d["doc"]] >= per_doc:
                continue
            out.append(d); per[d["doc"]] += 1
            if len(out) >= k:
                break
        return out


# ---------------------------------------------------------------- statistics
def boot_idx(studies, n, seed):
    keys = sorted(studies); rng = random.Random(seed)
    for _ in range(n):
        yield np.array([i for k in (rng.choice(keys) for _ in keys) for i in studies[k]])


def core(y, p, idx):
    e = p[idx] - y[idx]
    ss = ((y[idx] - y[idx].mean()) ** 2).sum()
    return dict(mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e ** 2).mean())),
                r2=float(1 - (e ** 2).sum() / ss) if ss > 0 else float("nan"))


def ci(xs):
    xs = sorted(x for x in xs if x == x)
    return [round(xs[int(0.025 * (len(xs) - 1))], 2), round(xs[int(0.975 * (len(xs) - 1))], 2)] if xs else None


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj


def analyze(cases, preds, baselines, pairs, n_boot, seed):
    """preds: {config: {case_id: prediction}}; returns the summary for this set of cases"""
    y = np.array([float(c["bmp"]) for c in cases])
    studies = defaultdict(list)
    for i, c in enumerate(cases):
        studies[c["study_key"]].append(i)
    models = {**{m: preds[m] for m in preds}, **{b: baselines[b] for b in BASELINES if b in baselines}}
    P = {m: np.array([v[c["case_id"]] for c in cases], dtype=float) for m, v in models.items()
         if all(c["case_id"] in v for c in cases)}
    boots = list(boot_idx(studies, n_boot, seed))
    res = {}
    for m, p in P.items():
        r = {k: round(v, 3) for k, v in core(y, p, np.arange(len(y))).items()}
        bs = [core(y, p, b) for b in boots]
        r.update({f"{k}_ci95": ci([b[k] for b in bs]) for k in ("mae", "rmse", "r2")})
        by = defaultdict(list)
        for i, c in enumerate(cases):
            by[c["substrate_class"]].append(abs(p[i] - y[i]))
        r["mae_by_class"] = {k: [round(float(np.mean(v)), 1), len(v)] for k, v in sorted(by.items())}
        res[m] = r

    def contrast(a, b):
        if a not in P or b not in P:
            return None
        d = np.abs(P[a] - y) - np.abs(P[b] - y)
        bs = np.array([d[i].mean() for i in boots])
        p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
        return dict(diff_mae=round(float(d.mean()), 2), ci95=ci(bs.tolist()), p=round(float(p), 4))
    prim = contrast(*PRIMARY)
    sec = {f"{a} - {b}": contrast(a, b) for a, b in SECONDARY}
    ok = [k for k, v in sec.items() if v]
    for k, h in zip(ok, holm([sec[k]["p"] for k in ok])):
        sec[k]["holm"] = round(h, 4)

    ids = {c["case_id"] for c in cases}
    pr = [p for p in pairs if p["treated_case"] in ids and p["control_case"] in ids]
    pair_res = {}
    for m, v in models.items():
        hits = []
        for p in pr:
            t, c0 = v.get(p["treated_case"]), v.get(p["control_case"])
            if t is None or not c0:
                continue
            eff = (t - c0) / c0
            hits.append(("increase" if eff > 0.05 else "decrease" if eff < -0.05 else "no_change") == p["direction"])
        if hits:
            pair_res[m] = dict(n=len(hits), direction_accuracy=round(sum(hits) / len(hits), 3))
    return dict(n_cases=len(cases), n_studies=len(studies), bmp_mean=round(float(y.mean()), 1), metrics=res,
                primary={f"{PRIMARY[0]} - {PRIMARY[1]}": prim}, secondary=sec, pairs=pair_res)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="bmp_bench")
    ap.add_argument("--baselines", default="bmp_bench/baselines/predictions.csv")
    ap.add_argument("--titles", default="bmp_bench/studies.csv", help="study_key, doi, year, title of the curated studies")
    ap.add_argument("--configs", nargs="*", default=CONFIGS, choices=CONFIGS)
    ap.add_argument("--runs", type=int, default=3, help="runs per test case")
    ap.add_argument("--dev-runs", type=int, default=1, help="runs per case of the dev sample (exploratory)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--model", default="meta-llama/llama-3.3-70b-instruct",
                    help="protocol v5, deviation 1: google/gemini-2.5-flash was retired by OpenRouter on 2026-12-01")
    ap.add_argument("--graph", default="grafo_v1_fus")
    ap.add_argument("--broad", default="grafo_amplio_fus")
    ap.add_argument("--abstracts", default="abstracts_amplio.jsonl", help="abstracts of the broad graph")
    ap.add_argument("--md-dir", default=str(HOME / "schema-miner/anaerobic-digestion/papers-md"))
    ap.add_argument("--exclude", nargs="*", default=["heldout.txt", "corpus_exclude.txt"])
    ap.add_argument("--emb-cache", default="emb_cache")
    ap.add_argument("--v5", default="", help="summary.json of Experiment II with the same model, for the token estimate "
                                             "(default: agentes_llama/ for Llama, agentes_v5/ for Gemini)")
    ap.add_argument("--out", default="bmp_llm")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--per-study", type=int, default=1)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--max-usd", type=float, default=0.0)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--analyze", action="store_true")
    a = ap.parse_args()

    cases = list(csv.DictReader(open(Path(a.bench) / "cases.csv", encoding="utf-8")))
    pairs = list(csv.DictReader(open(Path(a.bench) / "pairs.csv", encoding="utf-8")))
    test, dev = select(cases, a.seed, a.per_study)
    todo = test + dev
    dev_median = statistics.median(float(c["bmp"]) for c in cases if c["split"] == "dev")
    print(f"cases: {len(test)} test ({len({c['study_key'] for c in test})} studies) + {len(dev)} dev sample "
          f"({len({c['study_key'] for c in dev})} studies, at most {a.per_study} per study); dev median {dev_median}")

    base_pred = defaultdict(dict)
    if Path(a.baselines).exists():
        for r in csv.DictReader(open(a.baselines, encoding="utf-8")):
            for k, v in r.items():
                if "|" in k and v != "":
                    base_pred[k][r["case_id"]] = float(v)
    else:
        print(f"WARNING: {a.baselines} not found: no reference models in the analysis")

    titles = {}
    if Path(a.titles).is_file():
        titles = {r["study_key"]: r["title"] or "" for r in csv.DictReader(open(a.titles, encoding="utf-8"))}
    else:
        print(f"note: {a.titles} not found: the own article is matched by DOI only")
    study = {}
    for c in todo:
        study.setdefault(c["study_key"], dict(doi=c["doi"], title=titles.get(c["study_key"], "")))

    out = Path(a.out); out.mkdir(exist_ok=True)
    need_corpus = not a.analyze and bool(set(a.configs) - {"llm"})
    full = [c for c in a.configs if c in ("graph_agent_full", "agent_full_nograph")]
    docs, removed, removed_abs, rag, idx, prov, graphs, evid = {}, {}, {}, None, None, None, None, None
    if need_corpus:
        docs = K.load_docs(SimpleNamespace(md_dir=a.md_dir, abstracts=None, wos=None, max_abstracts=0,
                                           exclude=a.exclude))
        heads = {k: (v["text"][:6000].lower(), " ".join(words(v["text"][:6000]))) for k, v in docs.items()}
        abstracts = {}
        if Path(a.abstracts).exists():
            for line in open(a.abstracts, encoding="utf-8"):
                w = json.loads(line)
                abstracts[K.norm_doi(w.get("doi")) or w["id"]] = (K.norm_doi(w.get("doi")), w.get("title") or "")
        for sk, st in study.items():
            removed[sk] = own_docs(st, docs, heads)
            removed_abs[sk] = own_abstracts(st, abstracts)
        if "rag" in a.configs:
            rag = BM25Ex([dict(doc=k, text=c) for k, d in docs.items() for c in K.chunks(d["text"], 1500)])
        if full:
            emb_p = Embedder(EMB_PASSAGES, a.emb_cache)
            sec = [dict(doc=k, chunk=ci, text=p) for k, d in docs.items()
                   for ci, c in enumerate(K.chunks(d["text"], 6000)) for p in K.chunks(c, 1500)]
            idx = Dense(sec, emb_p, "passages_in_chunks")
        if "graph_agent_full" in a.configs:
            prov = Provenance(a.graph)
            graphs = Graphs(a.graph, a.broad, Embedder(EMB_NODES, a.emb_cache))
            evid = Evidence([a.graph, a.broad])
            nd = Counter(len(edge_docs(e)) == int(e["n_docs"] or 0) for e in graphs.edges)
            print(f"graphs: {dict(graphs.n_by_origin)} relations; n_docs equals the documents listed: "
                  f"{nd[True]}/{sum(nd.values())}")
        found = {sk: (len(removed[sk]), len(removed_abs[sk])) for sk in study}
        print(f"corpus: {len(docs)} full texts after the exclude lists; own article found in the corpus for "
              f"{sum(1 for v in found.values() if v[0])}/{len(study)} studies, in the broad abstracts for "
              f"{sum(1 for v in found.values() if v[1])}")
        multi = {sk: sorted(removed[sk]) for sk in study if len(removed[sk]) > 1}
        if multi:
            print(f"  WARNING: more than one document matched for {len(multi)} studies (check): "
                  f"{json.dumps(dict(list(multi.items())[:5]))}")

    views, lock = {}, threading.Lock()

    def view(sk):
        with lock:
            if sk not in views:
                rm = removed.get(sk, set()) | removed_abs.get(sk, set())
                gv = GraphView(graphs, rm, evid) if graphs else None
                views[sk] = dict(idx=DenseView(idx, removed.get(sk, set())) if idx else None, graphs=gv,
                                 prov=ProvView(prov, rm, evid) if prov else None,
                                 n_rel_removed=len(graphs.edges) - len(gv.edges) if gv else 0)
            return views[sk]

    def prompts_for(c, cfg, plan=None, ev=None, draft=None):
        desc = describe(c); sk = c["study_key"]
        if cfg == "llm":
            return PREDICT.format(case=desc, context="", use_context="")
        if cfg == "rag":
            ex = rag.top(desc, excl=frozenset(removed.get(sk, ())))
            items = "\n".join(f"[{i}] {squeeze(d['text'])[:1200]}" for i, d in enumerate(ex, 1))
            return PREDICT.format(case=desc, context=CTX_RAG.format(items=items), use_context=USE_RAG)
        v = view(sk)
        q = QUESTION.format(case=desc)
        subqs = "\n".join(f"- {s}" for s in (plan or {}).get("sub_questions", [])[:3]) or "- (none)"
        context, info = agent_context(cfg, q, plan or {}, ev or {}, v["idx"], v["prov"], v["graphs"])
        return ENGINEER.format(question=q, subqs=subqs, keywords=", ".join(info["keywords"]) or "-",
                               metrics=", ".join(info["metrics"]) or "-", context=context), info

    # ------------------------------------------------------------ dry run
    if a.dry_run:
        c = test[0]
        print(f"\n== example case {c['case_id']} ({c['study_key']}), measured BMP hidden\n{describe(c)}")
        sizes = defaultdict(list)
        for c in todo:
            sizes["llm"].append(len(prompts_for(c, "llm")))
            if rag:
                sizes["rag"].append(len(prompts_for(c, "rag")))
        for c in (test[:3] + dev[:3]) if full else []:
            w = [x for x in re.findall(r"[a-z][a-z\-]{3,}", describe(c).lower())][:6]
            plan, ev = {"sub_questions": [c["substrate"]]}, {"keywords": w[:5], "metrics": ["methane yield"]}
            for cfg in full:
                p, info = prompts_for(c, cfg, plan, ev)
                sizes[cfg].append(len(p))
                print(f"{c['case_id']} {cfg}: removed relations {view(c['study_key'])['n_rel_removed']}; "
                      f"{json.dumps({k: v for k, v in info.items() if k in ('chars', 'n_excerpts', 'n_paths_shown', 'n_subgraph_shown', 'matched')})}")
        if removed:
            bad, n_rel = 0, []
            for sk, own in removed.items():
                rm = own | removed_abs.get(sk, set())
                if not rm:
                    continue
                c = next(x for x in todo if x["study_key"] == sk)
                got = set()
                if rag:
                    got |= {d["doc"] for d in rag.top(describe(c), k=30, excl=frozenset(own))}
                if idx:
                    got |= {d["doc"] for d in DenseView(idx, own).merged([describe(c)], 30)}
                bad += bool(got & own)
                if graphs:
                    gv = view(sk)["graphs"]
                    left = sum(1 for e in gv.edges if edge_docs(e) & rm)
                    n_rel.append((sk, sorted(rm), len(graphs.edges) - len(gv.edges), left))
            print(f"exclusion check: studies whose own article still reaches the excerpts: {bad}")
            for sk, rm, n, left in n_rel:
                print(f"  {sk}: own documents {rm}; relations dropped {n}; relations still citing them {left}")
        if rag:
            c = dev[0]
            print(f"\n== rag excerpts for {c['case_id']} ({c['study_key']}; own docs {sorted(removed.get(c['study_key'], []))}): "
                  + "; ".join(d["doc"] for d in rag.top(describe(c), excl=frozenset(removed.get(c['study_key'], ())))))
        # calls and tokens
        n_calls = {"llm": 1, "rag": 1, "graph_agent_full": 4, "agent_full_nograph": 2}   # plan + evaluate counted once
        avg = lambda xs: sum(xs) / len(xs) if xs else 0
        chars = {"llm": avg(sizes["llm"]), "rag": avg(sizes["rag"]) or 9000,
                 "graph_agent_full": 2 * 700 + avg(sizes["graph_agent_full"] or [BUDGET + 1500]) + 7500,
                 "agent_full_nograph": avg(sizes["agent_full_nograph"] or [BUDGET + 1500]) + 7500}
        comp = 600
        a.v5 = a.v5 or ("agentes_llama/summary.json" if "llama" in a.model else "agentes_v5/summary.json")
        if Path(a.v5).exists():
            s = json.load(open(a.v5)); u, n = s.get("usage", {}), s.get("calls", {}).get("api", 0)
            if n and u.get("completion_tokens"):
                comp = u["completion_tokens"] / n
                print(f"\ncompletion tokens per call in Experiment II ({a.v5}): {comp:.0f} (used for the estimate)")
        pin, pout = PRICE.get(a.model, (0.30, 2.50))
        tot, calls = 0.0, 0
        case_runs = len(test) * a.runs + len(dev) * a.dev_runs
        for cfg in a.configs:
            k = case_runs * n_calls[cfg]
            usd = case_runs * (chars[cfg] / 4 * pin + n_calls[cfg] * comp * pout) / 1e6
            tot += usd; calls += k
            print(f"  {cfg:20s} {k:5d} calls, ~{chars[cfg]:,.0f} prompt characters per case and run, ~{usd:.2f} $")
        print(f"total: about {calls} calls, ~{tot:.2f} $ (cached calls are free); suggested --max-usd {max(1, round(1.5 * tot + 0.5))}")
        return

    # ------------------------------------------------------------ runs
    llm = LLM(a.model, out / "cache", K.api_key() if a.run else None)
    pin, pout = PRICE.get(a.model, (0.30, 2.50))
    spent = lambda: llm.usage["cost"] if llm.usage.get("cost") else \
        (llm.usage["prompt_tokens"] * pin + llm.usage["completion_tokens"] * pout) / 1e6

    def call(prompt, tag):
        if not llm.path(prompt, a.temperature, tag).exists():
            if a.analyze:
                return None
            if a.max_usd and spent() >= a.max_usd:
                raise RuntimeError(f"budget of {a.max_usd} $ reached")
        return llm(prompt, a.temperature, tag)

    def task(c, cfg, run):
        rid, desc = c["case_id"], describe(c)
        if cfg in ("llm", "rag"):
            o = call(prompts_for(c, cfg), f"bmp-{cfg}-{rid}-run{run}")
            return dict(case_id=rid, config=cfg, run=run, bmp=parse_bmp(o), raw=o)
        q = QUESTION.format(case=desc)
        plan = call(PLAN.format(question=q), f"bmp-plan-{rid}-run{run}")
        if plan is None:
            return dict(case_id=rid, config=cfg, run=run, bmp=None, raw=None)
        subqs = "\n".join(f"- {s}" for s in plan.get("sub_questions", [])[:3]) or "- (none)"
        ev = call(EVALUATE.format(question=q, subqs=subqs), f"bmp-evaluate-{rid}-run{run}")
        if ev is None:
            return dict(case_id=rid, config=cfg, run=run, bmp=None, raw=None)
        prompt, info = prompts_for(c, cfg, plan, ev)
        draft = call(prompt, f"bmp-engineer-{cfg}-{rid}-run{run}")
        if draft is None:
            return dict(case_id=rid, config=cfg, run=run, bmp=None, raw=None)
        v = view(c["study_key"])
        ex = v["idx"].top(desc + " " + str(draft.get("rationale", "")), k=6, per_doc=1)
        excerpts = "\n".join(f"[{i}] {squeeze(d['text'])[:1000]}" for i, d in enumerate(ex, 1))
        final = call(CORROBORATE.format(case=desc, bmp=draft.get("bmp"), rationale=draft.get("rationale", ""),
                                        excerpts=excerpts), f"bmp-corroborate-{cfg}-{rid}-run{run}")
        return dict(case_id=rid, config=cfg, run=run, bmp=parse_bmp(final), draft_bmp=parse_bmp(draft), raw=final,
                    agent=dict({k: v2 for k, v2 in info.items() if k != "excerpts"}, plan=plan, evaluator=ev,
                               corroborator_excerpts=[d["doc"] for d in ex]))

    recs = []
    nruns = lambda c: a.runs if c["split"] == "test_temporal" else a.dev_runs
    jobs = [(c, cfg, run) for c in todo for run in range(1, nruns(c) + 1) for cfg in a.configs]
    phases = [[j for j in jobs if j[1] != "agent_full_nograph"], [j for j in jobs if j[1] == "agent_full_nograph"]]
    stop = None
    if a.analyze:                     # from the predictions of a finished run; no calls
        recs = [json.loads(l) for l in open(out / "predictions_runs.jsonl", encoding="utf-8")]
        recs = [r for r in recs if r["config"] in a.configs]
        phases = []
    for phase in phases:
        if stop:
            break
        with ThreadPoolExecutor(a.workers) as exe:
            futs = {exe.submit(task, *j): j for j in phase}
            for i, f in enumerate(as_completed(futs), 1):
                try:
                    recs.append(f.result())
                except Exception as e:
                    resp = getattr(e, "response", None)
                    if resp is not None or "402" in str(e) or "budget" in str(e):
                        stop = f"HTTP {resp.status_code}: {resp.text[:300]}" if resp is not None else str(e)
                        for x in futs:
                            x.cancel()
                        break
                    j = futs[f]; print(f"  {j[0]['case_id']} {j[1]} run {j[2]}: {e}")
                if i % 100 == 0:
                    print(f"  {i}/{len(phase)}; calls {dict(llm.calls)}; spent {spent():.3f} $", flush=True)
    if a.run:
        print(f"calls {dict(llm.calls)}; spent in this session {spent():.3f} $")
    if stop:
        print(f"STOPPED: {stop}. Finished calls are cached: re-run the same command (with a higher --max-usd if "
              f"needed) to continue; nothing is lost.")
        return

    if a.run:
        with open(out / "predictions_runs.jsonl", "w", encoding="utf-8") as fh:
            for r in sorted(recs, key=lambda r: (r["case_id"], r["config"], r["run"])):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    runs = defaultdict(list)
    for r in recs:
        if r["bmp"] is not None:
            runs[(r["config"], r["case_id"])].append(r["bmp"])
    preds, missing, spread = {}, Counter(), defaultdict(list)
    for cfg in a.configs:
        preds[cfg] = {}
        for c in todo:
            v = runs.get((cfg, c["case_id"]), [])
            if v:
                preds[cfg][c["case_id"]] = float(statistics.median(v))
                if len(v) > 1:
                    spread[cfg].append(max(v) - min(v))
            else:
                preds[cfg][c["case_id"]] = dev_median; missing[cfg] += 1
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case_id", "study_key", "split", "substrate_class", "bmp"] + a.configs + [f"{c}_runs" for c in a.configs])
        for c in todo:
            w.writerow([c["case_id"], c["study_key"], c["split"], c["substrate_class"], c["bmp"]]
                       + [round(preds[g][c["case_id"]], 1) for g in a.configs]
                       + [";".join(str(round(x, 1)) for x in runs.get((g, c["case_id"]), [])) for g in a.configs])

    summary = dict(model=a.model, runs=a.runs, temperature=a.temperature, seed=a.seed, configs=a.configs,
                   calls=dict(llm.calls), usage=dict(llm.usage), spent_usd_this_session=round(spent(), 3),
                   missing_cases=dict(missing), invalid_runs={cfg: sum(1 for r in recs if r["config"] == cfg and r["bmp"] is None)
                                                              for cfg in a.configs},
                   run_spread_median={cfg: round(statistics.median(v), 1) for cfg, v in spread.items() if v},
                   own_article_found=dict(corpus=sum(1 for v in removed.values() if v),
                                          broad=sum(1 for v in removed_abs.values() if v), studies=len(study)) if removed else None,
                   test=analyze(test, preds, base_pred, pairs, a.boot, a.seed),
                   dev_sample_exploratory=analyze(dev, preds, base_pred, pairs, a.boot, a.seed))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    for part in ("test", "dev_sample_exploratory"):
        s = summary[part]
        print(f"\n== {part}: {s['n_cases']} cases, {s['n_studies']} studies, mean measured BMP {s['bmp_mean']}")
        print(f"{'model':34s} {'MAE':>7s} {'95% CI':>18s} {'RMSE':>7s} {'R2':>6s} {'95% CI':>16s}")
        for m, r in sorted(s["metrics"].items(), key=lambda x: x[1]["mae"]):
            print(f"{m:34s} {r['mae']:7.1f} {str(r['mae_ci95']):>18s} {r['rmse']:7.1f} {r['r2']:6.2f} {str(r['r2_ci95']):>16s}")
        print("contrasts of the absolute error, A - B (mL CH4/g VS; negative = A better; bootstrap over studies)")
        for k, v in list(s["primary"].items()) + list(s["secondary"].items()):
            if v:
                tag = "exploratory" if part != "test" else "PRIMARY  " if k in s["primary"] else "secondary"
                print(f"  {tag} {k:44s} {v['diff_mae']:+7.1f} {str(v['ci95']):>18s} p={v['p']:.4f}"
                      + (f" Holm={v['holm']:.4f}" if "holm" in v else ""))
        if s["pairs"]:
            print("treated-control pairs, direction accuracy: " + ", ".join(f"{m} {v['direction_accuracy']} (n={v['n']})"
                                                                             for m, v in s["pairs"].items()))
    print(f"\nmissing cases (no valid run; dev median used): {dict(missing)}; "
          f"median spread between runs: {summary['run_spread_median']}")
    print(f"written: {out}/predictions.csv, predictions_runs.jsonl, summary.json")


if __name__ == "__main__":
    main()
