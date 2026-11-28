#!/usr/bin/env python3
"""graph_agent: a multi-agent use of the knowledge graph, close to GraphAgents (Stewart et al. 2026).

For every design question and run:
  1. planner (1 call): factors, outcomes and substrates to look up;
  2. node mapping (no call): each phrase -> the most similar graph nodes (word overlap; generic hubs excluded);
  3. graph traversal (no call): shortest paths (up to 3 steps) from factor and substrate nodes to outcome nodes,
     several shortest paths per pair, hubs not expanded; the best paths are kept with an evidence sentence per step;
     if fewer than 3 paths are found, the subgraph of "graph" is added (flag "fallback");
  4. engineer (1 call): 3 hypotheses from the paths, with the same concrete-prediction instruction as llm_concrete
     and graph_concrete;
  5. corroborator (1 call): checks the hypotheses against BM25 excerpts of the literature (never the database) and
     corrects them;
  6. claim extraction (1 call) and the checker, exactly as in kg_agentes.py.

The other configurations are read from --base (hypotheses.jsonl), not regenerated. The model cache of --base is
shared (cached calls are free), and --out/cache links to it so that kg_juez.py --out <out> reuses the judgements.
Outputs in --out: hypotheses.jsonl (all configurations), claims.csv, summary.json, paired.json, paths_example.txt

Usage:
  python3 kg_agente_grafo.py --dry-run                        # no model calls: estimate and example paths
  python3 kg_agente_grafo.py --runs 1 --questions-limit 2      # first try, about 0.02 $
  python3 kg_agente_grafo.py --runs 5                          # full: 20 questions x 5 runs, about 400 calls
"""
import argparse
import csv
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kg_agentes import (BM25, EXTRACT, GENERIC_NODES, HOME, LLM, SIGNED, STOP, USE_CTX_CONCRETE, CheckDB,  # noqa: E402
                        Subgraph, check_claims, fmt_hyps, sing, squeeze)

PLAN = """You are the planner of a team that answers design questions in anaerobic digestion with a knowledge graph
built from the scientific literature.

Design question: {question}

List what must be looked up in the graph, as short noun phrases (1 to 4 words, no numbers):
- "factors": what is changed or applied (pretreatments, additives, operating variables, composition), 2 to 6;
- "outcomes": the measured results that answer the question, 1 to 4;
- "substrates": the substrates involved, 0 to 4.
Return only JSON: {{"factors": [...], "outcomes": [...], "substrates": [...]}}"""

ENGINEER = """You are an expert in anaerobic digestion and biogas production.

Design question: {question}

A knowledge graph built from the scientific literature was searched for paths that connect the factors and substrates
of the question to its outcomes. Each path is a chain of steps "source --relation--> target [number of articles]",
followed by one evidence sentence per step:
{paths}

Reason across the steps of the paths: a path can point to a mechanism or to a less obvious factor.
Propose exactly 3 distinct, testable hypotheses that answer the question. For each one give:
- "hypothesis": one or two sentences that state the expected direction of the effect and, where you can, its size
  and the conditions (substrate, temperature regime, type of test);
- "rationale": the mechanism, at most two sentences.
{use_context}Return only JSON: {{"hypotheses": [{{"hypothesis": "...", "rationale": "..."}}, ...]}}"""

CORROBORATE = """You proposed these hypotheses for the design question "{question}":

{hypotheses}

Excerpts from the scientific literature retrieved for these hypotheses:
{excerpts}

Check each hypothesis against the excerpts. Keep what they support; correct the direction, the conditions or the
magnitude where they contradict it; leave unchanged what they do not address. Each hypothesis must stay a concrete
experimental prediction: substrate, factor and its level or dose, temperature regime, type of test, expected
direction and approximate magnitude. Do not cite or mention the excerpts. Keep exactly 3 hypotheses.
Return only JSON: {{"hypotheses": [{{"hypothesis": "...", "rationale": "..."}}, ...]}}"""

CFG = "agent_nograph" if "--no-graph" in __import__("sys").argv else "graph_agent"
HUB_DEGREE = 250          # nodes with more relations are endpoints only, never expanded in the traversal
MAX_STEPS = 3
MAX_PATHS = 15
OUTCOME_TYPES = {"outcome"}


def words(s):
    return {sing(w) for w in re.findall(r"[a-z0-9][a-z0-9/\-\.]*", (s or "").lower().replace("-", " ")) if w not in STOP}


class Traverser:
    def __init__(self, sub):
        self.sub = sub
        self.adj = defaultdict(list)
        for e in sub.edges:
            if e["source"] == e["target"]:
                continue
            self.adj[e["source"]].append((e["target"], e))
            self.adj[e["target"]].append((e["source"], e))
        self.index = defaultdict(set)
        for n, ws in sub.nwords.items():
            for w in ws:
                self.index[w].add(n)
        self.ndocs = {n: int(r.get("n_docs") or 0) for n, r in sub.nodes.items()}

    def map_phrase(self, phrase, want_outcome=None, k=3):
        q = words(phrase)
        if not q:
            return []
        cand = set().union(*(self.index.get(w, set()) for w in q))
        scored = []
        for n in cand:
            if n in GENERIC_NODES or n not in self.adj:
                continue
            nw = self.sub.nwords.get(n, set())
            if not nw:
                continue
            jac = len(q & nw) / len(q | nw)
            if jac < 0.5:
                continue
            is_out = self.sub.nodes.get(n, {}).get("type") in OUTCOME_TYPES
            if want_outcome is not None and is_out != want_outcome and jac < 1:
                continue
            scored.append((jac, self.ndocs.get(n, 0), n))
        scored.sort(reverse=True)
        return [n for _, _, n in scored[:k]]

    def paths(self, starts, targets):
        """several shortest paths (<= MAX_STEPS) from each start to each target; hubs only as endpoints"""
        found = []
        targets = set(targets) - set(starts)
        for s in starts:
            depth = {s: 0}; parents = defaultdict(list); dq = deque([s])
            while dq:
                u = dq.popleft()
                if depth[u] >= MAX_STEPS or (u != s and (u in targets or len(self.adj[u]) > HUB_DEGREE)):
                    continue
                for v, e in self.adj[u]:
                    if v in GENERIC_NODES:
                        continue
                    if v not in depth:
                        depth[v] = depth[u] + 1; dq.append(v)
                    if depth[v] == depth[u] + 1 and len(parents[v]) < 3:
                        parents[v].append((u, e))
            for t in targets & set(depth):
                stack = [(t, [])]
                while stack and len(found) < 5000:
                    node, tail = stack.pop()
                    if node == s:
                        found.append(tail)
                        continue
                    for u, e in parents[node]:
                        stack.append((u, [(u, e, node)] + tail))
        uniq = {}
        for p in found:
            key = tuple((u, e["relation"], v) for u, e, v in p)
            uniq[key] = p

        def score(p):
            return (-len(p), sum(math.log1p(int(e["n_docs"])) for _, e, _ in p) / len(p)
                    + sum(1 for _, e, _ in p if e["relation"] in SIGNED))
        ranked = sorted(uniq.values(), key=score, reverse=True)
        # GraphAgents mixes direct links with multi-step chains: keep both, the chains are what a prompt-injected
        # subgraph cannot show
        direct = [p for p in ranked if len(p) == 1][:MAX_PATHS // 2]
        chains = sorted((p for p in ranked if len(p) > 1),
                        key=lambda p: sum(math.log1p(int(e["n_docs"])) for _, e, _ in p) / len(p)
                        + sum(1 for _, e, _ in p if e["relation"] in SIGNED), reverse=True)
        return direct + chains[:MAX_PATHS - len(direct)]


def fmt_path(p):
    head = p[0][0] + "".join(f" --{e['relation']}--> {v} [{e['n_docs']}]" if u == e["source"] else
                             f" <--{e['relation']}-- {v} [{e['n_docs']}]" for u, e, v in p)
    ev = "".join(f"\n    \"{squeeze(e['evidence_example'])[:140]}\"" for _, e, _ in p)
    return f"- {head}{ev}"


def plan_nodes(tr, plan):
    starts, targets = [], []
    for ph in list(plan.get("factors", []))[:6] + list(plan.get("substrates", []))[:4]:
        starts += tr.map_phrase(str(ph), want_outcome=False)
    for ph in list(plan.get("outcomes", []))[:4]:
        targets += tr.map_phrase(str(ph), want_outcome=True)
    return list(dict.fromkeys(starts)), list(dict.fromkeys(targets))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="preguntas.csv")
    ap.add_argument("--questions-limit", type=int, default=0)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--model", default="google/gemini-2.5-flash")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--graph", default="grafo_v1_fus")
    ap.add_argument("--md-dir", default=str(HOME / "schema-miner/anaerobic-digestion/papers-md"))
    ap.add_argument("--exclude", nargs="*", default=["heldout.txt", "corpus_exclude.txt"])
    ap.add_argument("--db", default="../agriwaste_derivadas_20260919.db")
    ap.add_argument("--heldout", default="heldout.txt")
    ap.add_argument("--no-graph", action="store_true", help="control: same planner, engineer and corroborator, no graph paths")
    ap.add_argument("--base", default="agentes_v2")
    ap.add_argument("--out", default="agentes_v3")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()

    qs = list(csv.DictReader(open(a.questions, encoding="utf-8")))
    if a.questions_limit:
        qs = qs[:a.questions_limit]
    n_calls = len(qs) * a.runs * 4
    print(f"{len(qs)} questions x {a.runs} runs x {CFG}: {n_calls} model calls "
          f"(planner, engineer, corroborator, extraction); about {n_calls * 0.0017:.2f} $ with gemini-2.5-flash; "
          f"cached calls are free")

    sub = Subgraph(a.graph)
    tr = Traverser(sub)
    import kg_construir as K
    docs = K.load_docs(SimpleNamespace(md_dir=a.md_dir, abstracts=None, wos=None, max_abstracts=0, exclude=a.exclude))
    pieces = [dict(doc=k, text=c) for k, d in docs.items() for c in K.chunks(d["text"], 1500)]
    rag = BM25(pieces)
    print(f"graph: {len(sub.nodes)} nodes, {len(sub.edges)} relations; literature index: {len(docs)} articles, "
          f"{len(pieces)} passages")

    if a.dry_run:
        # without the planner: the question's own seed nodes stand in for its factors and outcomes
        for q in qs[:3]:
            _, seeds = sub.top(q["question"])
            starts = [n for n in seeds if sub.nodes.get(n, {}).get("type") not in OUTCOME_TYPES]
            targets = [n for n in seeds if sub.nodes.get(n, {}).get("type") in OUTCOME_TYPES] or \
                tr.map_phrase("methane yield", want_outcome=True)
            ps = tr.paths(starts, targets)
            print(f"\n{q['id']} starts {starts[:6]} targets {targets[:4]}: {len(ps)} paths")
            for p in ps[:3]:
                print(fmt_path(p))
        return

    base = Path(a.base); out = Path(a.out)
    if not (base / "hypotheses.jsonl").exists() or not (base / "cache").is_dir():
        sys.exit(f"{base}/hypotheses.jsonl or {base}/cache not found: --base must be the run with the other configurations")
    out.mkdir(exist_ok=True)
    if not (out / "cache").exists():
        os.symlink((base / "cache").resolve(), out / "cache")
    llm = LLM(a.model, base / "cache", K.api_key())
    cdb = CheckDB(a.db, a.heldout)

    def task(q, run):
        question = q["question"]
        plan = llm(PLAN.format(question=question), a.temperature, f"plan-run{run}")
        starts, targets = plan_nodes(tr, plan)
        ps = [] if a.no_graph else tr.paths(starts, targets)
        lines = [fmt_path(p) for p in ps]
        fallback = len(ps) < 3 and not a.no_graph
        if fallback:
            es, _ = sub.top(question, k=40)
            lines += [f"- {e['source']} --{e['relation']}--> {e['target']} [{e['n_docs']}]\n"
                      f"    \"{squeeze(e['evidence_example'])[:140]}\"" for e in es]
        paths = "\n".join(lines) or ("(no knowledge graph in this run: rely on your own knowledge)" if a.no_graph else "(no paths found)")
        draft = llm(ENGINEER.format(question=question, paths=paths, use_context=USE_CTX_CONCRETE),
                    a.temperature, f"engineer-run{run}").get("hypotheses", [])[:3]
        seen, ex = set(), []
        for h in draft:
            for d in rag.top(h.get("hypothesis", "") + " " + h.get("rationale", ""), k=2, per_doc=1):
                if d["doc"] + d["text"][:50] not in seen:
                    seen.add(d["doc"] + d["text"][:50]); ex.append(d)
        excerpts = "\n".join(f"[{i}] {squeeze(d['text'])[:1000]}" for i, d in enumerate(ex, 1))
        hyps = llm(CORROBORATE.format(question=question, hypotheses=fmt_hyps(draft), excerpts=excerpts),
                   a.temperature, f"corroborate-run{run}").get("hypotheses", [])[:3]
        claims = llm(EXTRACT.format(hypotheses=fmt_hyps(hyps)), 0, "extract").get("claims", [])
        return dict(qid=q["id"], config=CFG, run=run, hypotheses=hyps, claims=check_claims(cdb, claims),
                    agent=dict(plan=plan, starts=starts, targets=targets, n_paths=len(ps), fallback=fallback,
                               paths=paths, draft=draft, excerpts=[d["doc"] for d in ex]))

    recs = []
    jobs = [(q, run) for q in qs for run in range(1, a.runs + 1)]
    with ThreadPoolExecutor(a.workers) as exe:
        futs = {exe.submit(task, *j): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                recs.append(f.result())
            except RuntimeError as e:
                if "402" in str(e):
                    sys.exit(f"stopped: {e}; re-run after topping up, finished calls are cached")
                print(f"  {futs[f][0]['id']} run {futs[f][1]}: {e}")
            if i % 20 == 0:
                print(f"  {i}/{len(jobs)}; calls {dict(llm.calls)}")

    # ------------------------------------------------------------ merge with the other configurations
    others = [json.loads(l) for l in open(base / "hypotheses.jsonl", encoding="utf-8")]
    qids = {q["id"] for q in qs}
    others = [r for r in others if r["config"] != CFG and r["qid"] in qids and r["run"] <= a.runs]
    allrecs = sorted(others + recs, key=lambda r: (r["qid"], r["config"], r["run"]))
    with open(out / "hypotheses.jsonl", "w", encoding="utf-8") as fh:
        for r in allrecs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "paths_example.txt", "w", encoding="utf-8") as fh:
        for r in sorted(recs, key=lambda r: (r["qid"], r["run"]))[:: max(1, a.runs)][:5]:
            ag = r["agent"]
            fh.write(f"== {r['qid']} run {r['run']}: plan {json.dumps(ag['plan'])}\n"
                     f"starts {ag['starts']}\ntargets {ag['targets']}\n{ag['n_paths']} paths, fallback {ag['fallback']}\n"
                     f"{ag['paths']}\n\n")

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
                    contradicted_of_with_data=round(ver["contradicted"] / wd, 3) if wd else None,
                    verdicts=dict(ver))

    configs = sorted({r["config"] for r in allrecs})
    summary = {"questions": len(qs), "runs": a.runs, "calls": dict(llm.calls), "usage": dict(llm.usage),
               "graph_agent": dict(mean_paths=round(sum(r["agent"]["n_paths"] for r in recs) / max(1, len(recs)), 1),
                                   fallback_share=round(sum(r["agent"]["fallback"] for r in recs) / max(1, len(recs)), 3)),
               "by_config": {}}
    for cfg in configs:
        rs = [r for r in rows if r["config"] == cfg]
        s = summarize(rs)
        nh = sum(len(r["hypotheses"]) for r in allrecs if r["config"] == cfg)
        s["hypotheses"] = nh; s["claims_per_hypothesis"] = round(len(rs) / nh, 2) if nh else None
        summary["by_config"][cfg] = s
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # ------------------------------------------------------------ paired differences by question (bootstrap)
    def per_q(cfg, metric):
        by = defaultdict(list)
        for r in rows:
            if r["config"] != cfg:
                continue
            if metric == "with_data":
                by[r["qid"]].append(r["status"] == "checked" and r["verdict"] != "no_data")
            elif metric == "checkable":
                by[r["qid"]].append(r["status"] == "checked")
            elif r["status"] == "checked" and r["verdict"] in ("supported", "contradicted"):
                by[r["qid"]].append(r["verdict"] == "supported")
        return {k: sum(v) / len(v) for k, v in by.items() if v}

    rng = random.Random(a.seed)
    paired = {}
    for x, y in [(CFG, "llm_concrete"), (CFG, "graph_concrete"), ("graph_concrete", "llm_concrete"), (CFG, "graph")] + ([("graph_agent", CFG)] if CFG != "graph_agent" else []):
        if x not in configs or y not in configs:
            continue
        d = {}
        for m in ("checkable", "with_data", "supported_of_decided"):
            px, py = per_q(x, m), per_q(y, m)
            ks = sorted(set(px) & set(py))
            if len(ks) < 3:
                continue
            diffs = [px[k] - py[k] for k in ks]
            bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(2000))
            d[m] = dict(diff_points=round(100 * sum(diffs) / len(diffs), 1),
                        ci95=[round(100 * bs[50], 1), round(100 * bs[1949], 1)], questions=len(ks))
        paired[f"{x} - {y}"] = d
    (out / "paired.json").write_text(json.dumps(paired, indent=2))

    print(json.dumps({k: summary[k] for k in ("calls", "graph_agent")}, indent=2))
    for cfg in configs:
        s = summary["by_config"][cfg]
        print(f"{cfg:15s} claims/hyp {s['claims_per_hypothesis']}  checkable {s['checkable_share']}  "
              f"with data {s['with_data_share']}  supported of decided {s['supported_of_decided']}")
    print(json.dumps(paired, indent=2))
    cost = summary["usage"].get("cost")
    print(f"\ncost of this run: {cost:.3f} $" if cost is not None else "")
    print(f"written: {out}/hypotheses.jsonl, claims.csv, summary.json, paired.json, paths_example.txt")


if __name__ == "__main__":
    main()
