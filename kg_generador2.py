#!/usr/bin/env python3
"""PROTOCOL_v3.md: the same three configurations with a second generator (Llama 3.3 70B, the backbone of GraphAgents).

Re-runs llm_concrete, graph_agent_full and agent_full_nograph exactly as kg_agentes.py and kg_agente_full.py do
(same prompts, questions, runs, temperature, graphs, corpus, retrieval, context budgets and checker), with ONE change:
the generating model (planner, evaluator, engineer, corroborator, and the single call of llm_concrete) is --model.
Claim extraction stays with --extract-model (Gemini 2.5 Flash, temperature 0, the extractor of every earlier run), so
that the measuring instrument does not change with the generator. The graphs are not rebuilt.

Configurations are written with a prefix (llama_llm_concrete, llama_graph_agent_full, llama_agent_full_nograph) so they
never mix with the Gemini runs. Every call is cached in <out>/cache; an interrupted run resumes where it stopped.
Spending guard: the run stops before any new call once this session has spent --max-usd (cost reported by OpenRouter,
or estimated from tokens when it is missing); set a credit limit on the API key as well.

    python3 kg_generador2.py --dry-run                                   # indexes, call count and cost estimate
    python3 kg_generador2.py --questions-limit 2 --runs 1 --max-usd 0.10  # technical pilot (no design changes after it)
    python3 kg_generador2.py --max-usd 1.00                               # full: 20 questions x 5 runs x 3 configurations
Outputs in --out: hypotheses.jsonl, claims.csv, summary.json.
"""
import argparse
import csv
import json
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kg_agente_full as F  # noqa: E402
from kg_agentes import EXTRACT, GEN, HOME, LLM, URL, USE_CTX_CONCRETE, CheckDB, check_claims, fmt_hyps  # noqa: E402

CONFIGS = ["llm_concrete", "graph_agent_full", "agent_full_nograph"]
PRICES = {"meta-llama/llama-3.3-70b-instruct": (0.10, 0.32), "google/gemini-2.5-flash": (0.30, 2.50)}  # $/M in, out


class Budget:
    def __init__(self, max_usd):
        self.max = max_usd; self.spent = 0.0; self.lock = threading.Lock(); self.estimated = 0

    def add(self, model, usage):
        c = usage.get("cost")
        if not isinstance(c, (int, float)):
            pi, po = PRICES.get(model, (1.0, 3.0))
            c = (usage.get("prompt_tokens", 0) * pi + usage.get("completion_tokens", 0) * po) / 1e6
            self.estimated += 1
        with self.lock:
            self.spent += c

    def check(self):
        if self.spent >= self.max:
            raise RuntimeError(f"budget: {self.spent:.3f} $ spent in this session, limit {self.max} $")


class GuardedLLM(LLM):
    """kg_agentes.LLM (same cache keys) with a spending guard; the request asks OpenRouter for providers that honour
    response_format (JSON), which does not change the prompt or the cache key"""
    def __init__(self, model, cache_dir, key, budget):
        super().__init__(model, cache_dir, key)
        self.budget = budget; self.failed_json = 0

    def __call__(self, prompt, temperature, tag, max_tokens=4000):
        f = self.path(prompt, temperature, tag)
        if f.exists():
            self.calls["cached"] += 1
            return json.loads(f.read_text())
        self.budget.check()
        import requests
        body = {"model": self.model, "temperature": temperature, "max_tokens": max_tokens,
                "response_format": {"type": "json_object"}, "provider": {"require_parameters": True},
                "messages": [{"role": "user", "content": prompt}]}
        for attempt in range(5):
            try:
                r = requests.post(URL, headers={"Authorization": f"Bearer {self.key}"}, json=body, timeout=180)
            except Exception:
                time.sleep(3 * (attempt + 1)); continue
            if r.status_code in (429, 500, 502, 503):
                time.sleep(3 * (attempt + 1)); continue
            if r.status_code == 402:
                raise RuntimeError("402 Payment Required: OpenRouter credit or key limit reached")
            r.raise_for_status()
            d = r.json()
            u = d.get("usage") or {}
            self.budget.add(self.model, u)
            for k2, v in u.items():
                if isinstance(v, (int, float)):
                    self.usage[k2] += v
            content = re.sub(r"^```(json)?|```$", "", d["choices"][0]["message"]["content"].strip(), flags=re.M)
            try:
                out = json.loads(content)
            except json.JSONDecodeError:
                self.failed_json += 1
                continue
            self.calls["api"] += 1
            f.write_text(json.dumps(out))
            return out
        raise RuntimeError("model call failed after retries")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="meta-llama/llama-3.3-70b-instruct")
    ap.add_argument("--extract-model", default="google/gemini-2.5-flash")
    ap.add_argument("--prefix", default="llama_")
    ap.add_argument("--configs", nargs="*", default=CONFIGS, choices=CONFIGS)
    ap.add_argument("--questions", default="preguntas.csv")
    ap.add_argument("--questions-limit", type=int, default=0)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--graph", default="grafo_v1_fus")
    ap.add_argument("--broad", default="grafo_amplio_fus")
    ap.add_argument("--md-dir", default=str(HOME / "schema-miner/anaerobic-digestion/papers-md"))
    ap.add_argument("--exclude", nargs="*", default=["heldout.txt", "corpus_exclude.txt"])
    ap.add_argument("--db", default="../agriwaste_derivadas_20260919.db")
    ap.add_argument("--heldout", default="heldout.txt")
    ap.add_argument("--out", default="agentes_llama")
    ap.add_argument("--emb-cache", default="emb_cache")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-usd", type=float, default=1.00)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    qs = list(csv.DictReader(open(a.questions, encoding="utf-8")))
    if a.questions_limit:
        qs = qs[:a.questions_limit]
    n_gen = len(qs) * a.runs * (("llm_concrete" in a.configs) + 4 * ("graph_agent_full" in a.configs)
                                + (2 if "graph_agent_full" in a.configs else 4) * ("agent_full_nograph" in a.configs))
    n_ext = len(qs) * a.runs * len(a.configs)
    pi, po = PRICES[a.model]
    gi, go = PRICES[a.extract_model]
    est = n_gen * (2500 * pi + 700 * po) / 1e6 + n_ext * (1500 * gi + 600 * go) / 1e6
    print(f"{len(qs)} questions x {a.runs} runs x {a.configs}: about {n_gen} calls to {a.model} and {n_ext} extraction "
          f"calls to {a.extract_model}; rough estimate {est:.2f} $ (the pilot measures the real cost); cached calls are free")

    import kg_construir as K
    docs = K.load_docs(SimpleNamespace(md_dir=a.md_dir, abstracts=None, wos=None, max_abstracts=0, exclude=a.exclude))
    full = [c for c in a.configs if c != "llm_concrete"]
    idx = prov = graphs = None
    if full:
        emb_p, emb_n = F.Embedder(F.EMB_PASSAGES, a.emb_cache), F.Embedder(F.EMB_NODES, a.emb_cache)
        sec = [dict(doc=k, chunk=ci, text=p) for k, d in docs.items()
               for ci, c in enumerate(K.chunks(d["text"], 6000)) for p in K.chunks(c, 1500)]
        idx = F.Dense(sec, emb_p, "passages_in_chunks")
        print(f"agent index: {len(sec)} passages")
        if "graph_agent_full" in a.configs:
            prov = F.Provenance(a.graph)
            graphs = F.Graphs(a.graph, a.broad, emb_n)
            print(f"graphs: {dict(graphs.n_by_origin)} relations, {len(graphs.names)} nodes")
    if a.dry_run:
        return

    out = Path(a.out); out.mkdir(exist_ok=True)
    key = K.api_key()
    budget = Budget(a.max_usd)
    gen = GuardedLLM(a.model, out / "cache", key, budget)
    ext = GuardedLLM(a.extract_model, out / "cache", key, budget)
    cdb = CheckDB(a.db, a.heldout)

    def extract(hyps):
        return check_claims(cdb, ext(EXTRACT.format(hypotheses=fmt_hyps(hyps)), 0, "extract").get("claims", []))

    def task(q, cfg, run):
        question = q["question"]
        name = a.prefix + cfg
        if cfg == "llm_concrete":                      # as kg_agentes.py: no context, the concrete instruction
            hyps = gen(GEN.format(question=question, context="", use_context=USE_CTX_CONCRETE.split("\n", 1)[1]),
                       a.temperature, f"gen-llm_concrete-run{run}").get("hypotheses", [])[:3]
            return dict(qid=q["id"], config=name, run=run, hypotheses=hyps, claims=extract(hyps))
        # as kg_agente_full.py
        plan = gen(F.PLAN.format(question=question), a.temperature, f"full-plan-run{run}")
        subqs = "\n".join(f"- {s}" for s in plan.get("sub_questions", [])[:3]) or "- (none)"
        ev = gen(F.EVALUATE.format(question=question, subqs=subqs), a.temperature, f"full-evaluate-run{run}")
        context, info = F.agent_context(cfg, question, plan, ev, idx, prov, graphs)
        draft = gen(F.ENGINEER.format(question=question, subqs=subqs, keywords=", ".join(info["keywords"]) or "-",
                                      metrics=", ".join(info["metrics"]) or "-", context=context,
                                      use_context=USE_CTX_CONCRETE),
                    a.temperature, f"full-engineer-{cfg}-run{run}").get("hypotheses", [])[:3]
        seen, ex = set(), []
        for h in draft:
            for d in idx.top(h.get("hypothesis", "") + " " + h.get("rationale", ""), k=2, per_doc=1):
                if d["doc"] + d["text"][:50] not in seen:
                    seen.add(d["doc"] + d["text"][:50]); ex.append(d)
        excerpts = "\n".join(f"[{i}] {F.squeeze(d['text'])[:1000]}" for i, d in enumerate(ex, 1))
        hyps = gen(F.CORROBORATE.format(question=question, hypotheses=fmt_hyps(draft), excerpts=excerpts),
                   a.temperature, f"full-corroborate-{cfg}-run{run}").get("hypotheses", [])[:3]
        return dict(qid=q["id"], config=name, run=run, hypotheses=hyps, claims=extract(hyps),
                    agent=dict(info, plan=plan, evaluator=ev, draft=draft,
                               corroborator_excerpts=[d["doc"] for d in ex]))

    recs, failed, stopped = [], [], None
    order = {"llm_concrete": 0, "graph_agent_full": 0, "agent_full_nograph": 1}   # planner/evaluator cached first
    jobs = [(q, cfg, run) for q in qs for run in range(1, a.runs + 1) for cfg in a.configs]
    for phase in ([j for j in jobs if order[j[1]] == 0], [j for j in jobs if order[j[1]] == 1]):
        if stopped:
            break
        with ThreadPoolExecutor(a.workers) as exe:
            futs = {exe.submit(task, *j): j for j in phase}
            for i, f in enumerate(as_completed(futs), 1):
                try:
                    recs.append(f.result())
                except RuntimeError as e:
                    if "402" in str(e) or "budget" in str(e):
                        stopped = str(e)
                    else:
                        failed.append(f"{futs[f][0]['id']} {futs[f][1]} run {futs[f][2]}: {e}")
                if i % 20 == 0:
                    print(f"  {i}/{len(phase)}; spent {budget.spent:.3f} $; {a.model} {dict(gen.calls)}; "
                          f"extractor {dict(ext.calls)}", flush=True)

    recs.sort(key=lambda r: (r["qid"], r["config"], r["run"]))
    with open(out / "hypotheses.jsonl", "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    cols = ["qid", "config", "run", "h", "factor", "factor_kind", "direction", "outcome", "substrate", "magnitude",
            "conditions", "shape", "status", "level", "variable", "test", "verdict", "n_studies", "votes_for",
            "votes_against", "details"]
    rows = [dict({k: "" for k in cols}, qid=r["qid"], config=r["config"], run=r["run"], **c) for r in recs for c in r["claims"]]
    with open(out / "claims.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

    by = {}
    for cfg in sorted({r["config"] for r in recs}):
        rs = [r for r in rows if r["config"] == cfg]
        st = Counter(r["status"] for r in rs)
        ver = Counter(r["verdict"] for r in rs if r["status"] == "checked")
        nh = sum(len(r["hypotheses"]) for r in recs if r["config"] == cfg)
        by[cfg] = dict(tasks=sum(r["config"] == cfg for r in recs), hypotheses=nh, claims=len(rs),
                       checkable=st["checked"], verdicts=dict(ver))
    summary = dict(protocol="PROTOCOL_v3.md", model=a.model, extract_model=a.extract_model, temperature=a.temperature,
                   questions=len(qs), runs=a.runs, configs=[a.prefix + c for c in a.configs], tasks=len(jobs),
                   done=len(recs), failed=failed, stopped=stopped, spent_usd=round(budget.spent, 4),
                   cost_estimated_from_tokens=budget.estimated, json_retries={a.model: gen.failed_json,
                   a.extract_model: ext.failed_json}, calls={a.model: dict(gen.calls), a.extract_model: dict(ext.calls)},
                   usage={a.model: dict(gen.usage), a.extract_model: dict(ext.usage)}, by_config=by)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("done", "tasks", "spent_usd", "json_retries", "calls")}, indent=1))
    for cfg, s in by.items():
        print(f"  {cfg:28s} tasks {s['tasks']:3d}  hypotheses {s['hypotheses']:3d}  claims {s['claims']:4d}  "
              f"checkable {s['checkable']:4d}  {s['verdicts']}")
    if failed:
        print(f"failed tasks ({len(failed)}), re-run to retry them:\n  " + "\n  ".join(failed[:10]))
    if stopped:
        print(f"STOPPED: {stopped}. Finished calls are cached; re-run with a higher --max-usd to continue.")
    if len(recs) == len(jobs):
        per_task = budget.spent / max(1, len(recs))
        print(f"spent in this session {budget.spent:.3f} $ for {len(recs)} tasks"
              + (f" (all new calls: {per_task:.4f} $ per task; 300 tasks per configuration in the full run)"
                 if gen.calls["cached"] == 0 else ""))


if __name__ == "__main__":
    main()
