#!/usr/bin/env python3
"""Hypothesis generation with and without the knowledge graph, checked against the verified database (RQ1, RQ3).

For every design question (preguntas.csv) and every run, four configurations:
  llm          the model alone
  rag          the model with literature excerpts (BM25 over the same full texts the graph was built from)
  graph        the model with a subgraph (relations with evidence) retrieved for the question
  graph_check  the "graph" hypotheses, then a revision step that sees what the database says about each claim

Each set of 3 hypotheses goes through the same steps:
  1. claim extraction (separate call, temperature 0): every "FACTOR increases/decreases OUTCOME" claim, with the
     kind of factor, the substrate and the magnitude if given;
  2. the checker (kg_checker.py, the one validated on the graph relations): anchoring of factor and outcome, scope
     rules (thresholds and optima, state variables, ... are not tested), within-study tests, verdict.
     If the claim names a substrate the test uses the records of that substrate; if they give no data, the records
     of its substrate class; if none, all records (the level used is reported).

Held-out studies are never used: not in the excerpts (--exclude), not in the graph, not in the database.
Every model call is cached (cache/), so a re-run costs nothing and gives the same result.

Usage:
  python3 kg_agentes.py --dry-run
  python3 kg_agentes.py --runs 1 --questions-limit 3          # first try, ~0.1 $
  python3 kg_agentes.py --runs 5                              # full: 20 questions x 4 configurations x 5 runs
Outputs in --out (default agentes_v1/): hypotheses.jsonl, claims.csv, summary.json, review_sample.csv
"""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kg_checker import CheckDB  # noqa: E402
from kg_anclar import CLASS_KEYWORDS  # noqa: E402

HOME = Path.home()
URL = "https://openrouter.ai/api/v1/chat/completions"
KINDS = ["pretreatment", "additive", "temperature_regime", "operating_variable", "composition", "inhibitor", "other"]

GEN = """You are an expert in anaerobic digestion and biogas production.

Design question: {question}
{context}
Propose exactly 3 distinct, testable hypotheses that answer the question. For each one give:
- "hypothesis": one or two sentences that state the expected direction of the effect and, where you can, its size
  and the conditions (substrate, temperature regime, type of test);
- "rationale": the mechanism, at most two sentences.
{use_context}Return only JSON: {{"hypotheses": [{{"hypothesis": "...", "rationale": "..."}}, ...]}}"""

CTX_RAG = "\nExcerpts from the scientific literature:\n{items}\n"
CTX_GRAPH = ("\nRelations from a knowledge graph built from the scientific literature "
             "(source --relation--> target [number of articles] \"evidence sentence\"):\n{items}\n")
USE_CTX = "Use the information above where it helps; do not cite references.\n"
USE_CTX_CONCRETE = ("The information above is background only: do not summarize or restate it, and do not cite references.\n"
                    "Each hypothesis must be a concrete experimental prediction: name the substrate, the factor and its "
                    "level or dose, the temperature regime and the type of test, and give the expected direction and an "
                    "approximate magnitude (for example the % change in methane yield).\n")

EXTRACT = """Extract the quantitative claims from these hypotheses about anaerobic digestion.

{hypotheses}

A claim is "FACTOR increases/decreases OUTCOME". Return one claim per factor-outcome pair, with:
- "h": number of the hypothesis (1, 2 or 3);
- "factor": short noun phrase naming only what is changed or applied, without doses, temperatures, times, organisms or
  examples (e.g. "steam explosion pretreatment", "alkaline pretreatment", "lignin content", "thermophilic temperature",
  "temperature", "organic loading rate", "ammonia concentration"); put the details in "conditions";
- "conditions": doses, temperatures, times, reagents and other details, or "";
- "shape": "monotonic" if the claim says that more of the factor (or applying it) moves the outcome in one direction;
  "optimum_or_threshold" if it is about an optimum, a best value, a threshold, a range, a dose beyond which the effect
  changes, or excessive/too much of the factor. A comparison between two levels of a variable (e.g. 35 vs 25 °C) is
  monotonic: name the variable as factor and give the direction for increasing it;
- "factor_kind": one of pretreatment, additive, temperature_regime, operating_variable (temperature value, loading rate,
  retention time, inoculum-to-substrate ratio, pH, C/N, solids), composition (lignin, cellulose, hemicellulose,
  lipid, protein, carbohydrate content of the substrate), inhibitor, other;
- "direction": exactly "increases" or "decreases" (use "decreases" for reduces, lowers, inhibits, shortens; "increases"
  for improves, enhances, raises); if a hypothesis says the factor "leads to a reduction in X", the outcome is X and
  the direction is "decreases"; skip claims with no direction (e.g. "maximizes", "affects", "unaltered");
- "outcome": short noun phrase for the measured quantity (e.g. methane yield, methane production rate, lag phase,
  biodegradability, lignin content, hemicellulose content, volatile solids removal);
- "substrate": the substrate named in the hypothesis, or "";
- "magnitude": the size of the effect if stated (e.g. "+20-30 %"), or "".
Return only JSON: {{"claims": [...]}}"""

REVISE = """You proposed these hypotheses for the design question "{question}":

{hypotheses}

Each quantitative claim was checked against a database of measured anaerobic-digestion experiments
(within-study comparisons; held-out studies excluded):
{verdicts}

Revise the hypotheses. Keep claims the data support. For contradicted claims, reverse them, restrict them to the
conditions where they hold, or replace the hypothesis. For mixed results, state the conditions that decide the
direction. Claims without data may stay, but say they are untested. Keep exactly 3 hypotheses.
Return only JSON: {{"hypotheses": [{{"hypothesis": "...", "rationale": "..."}}, ...]}}"""

STOP = set("""a an the of and or in on for to with by from at as is are be been was were that this these those which
what how does do did can could would should will may might than then into over under about between per its their
there it they we our your his her not no yes most more less much many such each other also any some all
""".split())


def squeeze(s):
    return re.sub(r"\s+", " ", s or "")


def toks(s):
    return [w for w in re.findall(r"[a-z][a-z0-9/\-]{2,}", (s or "").lower()) if w not in STOP]


def sing(w):
    return w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")) else w


# ---------------------------------------------------------------- retrieval
class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = docs; self.k1 = k1; self.b = b
        self.tf = [Counter(sing(w) for w in toks(d["text"])) for d in docs]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - c + .5) / (c + .5)) for w, c in df.items()}

    def top(self, query, k=6, per_doc=2):
        q = [sing(w) for w in toks(query)]
        scores = []
        for i, t in enumerate(self.tf):
            s = sum(self.idf.get(w, 0) * t[w] * (self.k1 + 1) / (t[w] + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
                    for w in q if w in t)
            scores.append((s, i))
        out, per = [], Counter()
        for s, i in sorted(scores, reverse=True):
            d = self.docs[i]
            if per[d["doc"]] >= per_doc:
                continue
            out.append(d); per[d["doc"]] += 1
            if len(out) >= k:
                break
        return out


GENERIC_NODES = {"anaerobic digestion", "digestion", "process", "substrate", "biogas", "methane", "reactor", "digester",
                 "anaerobic", "biomass", "pretreatment", "treatment", "performance", "efficiency", "co-digestion",
                 "increase", "yield", "time", "effect", "condition", "residue", "co", "potential", "addition", "lag",
                 "all pretreatment", "other pretreatment", "no pretreatment", "all treatment", "other organic", "crop",
                 "sludge", "wheat", "steam", "thermal", "acid", "mechanical", "enzymatic", "degradable", "loading"}
SIGNED = {"increases", "decreases", "improves", "inhibits"}


class Subgraph:
    def __init__(self, gdir):
        self.edges = list(csv.DictReader(open(Path(gdir) / "edges.csv", encoding="utf-8")))
        self.nodes = {r["node"]: r for r in csv.DictReader(open(Path(gdir) / "nodes.csv", encoding="utf-8"))}
        # every word of the node (numbers included) must be in the question: "0.35 l of methane" is not a seed
        self.nwords = {n: {sing(w) for w in re.findall(r"[a-z0-9][a-z0-9/\-\.]*", n.lower()) if w not in STOP}
                       for n in self.nodes}
        self.degree = Counter()
        for e in self.edges:
            self.degree[e["source"]] += 1; self.degree[e["target"]] += 1

    def top(self, question, k=60):
        q = {sing(w) for w in re.findall(r"[a-z0-9][a-z0-9/\-\.]*", question.lower().replace("-", " ")) if w not in STOP}
        q |= {sing(w) for w in toks(question)}
        seeds = {n for n, t in self.nwords.items() if t and t <= q and n not in GENERIC_NODES}
        # specific seeds (few relations) weigh more than hubs such as "methane yield"
        weight = {n: 1 / math.log(2 + self.degree[n]) for n in seeds}
        scored = []
        for e in self.edges:
            ends = [x for x in (e["source"], e["target"]) if x in seeds]
            if not ends:
                continue
            s = 4 * len(ends) + 6 * sum(weight[x] for x in ends) + (2 if e["relation"] in SIGNED else 0) \
                + math.log1p(int(e["n_docs"]))
            scored.append((s, e))
        scored.sort(key=lambda x: -x[0])
        return [e for _, e in scored[:k]], sorted(seeds)


# ---------------------------------------------------------------- model
class LLM:
    def __init__(self, model, cache_dir, key=None):
        self.model = model; self.cache = Path(cache_dir); self.cache.mkdir(parents=True, exist_ok=True)
        self.key = key; self.usage = Counter(); self.calls = Counter()

    def path(self, prompt, temperature, tag):
        h = hashlib.sha1(json.dumps([self.model, temperature, prompt, tag]).encode()).hexdigest()
        return self.cache / f"{h}.json"

    def __call__(self, prompt, temperature, tag, max_tokens=4000):
        f = self.path(prompt, temperature, tag)
        if f.exists():
            self.calls["cached"] += 1
            return json.loads(f.read_text())
        if self.key is None:
            raise RuntimeError("no API key")
        import requests
        body = {"model": self.model, "temperature": temperature, "max_tokens": max_tokens,
                "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": prompt}]}
        for attempt in range(5):
            try:
                r = requests.post(URL, headers={"Authorization": f"Bearer {self.key}"}, json=body, timeout=180)
            except Exception:
                time.sleep(3 * (attempt + 1)); continue
            if r.status_code in (429, 500, 502, 503):
                time.sleep(3 * (attempt + 1)); continue
            if r.status_code == 402:
                raise RuntimeError("402 Payment Required: OpenRouter credit exhausted")
            r.raise_for_status()
            d = r.json()
            content = re.sub(r"^```(json)?|```$", "", d["choices"][0]["message"]["content"].strip(), flags=re.M)
            try:
                out = json.loads(content)
            except json.JSONDecodeError:
                continue
            for k2, v in (d.get("usage") or {}).items():
                if isinstance(v, (int, float)):
                    self.usage[k2] += v
            self.calls["api"] += 1
            f.write_text(json.dumps(out))
            return out
        raise RuntimeError("model call failed after retries")


# ---------------------------------------------------------------- pipeline
def graph_context(sub, question):
    es, _ = sub.top(question)
    items = "\n".join(f"- {e['source']} --{e['relation']}--> {e['target']} [{e['n_docs']}] "
                      f"\"{squeeze(e['evidence_example'])[:160]}\"" for e in es)
    return CTX_GRAPH.format(items=items or "(no relations found)"), USE_CTX


def fmt_hyps(hs):
    return "\n".join(f"{i}. {h.get('hypothesis', '')} (Rationale: {h.get('rationale', '')})" for i, h in enumerate(hs, 1))


# thresholds in free text: words only (doses, temperatures and formulas such as H2O2 carry digits)
THRESHOLD_WORDS = (r"\b(optim\w*|best|maxim\w*|minim\w*|threshold|above|below|beyond|exceed\w*|excess\w*|too|"
                   r"moderate|balanced|appropriate|adequate|suitable|range|between|critical|limit\w*)\b")
UP = r"increas|enhanc|improv|rais|promot|accelerat|boost|higher|stimulat|favou?r"
DOWN = r"decreas|reduc|lower|inhibit|suppress|declin|shorten|diminish|impair|limit|hinder|less"


def direction_sign(d):
    d = str(d or "").lower().strip()
    if d in ("increases", "increase"):
        return 1
    if d in ("decreases", "decrease"):
        return -1
    up, down = bool(re.search(UP, d)), bool(re.search(DOWN, d))
    if re.search(r"leads? to|results? in|causes?", d) and (up or down) and not (up and down):
        return 1 if up else -1
    if up != down and not re.search(r"maxim|minim|optim|unalter|no effect|may|might|could", d):
        return 1 if up else -1
    return None


NOT_DIGESTION_TEMP = (r"(pretreat\w*|explosion|hydrothermal|steam|autoclav\w*|hydrolysis|microwave)\s+temperature$"
                      r"|^temperature of (the )?(\w+ )?(pretreat|explosion|hydrothermal|steam|autoclav|hydrolysis)")
NOT_OUTCOME = r"\b(time|days|duration|period) (to|until|required|needed|for)\b|^(effectiveness|effect|ability|capacity)\b"


def check_claims(cdb, claims):
    out = []
    for c in claims:
        f, o = str(c.get("factor", "")), str(c.get("outcome", ""))
        kind = c.get("factor_kind") if c.get("factor_kind") in KINDS else "other"
        # "leads to | reduction in hemicellulose" -> decreases | hemicellulose
        m = re.match(r"\s*(?:a |an |slight |significant )?(reduction|decrease|decline|loss|increase|improvement|rise)s? (?:in|of) (.+)", o.lower())
        d = str(c.get("direction", ""))
        if m and direction_sign(d) is None and not re.search(r"may|might|could|unalter", d.lower()):
            d = "decreases" if m.group(1) in ("reduction", "decrease", "decline", "loss") else "increases"
            o = m.group(2)
        sign = direction_sign(d)
        row = dict(h=c.get("h"), factor=f, factor_kind=kind, direction=c.get("direction"), outcome=o,
                   substrate=c.get("substrate", ""), magnitude=c.get("magnitude", ""),
                   conditions=c.get("conditions", ""), shape=c.get("shape", ""))
        if str(c.get("shape", "")).startswith("optimum") or re.search(THRESHOLD_WORDS, f.lower()):
            out.append(dict(row, status="threshold_or_optimum_claim")); continue
        if sign is None:
            out.append(dict(row, status="no_direction")); continue
        fn, on = cdb.normalize_phrase(f), cdb.normalize_phrase(o)
        f_an = cdb.anchor_phrase(fn, kind)
        o_an = cdb.anchor_phrase(on, "outcome")
        if re.search(NOT_DIGESTION_TEMP, fn):
            f_an = {}            # temperature of a pretreatment is a dose, not the digestion temperature
        if re.search(NOT_OUTCOME, on) and not re.search(r"\blag\b", on):
            o_an = {}            # time to peak, effectiveness of ...: no such variable in the database
        if not f_an:
            out.append(dict(row, status="factor_not_in_database")); continue
        if not o_an:
            out.append(dict(row, status="outcome_not_in_database")); continue
        levels = []
        ids = cdb.substrate_ids(row["substrate"]) if row["substrate"] else set()
        if ids:
            levels.append(("substrate", lambda r, ids=ids: r["sub"] in ids))
            cls = Counter(cdb.subs[i]["cls"] for i in ids).most_common(1)[0][0]
            if cls != "unknown":
                levels.append((f"class:{cls}", lambda r, cls=cls: r["cls"] == cls))
        elif row["substrate"]:
            # a class named in words ("lignocellulosic residues", "animal manure"): same keyword rules as kg_anclar
            cls = next((c for pat, c in CLASS_KEYWORDS if re.search(pat, row["substrate"].lower())), None)
            if cls:
                levels.append((f"class:{cls}", lambda r, cls=cls: r["cls"] == cls))
        levels.append(("all", None))
        res = None
        for lvl, keep in levels:
            res = cdb.check(fn, f_an, sign, on, o_an, keep=keep, threshold_re=THRESHOLD_WORDS)
            if "skip" in res or res["verdict_independent"] != "no_data":
                break
        if "skip" in res:
            out.append(dict(row, status=res["skip"], variable=res.get("variable", ""))); continue
        out.append(dict(row, status="checked", level=lvl, variable=res["variable"], test=res["test"],
                        verdict=res["verdict_independent"], n_studies=res["n_studies_independent"],
                        votes_for=res["votes_for"], votes_against=res["votes_against"], details=res["details"]))
    return out


def verdict_text(checked):
    lines = []
    for c in checked:
        if c["status"] == "checked":
            lines.append(f"- H{c['h']}: {c['factor']} {c['direction']} {c['outcome']}: {c['verdict'].upper()} "
                         f"({c['votes_for']} studies for, {c['votes_against']} against; {c['details'][:300]})")
        else:
            lines.append(f"- H{c['h']}: {c['factor']} {c['direction']} {c['outcome']}: not testable in the database "
                         f"({c['status']})")
    return "\n".join(lines) or "- no quantitative claims found"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="preguntas.csv")
    ap.add_argument("--questions-limit", type=int, default=0)
    ap.add_argument("--configs", nargs="*", default=["llm", "rag", "graph", "graph_check"])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--model", default="google/gemini-2.5-flash")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--graph", default="grafo_v1_fus")
    ap.add_argument("--md-dir", default=str(HOME / "schema-miner/anaerobic-digestion/papers-md"))
    ap.add_argument("--exclude", nargs="*", default=["heldout.txt", "corpus_exclude.txt"])
    ap.add_argument("--db", default="../agriwaste_derivadas_20260919.db")
    ap.add_argument("--heldout", default="heldout.txt")
    ap.add_argument("--out", default="agentes_v1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)

    qs = list(csv.DictReader(open(a.questions, encoding="utf-8")))
    if a.questions_limit:
        qs = qs[:a.questions_limit]
    n_calls = len(qs) * a.runs * (2 * len({"llm", "rag", "graph", "graph_concrete", "llm_concrete"} & set(a.configs)) + 2 * ("graph_check" in a.configs))
    print(f"{len(qs)} questions x {a.runs} runs x configs {a.configs}: about {n_calls} model calls "
          f"(~{n_calls * 0.004:.2f} $ with gemini-2.5-flash); cached calls are free")

    # retrieval
    rag = sub = None
    if "rag" in a.configs:
        import kg_construir as K
        docs = K.load_docs(SimpleNamespace(md_dir=a.md_dir, abstracts=None, wos=None, max_abstracts=0, exclude=a.exclude))
        pieces = [dict(doc=k, text=c) for k, d in docs.items() for c in K.chunks(d["text"], 1500)]
        rag = BM25(pieces)
        print(f"RAG index: {len(docs)} articles, {len(pieces)} passages")
    if {"graph", "graph_check", "graph_concrete"} & set(a.configs):
        sub = Subgraph(a.graph)
    if a.dry_run:
        for q in qs[:3]:
            if sub:
                es, seeds = sub.top(q["question"])
                print(f"\n{q['id']} graph seeds: {seeds[:12]}; {len(es)} relations, e.g. "
                      + "; ".join(f"{e['source']} {e['relation']} {e['target']}" for e in es[:5]))
            if rag:
                print(f"{q['id']} RAG: " + "; ".join(d["doc"] for d in rag.top(q["question"])))
        return

    import kg_construir as K
    llm = LLM(a.model, out / "cache", K.api_key())
    cdb = CheckDB(a.db, a.heldout)

    def context(cfg, question):
        if cfg == "llm":
            return "", ""
        if cfg == "llm_concrete":
            return "", USE_CTX_CONCRETE.split("\n", 1)[1]
        if cfg == "rag":
            items = "\n".join(f"[{i}] {squeeze(d['text'])[:1200]}" for i, d in enumerate(rag.top(question), 1))
            return CTX_RAG.format(items=items), USE_CTX
        ctx, use = graph_context(sub, question)
        return ctx, (USE_CTX_CONCRETE if cfg == "graph_concrete" else use)

    def task(q, cfg, run):
        base = "graph" if cfg == "graph_check" else cfg
        ctx, use = context(base, q["question"])
        hyps = llm(GEN.format(question=q["question"], context=ctx, use_context=use), a.temperature,
                   f"gen-{base}-run{run}").get("hypotheses", [])[:3]
        claims = llm(EXTRACT.format(hypotheses=fmt_hyps(hyps)), 0, "extract").get("claims", [])
        checked = check_claims(cdb, claims)
        rec = dict(qid=q["id"], config=cfg, run=run, hypotheses=hyps)
        if cfg == "graph_check":
            rec["before"] = dict(hypotheses=hyps, claims=checked)
            hyps = llm(REVISE.format(question=q["question"], hypotheses=fmt_hyps(hyps), verdicts=verdict_text(checked)),
                       a.temperature, f"revise-run{run}").get("hypotheses", [])[:3]
            claims = llm(EXTRACT.format(hypotheses=fmt_hyps(hyps)), 0, "extract").get("claims", [])
            checked = check_claims(cdb, claims)
            rec["hypotheses"] = hyps
        rec["claims"] = checked
        return rec

    jobs = [(q, cfg, run) for q in qs for run in range(1, a.runs + 1) for cfg in a.configs]
    recs = []
    # two phases: graph_check reuses the cached "graph" generation of the same run
    for phase in ([j for j in jobs if j[1] != "graph_check"], [j for j in jobs if j[1] == "graph_check"]):
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(task, *j): j for j in phase}
            for i, f in enumerate(as_completed(futs), 1):
                try:
                    recs.append(f.result())
                except RuntimeError as e:
                    if "402" in str(e):
                        sys.exit(f"stopped: {e}; re-run after topping up, finished calls are cached")
                    print(f"  {futs[f][0]['id']} {futs[f][1]} run {futs[f][2]}: {e}")
                if i % 20 == 0:
                    print(f"  {i}/{len(phase)}; calls {dict(llm.calls)}")
    recs.sort(key=lambda r: (r["qid"], r["config"], r["run"]))
    with open(out / "hypotheses.jsonl", "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------ claims table and summary
    cols = ["qid", "config", "run", "h", "factor", "factor_kind", "direction", "outcome", "substrate", "magnitude",
            "conditions", "shape",
            "status", "level", "variable", "test", "verdict", "n_studies", "votes_for", "votes_against", "details"]
    rows = [dict({k: "" for k in cols}, qid=r["qid"], config=r["config"], run=r["run"], **c) for r in recs for c in r["claims"]]
    with open(out / "claims.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

    def summarize(rs):
        st = Counter(r["status"] for r in rs)
        ver = Counter(r["verdict"] for r in rs if r["status"] == "checked")
        dec = ver["supported"] + ver["contradicted"]
        return dict(claims=len(rs), status=dict(st), verdicts=dict(ver),
                    checkable_share=round(st["checked"] / len(rs), 3) if rs else None,
                    with_data_share=round((st["checked"] - ver["no_data"]) / len(rs), 3) if rs else None,
                    supported_of_decided=round(ver["supported"] / dec, 3) if dec else None,
                    contradicted_of_with_data=round(ver["contradicted"] / (st["checked"] - ver["no_data"]), 3)
                    if st["checked"] - ver["no_data"] else None)

    def boot(cfg, n=2000):
        """95 % interval of supported_of_decided, resampling questions"""
        by_q = defaultdict(list)
        for r in rows:
            if r["config"] == cfg and r["status"] == "checked" and r["verdict"] in ("supported", "contradicted"):
                by_q[r["qid"]].append(r["verdict"] == "supported")
        keys = list(by_q)
        if len(keys) < 3:
            return None
        rng = random.Random(a.seed); vals = []
        for _ in range(n):
            sample = [x for k in (rng.choice(keys) for _ in keys) for x in by_q[k]]
            if sample:
                vals.append(sum(sample) / len(sample))
        vals.sort()
        return [round(vals[int(.025 * len(vals))], 3), round(vals[int(.975 * len(vals)) - 1], 3)]

    summary = {"questions": len(qs), "runs": a.runs, "model": a.model, "temperature": a.temperature,
               "calls": dict(llm.calls), "usage": dict(llm.usage), "by_config": {}}
    for cfg in a.configs:
        rs = [r for r in rows if r["config"] == cfg]
        s = summarize(rs); s["supported_of_decided_ci95"] = boot(cfg)
        s["hypotheses"] = sum(len(r["hypotheses"]) for r in recs if r["config"] == cfg)
        s["claims_per_hypothesis"] = round(len(rs) / s["hypotheses"], 2) if s["hypotheses"] else None
        summary["by_config"][cfg] = s
    if "graph_check" in a.configs:
        before = [dict(c, config="graph_check_before") for r in recs if r["config"] == "graph_check" for c in r["before"]["claims"]]
        summary["by_config"]["graph_check_before_revision"] = summarize(before)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # review sample: claims with a verdict, to check extraction and test by hand
    rng = random.Random(a.seed)
    chk = [r for r in rows if r["status"] == "checked"]
    sample = rng.sample(chk, min(60, len(chk)))
    with open(out / "review_sample.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["qid", "config", "claim", "substrate", "level", "test", "verdict", "details",
                    "claim_extracted_right (yes/no)", "test_appropriate (yes/no)", "note"])
        for r in sample:
            w.writerow([r["qid"], r["config"], f"{r['factor']} [{r['factor_kind']}] {r['direction']} {r['outcome']}",
                        r["substrate"], r["level"], r["test"], r["verdict"], r["details"][:300], "", "", ""])
    print(f"\nwritten: {out}/hypotheses.jsonl, claims.csv, summary.json, review_sample.csv")


if __name__ == "__main__":
    main()
