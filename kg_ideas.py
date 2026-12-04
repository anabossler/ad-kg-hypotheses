#!/usr/bin/env python3
"""Candidate hypotheses worth testing in the lab, from the hypothesis-generation pipeline.

The evaluation showed that the claims the database confirms are mostly predictable (they repeat the majority
direction of the literature), while claims that are rare across runs are right about half the time. Ideas worth an
experiment are therefore the ones the database CANNOT yet decide, or the ones that go against the majority and still
have some support. Two modes:

  python3 kg_ideas.py existentes            # no model calls, no cost
      Mines the 2,100 existing hypotheses (claims.csv of agentes_v2/v3/v4, hypotheses.jsonl and judge scores of
      agentes_v4) for:
        untested      the checker could anchor factor and outcome, but no study in the database measured it
        outside_db    factor, outcome or shape (optimum, threshold) that the database cannot represent
        contrarian    a study supports the claim, but most OTHER studies show the opposite direction
      Duplicates (same question, factor, direction, outcome, substrate) are merged; each idea is ranked by the mean
      of the three blind judges (plausibility, specificity, novelty) plus bonuses for being untested or contrarian,
      rare across runs, or found by several configurations. Writes ideas/existentes.csv (all) and
      ideas/existentes.md (short list: at most 2 per question).

  python3 kg_ideas.py nuevas --dry-run      # estimate the cost first
  python3 kg_ideas.py nuevas --runs 2       # about 0.6 USD with gemini-2.5-flash + deepseek critic
      Generates NEW hypotheses with the setting that agreed best with the data (literature in the context and a
      corroboration step), told explicitly what is already established for the question (so it does not repeat it)
      and which directions nobody has measured. Per question and run:
        1. BM25 passages from the same 134 articles (never the database);
        2. draft: 4 hypotheses, each a BMP batch test (substrate, intervention, outcome, direction, magnitude);
        3. corroborate: checked and corrected against BM25 excerpts for each hypothesis;
        4. claims extracted and checked against the database (kg_agentes EXTRACT + check_claims): a new idea is one
           whose claims the database cannot decide yet; contradicted ones are dropped;
        5. critic from another family (deepseek) scores plausibility, novelty and testability 1-5.
      Writes ideas/nuevas.csv, ideas/nuevas.md and, with the existing list, ideas/LISTA_FINAL.md.

The API key is read from SAIA_API_KEY (the read -s line). All calls are cached in ideas/cache: re-runs are free.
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
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HOME = Path.home()
OUT = Path("ideas")
STOP = set("a an the of in on to for and or with by at from as is are be been into than that this these those its it "
           "their under over between during after before via per using use effect effects increase increases "
           "decrease decreases higher lower more less".split())
MEASURABLE = re.compile(r"methane|biogas|bmp|yield|lag|hydrolysis|vfa|volatile fatty|ph\b|ammonia|h2s|production rate|"
                        r"biodegradab|digestion time|kinetic|rate constant|cod|vs removal|solids", re.I)
DIRS = ["agentes_v2", "agentes_v3", "agentes_v4"]


# ------------------------------------------------------------------ small helpers
def words(s):
    s = re.sub(r"\b(pre|co|bio|post)[-\s]+(?=[a-z])", r"\1", (s or "").lower())    # pre-treatment = pretreatment
    w = re.findall(r"[a-z0-9]+", s)
    return [x[:-1] if len(x) > 4 and x.endswith("s") else x for x in w if x not in STOP]


def fkey(r):
    return " ".join(sorted(set(words(r.get("factor", "")))))


def sig(factor, direction, outcome, substrate=""):
    d = re.sub(r"[^a-z]", "", (direction or "").lower())[:4]          # "incr" / "decr" (STOP drops these words)
    return " | ".join([" ".join(sorted(set(words(factor)))), d, " ".join(sorted(set(words(outcome)))),
                       " ".join(sorted(set(words(substrate))))])


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def short(s, n=300):
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    return s if len(s) <= n else s[:n - 1] + "…"


# ------------------------------------------------------------------ data from the earlier runs
def load_claims():
    import kg_evidencia as E
    ns = argparse.Namespace(source="known", dirs=DIRS, rq2="rq2")
    rows = E.load(ns)
    for r in rows:
        r["_cs"] = E.claim_sign(r["direction"])
        r["_votes"] = E.parse_votes(r["_details"]) if r["_status"] == "checked" else []
    return rows, E


def load_hypotheses():
    hyp = {}
    for d in reversed(DIRS):                               # the latest run that has a configuration wins
        f = Path(d) / "hypotheses.jsonl"
        if not f.exists():
            continue
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            k = (r["qid"], r["config"], str(r["run"]))
            if k not in hyp:
                hyp[k] = r
    return hyp


def load_judges():
    """mean of the judges per hypothesis: {(qid, config, run, h): {criterion: mean}} and per (qid, config, run)"""
    files = [Path(d) / "juez" / "scores.csv" for d in DIRS if (Path(d) / "juez" / "scores.csv").exists()]
    if not files:
        print("  judge scores not found (agentes_v*/juez/scores.csv): ranking without them")
        return {}, {}, []
    rows = [r for f in files for r in csv.DictReader(open(f, encoding="utf-8"))]   # all directories, not only the last
    f = ", ".join(str(x) for x in files)
    cols = {c.lower(): c for c in rows[0]} if rows else {}
    pick = lambda *names: next((cols[n] for n in names if n in cols), None)
    cq, cc, cr = pick("qid", "question_id"), pick("config", "configuration"), pick("run")
    ch = pick("h", "hyp", "hypothesis_index", "idx", "i", "hid", "n")
    crit = [c for c in ("plausibility", "specificity", "novelty", "relevance") if c in cols]
    if not (cq and cc and cr and crit):
        print(f"  judge scores: columns not recognised ({list(rows[0])[:12]}): ranking without them")
        return {}, {}, []
    cid = pick("id", "hyp_id", "hypothesis_id")
    hmap = {}
    if not ch and cid:
        # one id per judged hypothesis: its index is the trailing number of the id if that is 1-3, else the order in
        # which the ids of the same (question, configuration, run) first appear in the file
        order = defaultdict(list)
        for r in rows:
            k = (r[cq], r[cc], str(r[cr]))
            if r[cid] not in order[k]:
                order[k].append(r[cid])
        for k, ids in order.items():
            for i, x in enumerate(ids, 1):
                m = re.search(r"(\d+)\s*$", str(x))
                tail = int(m.group(1)) if m else None
                hmap[x] = str(tail) if tail is not None and 1 <= tail <= 3 and len(ids) <= 3 else str(i)
        print(f"  judge ids (e.g. {rows[0][cid]!r}) mapped to the hypothesis index within each run")
    acc, acc_run = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for r in rows:
        k = (r[cq], r[cc], str(r[cr]))
        hh = str(r[ch]) if ch else hmap.get(r[cid]) if cid else None
        for c in crit:
            v = fnum(r[cols[c]])
            if hh:
                acc[k + (hh,)][c].append(v)
            acc_run[k][c].append(v)
    per_h = {k: {c: mean(v) for c, v in d.items()} for k, d in acc.items()}
    per_run = {k: {c: mean(v) for c, v in d.items()} for k, d in acc_run.items()}
    print(f"  judge scores: {f} ({len(rows)} rows; per hypothesis: {'yes, column ' + ch if ch else ('yes, from ' + cid if cid else 'no, per run')})")
    return per_h, per_run, crit


def questions():
    """question texts: from hypotheses.jsonl if stored there, else from the questions file kg_agentes.py uses"""
    out = {}
    try:
        import argparse as apm
        import kg_agentes as A

        class Got(Exception):
            pass

        orig = apm.ArgumentParser.parse_args

        def grab(self, *x, **k):
            raise Got(orig(self, *x, **k))
        argv, sys.argv = sys.argv, ["kg_agentes.py", "--dry-run"]
        apm.ArgumentParser.parse_args = grab
        try:
            A.main()
            ns = None
        except Got as g:
            ns = g.args[0]
        except SystemExit:
            ns = None
        finally:
            apm.ArgumentParser.parse_args = orig
            sys.argv = argv
        p = Path(str(getattr(ns, "questions", "") or "")).expanduser() if ns else None
        if p and p.exists():
            txt = p.read_text(encoding="utf-8")
            try:
                data = json.loads(txt)
                data = data.get("questions", data) if isinstance(data, dict) else data
            except json.JSONDecodeError:
                data = [json.loads(l) for l in txt.splitlines() if l.strip().startswith("{")]
                if not data:
                    data = list(csv.DictReader(txt.splitlines()))
            for q in data:
                if isinstance(q, dict):
                    qid = q.get("id") or q.get("qid")
                    qt = q.get("question") or q.get("text")
                    if qid and qt:
                        out[str(qid)] = qt
    except Exception as e:                                 # noqa: BLE001 (questions are a convenience)
        print(f"  question texts not loaded ({type(e).__name__}: {short(e, 120)})")
    return out


# ------------------------------------------------------------------ mode 1: existing hypotheses
def existentes(a):
    rows, E = load_claims()
    hyp, (per_h, per_run, crit), qtext = load_hypotheses(), load_judges(), questions()
    print(f"{len(rows)} claims from {', '.join(DIRS)}; {len(hyp)} hypothesis sets; {len(qtext)} question texts")
    # claims.csv numbers hypotheses from 0 in the later runs and from 1 in the earlier ones; judges and texts from 1
    hb = 1 if any(str(r.get("h", "")).strip() == "0" for r in rows) else 0
    print(f"  hypothesis index in claims.csv starts at {1 - hb}")

    # majority direction of the studies for each (variable, test), from the clear votes of all claims
    comp_sign = {}
    for r in rows:
        for v in r["_votes"]:
            if E.clear_alpha(v, a.alpha):
                comp_sign[(fkey(r), v["study"], r["variable"], r["_test"], v["body"])] = v["sign"]
    # pooled per factor as well: without it, every claim on the same outcome variable shared one pool
    by_vt = defaultdict(set)
    for (fk, st, var, test, body), s in comp_sign.items():
        by_vt[(fk, var, test)].add((st, s))

    def contrarian(r):
        sup = [v for v in r["_votes"] if E.clear_alpha(v, a.alpha) and v["sign"] == r["_cs"]]
        if not sup:
            return None
        for v in sup:
            c = Counter(s for st, s in by_vt[(fkey(r), r["variable"], r["_test"])] if st != v["study"])
            if c[-r["_cs"]] > c[r["_cs"]] and c[-r["_cs"]] >= 2:
                return f"supported by {v['study']}; {c[-r['_cs']]} other studies show the opposite, {c[r['_cs']]} agree"
        return None

    pop = defaultdict(set)
    cands = []
    for r in rows:
        if not r.get("factor") or r["_cs"] is None and r["_status"] != "threshold_or_optimum_claim":
            continue
        s = sig(r["factor"], r.get("direction", ""), r["variable"] or r.get("outcome", ""), r.get("substrate", ""))
        pop[(r["qid"], s)].add((r["config"], r["run"]))
        kind, why = None, ""
        if r["_status"] == "checked" and r["_verdict"] == "no_data":
            kind, why = "untested", "factor and outcome are in the database, but no study measured this"
        elif r["_status"] in ("factor_not_in_database", "outcome_not_in_database", "threshold_or_optimum_claim"):
            if MEASURABLE.search(r.get("outcome", "") or "") or r["_status"] == "threshold_or_optimum_claim":
                kind = "outside_db"
                why = {"factor_not_in_database": "the factor is not represented in the database",
                       "outcome_not_in_database": "the outcome is not a database variable",
                       "threshold_or_optimum_claim": "an optimum or threshold: testable with a dose series"}[r["_status"]]
        elif r["_status"] == "checked" and r["_verdict"] not in ("contradicted",):
            c = contrarian(r)
            if c:
                kind, why = "contrarian", c
        if kind:
            cands.append(dict(r, _sig=s, _kind=kind, _why=why))

    # an idea counts as untested only if no claim with the same content got data anywhere
    data_sigs = {(r["qid"], sig(r["factor"], r.get("direction", ""), r["variable"] or r.get("outcome", ""),
                                r.get("substrate", "")))
                 for r in rows if r.get("factor") and r["_status"] == "checked" and r["_verdict"] != "no_data"}
    ideas = {}
    for r in cands:
        k = (r["qid"], r["_sig"])
        key = (r["qid"], r["config"], str(r["run"]))
        rec = hyp.get(key, {})
        hs = rec.get("hypotheses", []) if isinstance(rec, dict) else []
        hi = int(r["h"]) + hb if str(r.get("h", "")).strip().isdigit() else None
        h = hs[hi - 1] if hi is not None and 0 < hi <= len(hs) else {}
        js = per_h.get(key + (str(hi),)) or per_run.get(key) or {}
        score = mean([js.get(c) for c in ("plausibility", "specificity", "novelty")])
        it = ideas.setdefault(k, dict(qid=r["qid"], kinds=set(), configs=set(), runs=set(), best=None, best_score=-1))
        it["kinds"].add(r["_kind"])
        it["configs"].add(r["config"])
        it["runs"].add((r["config"], r["run"]))
        s = score if score is not None else 0
        if s > it["best_score"]:
            it.update(best=r, best_score=s, judges=js, text=h.get("hypothesis") or h.get("text") or "",
                      rationale=h.get("rationale", ""))
    out = []
    for (qid, s), it in ideas.items():
        if (qid, s) in data_sigs:
            it["kinds"].discard("untested")
        if not it["kinds"]:
            continue
        r = it["best"]
        npop = len(pop[(qid, s)])
        bonus = max({"untested": 1.0, "contrarian": 1.0, "outside_db": 0.6}[k] for k in it["kinds"]) \
            + (0.5 if npop <= 3 else 0) + (0.3 if len(it["configs"]) >= 2 else 0)
        base = it["best_score"] if it["best_score"] >= 0 else 3.0
        if a.rank == "novelty":                            # judges' novelty alone: plausibility and specificity
            nv = it["judges"].get("novelty")               # reward textbook knowledge
            base = nv if isinstance(nv, (int, float)) else 0.0
        out.append(dict(qid=qid, question=qtext.get(qid, ""), kind="+".join(sorted(it["kinds"])),
                        score=round(base + bonus, 2), judges_mean=round(it["best_score"], 2) if it["best_score"] >= 0 else "",
                        plausibility=it["judges"].get("plausibility", ""), specificity=it["judges"].get("specificity", ""),
                        novelty=it["judges"].get("novelty", ""), runs=npop, configs=" ".join(sorted(it["configs"])),
                        factor=r["factor"], direction=r.get("direction", ""), outcome=r.get("outcome", ""),
                        substrate=r.get("substrate", ""), magnitude=r.get("magnitude", ""),
                        conditions=r.get("conditions", ""), status=r["_status"], verdict=r.get("_verdict", ""),
                        why=r["_why"], evidence=short(r.get("_details", ""), 400), hypothesis=short(it.get("text"), 700),
                        rationale=short(it.get("rationale"), 400), example=f"{r['config']} run {r['run']} H{r.get('h', '')}"))
    out.sort(key=lambda x: -x["score"])
    OUT.mkdir(exist_ok=True)
    stem = "existentes" if a.rank == "mean" else "existentes_novedad"
    with open(OUT / f"{stem}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]) if out else ["qid"])
        w.writeheader()
        w.writerows(out)
    short_list, per_q, quota = [], Counter(), Counter()
    limits = dict(untested=a.n * 2 // 5 + 1, contrarian=a.n // 4 + 1, outside_db=a.n // 3 + 1)
    for x in out:
        main = next((k for k in ("contrarian", "untested", "outside_db") if k in x["kind"]), x["kind"])
        if per_q[x["qid"]] >= 2 or quota[main] >= limits.get(main, a.n):
            continue
        short_list.append(x)
        per_q[x["qid"]] += 1
        quota[main] += 1
        if len(short_list) >= a.n:
            break
    write_md(OUT / f"{stem}.md", "Candidate hypotheses from the existing runs", short_list, existing=True)
    print(f"\n{len(cands)} candidate claims -> {len(out)} distinct ideas "
          f"({dict(Counter(k for x in out for k in x['kind'].split('+')))}); short list {len(short_list)}")
    for i, x in enumerate(short_list, 1):
        print(f"  {i:2d}. [{x['kind']}] {x['qid']} score {x['score']}: {x['factor']} {x['direction']} {x['outcome']}"
              f"{' (' + x['substrate'] + ')' if x['substrate'] else ''}")
    print(f"\nfunnel: {len(rows)} claims -> {len(cands)} candidate claims -> {len(out)} distinct ideas -> "
          f"short list {len(short_list)}")
    g = lambda x: any("graph" in c and "nograph" not in c for c in x["configs"].split())
    for name, xs in (("all ideas", out), ("short list", short_list)):
        if xs:
            print(f"  {name}: proposed by at least one graph configuration {sum(map(g, xs))}/{len(xs)}; "
                  f"only by configurations without graph {sum(not g(x) for x in xs)}/{len(xs)}")
    print(f"\nwritten: {OUT / (stem + '.csv')}, {OUT / (stem + '.md')}")


def write_md(path, title, items, existing=True):
    L = [f"# {title}", ""]
    for i, x in enumerate(items, 1):
        L.append(f"## {i}. {x.get('qid', '')} · {x.get('kind', '')} · score {x.get('score', '')}")
        if x.get("question"):
            L.append(f"*Question:* {x['question']}")
        if x.get("hypothesis"):
            L.append(f"**Hypothesis.** {x['hypothesis']}")
        L.append(f"**Claim.** {x.get('factor', '')} → {x.get('direction', '')} → {x.get('outcome', '')}"
                 + (f"; substrate: {x['substrate']}" if x.get("substrate") else "")
                 + (f"; magnitude: {x['magnitude']}" if x.get("magnitude") else "")
                 + (f"; conditions: {x['conditions']}" if x.get("conditions") else ""))
        if x.get("bmp_test"):
            L.append(f"**BMP test.** {x['bmp_test']}")
        if x.get("mechanism") or x.get("rationale"):
            L.append(f"**Why it could hold.** {x.get('mechanism') or x.get('rationale')}")
        L.append(f"**Why it is worth testing.** {x.get('why', '')}")
        if x.get("kind") != "new":
            L.append(f"*Judges (mean of 3):* plausibility {fmt(x.get('plausibility'))}, specificity "
                     f"{fmt(x.get('specificity'))}, novelty {fmt(x.get('novelty'))} · proposed in {x.get('runs')} "
                     f"runs by {x.get('configs')} · example: {x.get('example')}")
        else:
            L.append(f"*Critic ({x.get('critic_model', '')}):* plausibility {x.get('plausibility')}, novelty "
                     f"{x.get('novelty')}, testability {x.get('testability')} — {x.get('critic_reason', '')}")
            L.append(f"*Database check:* {x.get('db_check', '')}")
        if x.get("evidence"):
            L.append(f"*Evidence in the database:* {x['evidence']}")
        L.append("")
    path.write_text("\n".join(L), encoding="utf-8")


def fmt(v):
    v = fnum(v)
    return "–" if v is None else f"{v:.2f}"


# ------------------------------------------------------------------ mode 2: new hypotheses
URL = "https://openrouter.ai/api/v1/chat/completions"


class LLM:
    def __init__(self, cache):
        self.key = os.environ.get("SAIA_API_KEY") or sys.exit("no SAIA_API_KEY: run the read -s line first")
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        self.calls, self.cost = Counter(), 0.0

    def check_key(self):
        import requests
        r = requests.get("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {self.key}"}, timeout=30)
        if r.status_code != 200:
            sys.exit(f"the OpenRouter key is not valid (HTTP {r.status_code}, key length {len(self.key)}; a valid key "
                     f"has 73 characters): run the read -s line again and paste the key once")
        print(f"  OpenRouter key OK (length {len(self.key)})")

    def __call__(self, model, prompt, temperature, tag):
        import requests
        h = hashlib.sha1(json.dumps([model, temperature, tag, prompt]).encode()).hexdigest()
        f = self.cache / f"{h}.json"
        if f.exists():
            self.calls["cached"] += 1
            return json.load(open(f, encoding="utf-8"))["parsed"]
        body = dict(model=model, temperature=temperature, messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"}, usage={"include": True})
        for attempt in range(5):
            r = requests.post(URL, headers={"Authorization": f"Bearer {self.key}"}, json=body, timeout=240)
            if r.status_code == 402:
                raise RuntimeError("402: no credit left on OpenRouter")
            if r.status_code == 401:
                raise RuntimeError("401: the OpenRouter key was rejected")
            if r.status_code in (408, 429, 500, 502, 503, 504):
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            j = r.json()
            text = j["choices"][0]["message"]["content"] or ""
            parsed = parse_json(text)
            if parsed is None:
                time.sleep(2)
                continue
            self.cost += float((j.get("usage") or {}).get("cost") or 0)
            self.calls["api"] += 1
            json.dump(dict(model=model, tag=tag, parsed=parsed), open(f, "w", encoding="utf-8"), ensure_ascii=False)
            return parsed
        raise RuntimeError(f"no valid JSON from {model} after 5 tries ({tag})")


def parse_json(text):
    text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


class BM25:
    def __init__(self, passages, k1=1.5, b=0.75):
        self.p = passages
        self.toks = [words(x["text"]) for x in passages]
        self.N = len(passages)
        self.avg = sum(map(len, self.toks)) / max(1, self.N)
        df = Counter(t for ts in self.toks for t in set(ts))
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.tf = [Counter(ts) for ts in self.toks]
        self.k1, self.b = k1, b

    def top(self, query, k=5, per_doc=1):
        q = set(words(query))
        sc = []
        for i, tf in enumerate(self.tf):
            L = len(self.toks[i]) or 1
            s = sum(self.idf.get(t, 0) * tf[t] * (self.k1 + 1) / (tf[t] + self.k1 * (1 - self.b + self.b * L / self.avg))
                    for t in q if t in tf)
            if s > 0:
                sc.append((s, i))
        out, seen = [], Counter()
        for s, i in sorted(sc, reverse=True):
            d = self.p[i]["doc"]
            if seen[d] < per_doc:
                out.append(self.p[i])
                seen[d] += 1
            if len(out) >= k:
                break
        return out


BIB = re.compile(r"\(\d{4}\)|\bdoi\b|et al\.|\d+\(\d+\):\d+", re.I)


def passages(a, size=900):
    """the 134 full texts of the graph corpus cut into passages of about `size` characters at sentence ends;
    passages that look like reference lists are skipped"""
    from kg_solape import graph_docs
    ns = argparse.Namespace(md_dir=a.md_dir, exclude=a.exclude, graph="grafo_v1")
    docs = graph_docs(ns)
    out = []
    for key, text in docs:
        sents = re.split(r"(?<=[.!?])\s+|\n{2,}|\n(?=#)", text)
        buf = ""
        for snt in sents:
            snt = re.sub(r"\s+", " ", snt).strip()
            if not snt:
                continue
            if len(buf) + len(snt) > size and buf:
                if len(BIB.findall(buf)) < 4:
                    out.append(dict(doc=key, text=buf))
                buf = ""
            buf = (buf + " " + snt).strip()
            while len(buf) > 2 * size:                     # a sentence-less block (a table): cut it
                head, buf = buf[:size], buf[size:]
                if len(BIB.findall(head)) < 4:
                    out.append(dict(doc=key, text=head))
        if buf and len(BIB.findall(buf)) < 4:
            out.append(dict(doc=key, text=buf))
    print(f"  literature index: {len(docs)} articles, {len(out)} passages (database never used as context)")
    if len(out) < 10 * max(1, len(docs)):
        print("  WARNING: few passages per article; check that the full texts are loaded")
    return out


DRAFT = """You are an expert in anaerobic digestion and biochemical methane potential (BMP) testing.

Design question: "{question}"

What the literature and our verified database ALREADY ESTABLISH for this question (do NOT propose these again, nor
trivial variants of them):
{consensus}

Directions that hypotheses often state but that NO study in our database has measured yet (you may build on them):
{gaps}

Excerpts from the literature:
{excerpts}

Propose 4 NEW hypotheses that a lab could test in one BMP batch campaign (about 30-60 days, mesophilic or
thermophilic, triplicates). Each must be:
- new: not a restatement of the established results above; prefer combinations, doses, substrates or conditions that
  the excerpts suggest but do not test;
- concrete: one substrate, one intervention (pretreatment, additive, co-substrate or condition, with a dose or level),
  one measurable outcome (methane yield, maximum production rate, lag phase, VS removal, VFA, pH...), the expected
  direction and an expected magnitude;
- plausible: a mechanism consistent with the excerpts.

Answer only with JSON:
{{"hypotheses": [{{"hypothesis": "one sentence", "substrate": "...", "intervention": "...", "outcome": "...",
"direction": "increases|decreases", "expected_magnitude": "...", "mechanism": "...", "bmp_test": "control, treatment
levels, replicates, duration, what to measure", "why_new": "...", "closest_excerpt": 1}}]}}"""

CORROB = """You proposed these hypotheses for the design question "{question}":
{hyps}

Check each one against these literature excerpts:
{excerpts}

For each hypothesis: if an excerpt already shows the same result, mark it "known"; if an excerpt contradicts its
direction, correct it or mark it "contradicted"; otherwise keep it, making the dose, outcome and magnitude as
realistic as the excerpts allow. Keep every field. Answer only with JSON:
{{"hypotheses": [{{"hypothesis": "...", "substrate": "...", "intervention": "...", "outcome": "...", "direction": "...",
"expected_magnitude": "...", "mechanism": "...", "bmp_test": "...", "why_new": "...", "status":
"kept|revised|known|contradicted", "note": "..."}}]}}"""

CRITIC = """You review research proposals in anaerobic digestion. Score each hypothesis from 1 to 5 for
plausibility (consistent with known biochemistry and process engineering), novelty (not already a standard result)
and testability (one BMP batch campaign could decide it). Be strict: 5 is rare.

{hyps}

Answer only with JSON: {{"scores": [{{"i": 1, "plausibility": 0, "novelty": 0, "testability": 0, "reason": "one sentence"}}]}}"""


def fmt_list(hs, extra=False):
    L = []
    for i, h in enumerate(hs, 1):
        L.append(f"H{i}. {h.get('hypothesis', '')} [substrate: {h.get('substrate', '')}; intervention: "
                 f"{h.get('intervention', '')}; outcome: {h.get('outcome', '')} {h.get('direction', '')}, "
                 f"{h.get('expected_magnitude', '')}]" + (f" Mechanism: {h.get('mechanism', '')}" if extra else ""))
    return "\n".join(L)


def nuevas(a):
    OUT.mkdir(exist_ok=True)
    rows, E = load_claims()
    qtext = questions()
    if not qtext:
        sys.exit("question texts not found: pass --questions-file with a json list of {id, question}")
    qids = sorted(qtext)[: a.questions_limit or None]
    # what is established (supported by >= 2 studies) and what nobody measured, per question
    cons, gaps = defaultdict(Counter), defaultdict(Counter)
    for r in rows:
        txt = f"{r.get('factor', '')} {r.get('direction', '')} {r.get('outcome', '')}" + \
              (f" ({r['substrate']})" if r.get("substrate") else "")
        if r["_status"] == "checked" and r["_verdict"] == "supported" and (fnum(r.get("n_studies")) or 0) >= 2:
            cons[r["qid"]][txt.strip()] += 1
        elif r["_status"] == "checked" and r["_verdict"] == "no_data":
            gaps[r["qid"]][txt.strip()] += 1
    n_calls = len(qids) * a.runs * 4
    est = len(qids) * a.runs * 0.015
    print(f"{len(qids)} questions x {a.runs} runs: {n_calls} model calls ({a.model} draft, corroboration, extraction; "
          f"{a.critic} critic); about {est:.2f} USD; cached calls are free")
    if a.dry_run:
        q = qids[0]
        print(f"\nexample, {q}: {qtext[q]}\n  established: {[t for t, _ in cons[q].most_common(4)]}\n"
              f"  unmeasured: {[t for t, _ in gaps[q].most_common(4)]}")
        return
    llm = LLM(OUT / "cache")
    llm.check_key()
    bm = BM25(passages(a))
    import kg_agentes as A
    from kg_checker import CheckDB
    check_claims = getattr(A, "check_claims", None)
    extract = getattr(A, "EXTRACT", None)
    cdb = CheckDB(a.db, "heldout.txt", verbose=False) if check_claims and extract else None
    if not cdb:
        print("  kg_agentes.check_claims / EXTRACT not found: new ideas will not be checked against the database")

    def task(qid, run):
        q = qtext[qid]
        ex = bm.top(q, k=6)
        prompt = DRAFT.format(question=q,
                              consensus="\n".join(f"- {t}" for t, _ in cons[qid].most_common(10)) or "- (none recorded)",
                              gaps="\n".join(f"- {t}" for t, _ in gaps[qid].most_common(6)) or "- (none recorded)",
                              excerpts="\n".join(f"[{i}] {short(p['text'], 900)}" for i, p in enumerate(ex, 1)))
        draft = llm(a.model, prompt, a.temperature, f"ideas-draft-run{run}").get("hypotheses", [])[:4]
        seen, ex2 = set(), []
        for h in draft:
            for p in bm.top(f"{h.get('hypothesis', '')} {h.get('mechanism', '')}", k=2):
                if p["doc"] + p["text"][:40] not in seen:
                    seen.add(p["doc"] + p["text"][:40])
                    ex2.append(p)
        hyps = llm(a.model, CORROB.format(question=q, hyps=fmt_list(draft, True),
                                          excerpts="\n".join(f"[{i}] {short(p['text'], 900)}" for i, p in enumerate(ex2, 1))),
                   a.temperature, f"ideas-corrob-run{run}").get("hypotheses", [])[:4]
        hyps = [h for h in hyps if str(h.get("status", "kept")).lower() not in ("known", "contradicted")]
        checked = [[] for _ in hyps]
        if cdb and hyps:
            fh = getattr(A, "fmt_hyps", None)
            for h in hyps:                                  # the fields kg_agentes.fmt_hyps may expect
                h.setdefault("rationale", h.get("mechanism", ""))
                h.setdefault("prediction", f"{h.get('outcome', '')} {h.get('direction', '')} {h.get('expected_magnitude', '')}")
            try:
                text = fh(hyps) if fh else fmt_list(hyps)
            except (KeyError, TypeError):
                text = fmt_list(hyps)
            claims = llm(a.model, extract.format(hypotheses=text), 0, "ideas-extract").get("claims", [])
            res = check_claims(cdb, claims)
            for c in res:
                try:
                    checked[int(c.get("h")) - 1].append(c)
                except (TypeError, ValueError, IndexError):
                    pass
        scores = llm(a.critic, CRITIC.format(hyps=fmt_list(hyps, True)), 0, "ideas-critic").get("scores", []) if hyps else []
        sc = {int(s.get("i", 0)): s for s in scores if str(s.get("i", "")).isdigit()}
        out = []
        for i, h in enumerate(hyps, 1):
            cs = checked[i - 1]
            v = Counter(c.get("verdict") if c.get("status") == "checked" else c.get("status") for c in cs)
            if v.get("contradicted"):
                continue                                   # the database already says otherwise
            if cs and all(c.get("status") == "checked" and c.get("verdict") == "supported" for c in cs):
                newness = "already supported in the database"
            elif any(c.get("status") == "checked" and c.get("verdict") == "no_data" for c in cs):
                newness = "untested: variables in the database, no study measured it"
            elif cs:
                newness = "outside the database: " + ", ".join(sorted({c.get('status') for c in cs}))
            else:
                newness = "not checked"
            s = sc.get(i, {})
            out.append(dict(qid=qid, question=q, run=run, kind="new", hypothesis=h.get("hypothesis", ""),
                            factor=h.get("intervention", ""), direction=h.get("direction", ""), outcome=h.get("outcome", ""),
                            substrate=h.get("substrate", ""), magnitude=h.get("expected_magnitude", ""),
                            mechanism=h.get("mechanism", ""), bmp_test=h.get("bmp_test", ""), why=h.get("why_new", ""),
                            corroboration=f"{h.get('status', '')}: {h.get('note', '')}", db_check=newness,
                            db_verdicts=dict(v), plausibility=s.get("plausibility"), novelty=s.get("novelty"),
                            testability=s.get("testability"), critic_reason=s.get("reason", ""), critic_model=a.critic,
                            evidence=short(" || ".join(c.get("details", "") for c in cs if c.get("details")), 300)))
        return out

    ideas, jobs = [], [(q, r) for q in qids for r in range(1, a.runs + 1)]
    with ThreadPoolExecutor(a.workers) as exe:
        futs = {exe.submit(task, *j): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                ideas += f.result()
            except RuntimeError as e:
                if "402" in str(e) or "401" in str(e):
                    sys.exit(f"stopped: {e}; top up and re-run, finished calls are cached")
                print(f"  {futs[f]}: {e}")
            if i % 10 == 0:
                print(f"  {i}/{len(jobs)}; calls {dict(llm.calls)}; cost so far {llm.cost:.3f} USD")
    for x in ideas:
        crit = mean([fnum(x["plausibility"]), fnum(x["novelty"]), fnum(x["testability"])]) or 0
        x["score"] = round(crit + (1.0 if x["db_check"].startswith("untested") else 0)
                           + (0.6 if x["db_check"].startswith("outside") else 0)
                           - (1.5 if x["db_check"].startswith("already") else 0), 2)
    # merge near-duplicates across runs, keep the best scored
    best = {}
    for x in ideas:
        k = (x["qid"], sig(x["factor"], x["direction"], x["outcome"], x["substrate"]))
        if k not in best or x["score"] > best[k]["score"]:
            best[k] = dict(x, n_runs=1 + (best[k]["n_runs"] if k in best else 0))
        else:
            best[k]["n_runs"] += 1
    out = sorted(best.values(), key=lambda x: -x["score"])
    with open(OUT / "nuevas.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]) if out else ["qid"], extrasaction="ignore")
        w.writeheader()
        for x in out:
            w.writerow({k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in x.items()})
    sl, per_q = [], Counter()
    for x in out:
        if per_q[x["qid"]] < 2 and not x["db_check"].startswith("already"):
            sl.append(x)
            per_q[x["qid"]] += 1
        if len(sl) >= a.n:
            break
    write_md(OUT / "nuevas.md", "New hypotheses generated for testing", sl, existing=False)
    final = sl[: a.n // 2]
    ex_f = OUT / "existentes.csv"
    if ex_f.exists():
        old = list(csv.DictReader(open(ex_f, encoding="utf-8")))
        oq = Counter()
        for x in old:
            if oq[x["qid"]] < 1 and len(final) < a.n:
                final.append(x)
                oq[x["qid"]] += 1
    write_md(OUT / "LISTA_FINAL.md", "Final list: new hypotheses first, then the best untested or contrarian "
                                      "hypotheses from the existing runs", final, existing=False)
    print(f"\n{len(ideas)} new hypotheses kept after corroboration and the database check -> {len(out)} distinct; "
          f"db check: {dict(Counter(x['db_check'].split(':')[0] for x in out))}")
    for i, x in enumerate(sl[:10], 1):
        print(f"  {i:2d}. {x['qid']} score {x['score']} [{x['db_check'].split(':')[0]}] {short(x['hypothesis'], 150)}")
    print(f"\ncalls {dict(llm.calls)}; cost {llm.cost:.3f} USD\nwritten: {OUT / 'nuevas.csv'}, {OUT / 'nuevas.md'}, "
          f"{OUT / 'LISTA_FINAL.md'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["existentes", "nuevas"])
    ap.add_argument("--n", type=int, default=20, help="length of the short list")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--questions-limit", type=int, default=0)
    ap.add_argument("--questions-file", default="")
    ap.add_argument("--model", default="google/gemini-2.5-flash")
    ap.add_argument("--critic", default="deepseek/deepseek-chat")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--md-dir", default=str(HOME / "schema-miner/anaerobic-digestion/papers-md"))
    ap.add_argument("--exclude", nargs="*", default=["heldout.txt", "corpus_exclude.txt"])
    ap.add_argument("--db", default="../agriwaste_derivadas_20260919.db")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--rank", choices=["mean", "novelty"], default="mean",
                    help="order of the short list: mean of the judges (default) or the judges' novelty alone")
    ap.add_argument("--dirs", nargs="*", default=None, help="run directories (default: agentes_v2 agentes_v3 agentes_v4)")
    a = ap.parse_args()
    if a.dirs:
        DIRS[:] = a.dirs
    random.seed(a.seed)
    if a.questions_file:
        global questions
        data = json.load(open(a.questions_file, encoding="utf-8"))
        qs = {str(q.get("id") or q.get("qid")): q.get("question") for q in data}
        questions = lambda: qs                              # noqa: E731
    existentes(a) if a.mode == "existentes" else nuevas(a)


if __name__ == "__main__":
    main()
