#!/usr/bin/env python3
"""Experiment II, case studies: three hypotheses of graph_agent_full chosen by a rule fixed before looking at them.

Rule (CASE_STUDIES.md, committed before --select is run):
  Pool: the hypotheses of graph_agent_full (primary arm of protocol v2) in agentes_v5/hypotheses.jsonl; a hypothesis
  is identified as {qid}-{config}-r{run}-h{i} (i = 1, 2, 3), as in kg_novedad.py; its claims are the rows of
  agentes_v5/claims.csv with the same qid, config, run and h.
  - supported:     >= 1 claim with verdict "supported" and n_studies >= 2, and no claim "contradicted";
  - contradicted:  >= 1 claim with verdict "contradicted" and n_studies >= 2, and no claim "supported"
                   (if none qualifies, n_studies >= 1);
  - no_data:       >= 1 extracted claim, none with a verdict other than "no_data" (the database cannot judge it), and
                   at least one concept pair confirmed in 2025-26 (novedad/hypotheses.csv, has_confirmed = 1)
                   (if none qualifies, without the confirmed-pair condition).
  Order: contradicted, supported, no_data; within a category the hypothesis with the lowest
  sha1("20261201-cases:" + id) whose question is not already used.
For each case the report gives: question; final hypothesis and rationale; the engineer's draft; keywords, matched
graph nodes and the graph paths shown to the engineer; every claim with its verdict, level and the database evidence;
the concept pairs and their category (known / confirmed / open / new concept); the judges' mean scores; and, for
contrast, the hypotheses of agent_full_nograph for the same question and run with their verdicts.

Usage:
  python3 kg_casos.py --dry-run     # pool sizes per category only (no hypothesis is shown)
  python3 kg_casos.py --select      # writes casos/casos.md and casos/casos.json
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

SEED = "20261201-cases:"
CFG, CONTROL = "graph_agent_full", "agent_full_nograph"
ORDER = ["contradicted", "supported", "no_data"]
PATHS_HEADER = "Paths in the knowledge graphs"


def hid(qid, cfg, run, i):
    return f"{qid}-{cfg}-r{run}-h{i}"


def load(a):
    qs = {r["id"]: r["question"] for r in csv.DictReader(open(a.questions, encoding="utf-8"))}
    recs = [json.loads(l) for l in open(Path(a.base) / "hypotheses.jsonl", encoding="utf-8")]
    recs = {(r["qid"], r["config"], int(r["run"])): r for r in recs if r["config"] in (CFG, CONTROL)}
    claims = defaultdict(list)
    for c in csv.DictReader(open(Path(a.base) / "claims.csv", encoding="utf-8")):
        if c["config"] in (CFG, CONTROL):
            claims[(c["qid"], c["config"], int(c["run"]), str(c["h"]).strip())].append(c)
    nov = {}
    if Path(a.novelty, "hypotheses.csv").exists():
        nov = {r["id"]: r for r in csv.DictReader(open(Path(a.novelty) / "hypotheses.csv", encoding="utf-8"))}
    pairs = defaultdict(list)
    if Path(a.novelty, "pairs.csv").exists():
        for p in csv.DictReader(open(Path(a.novelty) / "pairs.csv", encoding="utf-8")):
            if p["config"] == CFG:
                pairs[p["id"]].append(p)
    judges = defaultdict(lambda: defaultdict(list))
    if Path(a.judges).exists():
        skip = {"id", "qid", "config", "run", "judge", "h"}
        for r in csv.DictReader(open(a.judges, encoding="utf-8")):
            for k, v in r.items():
                if k not in skip:
                    try:
                        judges[r["id"]][k].append(float(v))
                    except (TypeError, ValueError):
                        pass
    return qs, recs, claims, nov, pairs, judges


def n_studies(c):
    try:
        return int(float(c.get("n_studies") or 0))
    except ValueError:
        return 0


def categorize(cl, nov_row, relaxed=False):
    v = [c["verdict"] for c in cl if c["status"] == "checked"]
    sup2 = any(c["status"] == "checked" and c["verdict"] == "supported" and n_studies(c) >= 2 for c in cl)
    con_n = 1 if relaxed else 2
    con = any(c["status"] == "checked" and c["verdict"] == "contradicted" and n_studies(c) >= con_n for c in cl)
    out = set()
    if sup2 and "contradicted" not in v:
        out.add("supported")
    if con and "supported" not in v:
        out.add("contradicted")
    if cl and all(x in ("no_data", "") for x in v) and \
            (relaxed or (nov_row and str(nov_row.get("has_confirmed")) in ("1", "1.0", "True"))):
        out.add("no_data")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="agentes_v5")
    ap.add_argument("--questions", default="preguntas.csv")
    ap.add_argument("--novelty", default="novedad")
    ap.add_argument("--judges", default="agentes_v5/juez/scores.csv")
    ap.add_argument("--out", default="casos")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--select", action="store_true")
    a = ap.parse_args()
    qs, recs, claims, nov, pairs, judges = load(a)

    hyps = []
    for (qid, cfg, run), r in sorted(recs.items()):
        if cfg != CFG:
            continue
        for i, h in enumerate(r.get("hypotheses") or [], 1):
            k = hid(qid, cfg, run, i)
            cl = claims.get((qid, cfg, run, str(i)), [])
            hyps.append(dict(id=k, qid=qid, run=run, i=i, h=h, claims=cl, strict=categorize(cl, nov.get(k)),
                             relaxed=categorize(cl, nov.get(k), relaxed=True)))
    pool = {c: [x for x in hyps if c in x["strict"]] for c in ORDER}
    pool_relaxed = {c: [x for x in hyps if c in x["relaxed"]] for c in ORDER}
    print(f"{CFG}: {len(hyps)} hypotheses, {sum(1 for x in hyps if x['claims'])} with claims; "
          f"novelty rows found: {sum(1 for x in hyps if x['id'] in nov)}; judged: {sum(1 for x in hyps if x['id'] in judges)}")
    for c in ORDER:
        print(f"  {c:13s} pool {len(pool[c]):3d} hypotheses ({len({x['qid'] for x in pool[c]})} questions); "
              f"fallback pool {len(pool_relaxed[c])}")
    if a.dry_run:
        return

    used, chosen = set(), []
    for c in ORDER:
        rule = "strict"
        cand = [x for x in pool[c] if x["qid"] not in used]
        if not cand:
            rule = "fallback"
            cand = [x for x in pool_relaxed[c] if x["qid"] not in used]
        if not cand:
            print(f"  no hypothesis for {c}"); continue
        x = min(cand, key=lambda x: hashlib.sha1((SEED + x["id"]).encode()).hexdigest())
        used.add(x["qid"]); chosen.append((c, rule, x))

    out = Path(a.out); out.mkdir(exist_ok=True)
    md, js = ["# Experiment II, case studies (graph_agent_full; rule in CASE_STUDIES.md)\n"], []
    for c, rule, x in chosen:
        r = recs[(x["qid"], CFG, x["run"])]; ag = r.get("agent") or {}
        draft = (ag.get("draft") or [])[x["i"] - 1] if len(ag.get("draft") or []) >= x["i"] else {}
        ctx = ag.get("context") or ""
        paths = ctx[ctx.find(PATHS_HEADER):] if PATHS_HEADER in ctx else "(no paths shown)"
        ctrl = recs.get((x["qid"], CONTROL, x["run"]), {})
        ctrl_rows = []
        for j, h2 in enumerate(ctrl.get("hypotheses") or [], 1):
            v = Counter(cc["verdict"] or cc["status"] for cc in claims.get((x["qid"], CONTROL, x["run"], str(j)), []))
            ctrl_rows.append(dict(hypothesis=h2.get("hypothesis", ""), verdicts=dict(v)))
        jm = {k: round(sum(v) / len(v), 2) for k, v in judges.get(x["id"], {}).items() if v}
        md.append(f"## {c.replace('_', ' ')} ({rule} rule): {x['id']}\n")
        md.append(f"**Question {x['qid']}.** {qs.get(x['qid'], '')}\n")
        md.append(f"**Hypothesis.** {x['h'].get('hypothesis', '')}\n\n**Rationale.** {x['h'].get('rationale', '')}\n")
        if draft:
            md.append(f"**Engineer's draft (before the corroborator).** {draft.get('hypothesis', '')}\n")
        md.append(f"**Keywords** {ag.get('keywords')}; **metrics** {ag.get('metrics')}; "
                  f"**matched nodes** {json.dumps(ag.get('matched', {}), ensure_ascii=False)}\n")
        md.append("**Graph paths shown to the engineer**\n\n```\n" + paths.strip()[:3000] + "\n```\n")
        md.append("**Claims checked against the curated database**\n")
        md.append("| factor | direction | outcome | substrate | status | level | verdict | studies | evidence |\n|---|---|---|---|---|---|---|---|---|")
        for cc in x["claims"]:
            md.append("| " + " | ".join(re.sub(r"\s+", " ", str(cc.get(k, "") or "")).replace("|", "/")[:200]
                                         for k in ("factor", "direction", "outcome", "substrate", "status", "level",
                                                   "verdict", "n_studies", "details")) + " |")
        md.append("")
        if pairs.get(x["id"]):
            md.append("**Concept pairs (Experiment III.5)**: " + "; ".join(
                f"{p['a']} + {p['b']}: {p['category']}" + (f" ({p['first_year']})" if p.get("first_year") else "")
                for p in pairs[x["id"]]) + "\n")
        if jm:
            md.append(f"**Judges (mean)**: {json.dumps(jm)}\n")
        md.append(f"**Same question and run without the graph ({CONTROL})**\n")
        for j, cr in enumerate(ctrl_rows, 1):
            md.append(f"{j}. {cr['hypothesis']} — verdicts {cr['verdicts']}")
        md.append("\n")
        js.append(dict(category=c, rule=rule, id=x["id"], question=qs.get(x["qid"]), hypothesis=x["h"], draft=draft,
                       claims=x["claims"], pairs=pairs.get(x["id"], []), judges=jm, control=ctrl_rows,
                       agent={k: ag.get(k) for k in ("keywords", "metrics", "matched", "n_paths_shown")}))
    (out / "casos.md").write_text("\n".join(md), encoding="utf-8")
    (out / "casos.json").write_text(json.dumps(js, indent=1, ensure_ascii=False), encoding="utf-8")
    print("chosen: " + "; ".join(f"{c} ({rule}) {x['id']}" for c, rule, x in chosen))
    print(f"written: {out}/casos.md, casos.json")


if __name__ == "__main__":
    main()
