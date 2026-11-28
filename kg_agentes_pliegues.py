#!/usr/bin/env python3
"""graph_check without circularity: feedback from one half of the studies, evaluation on the other half.

In kg_agentes.py the revision step of graph_check sees the verdicts of the same database it is then scored on,
so part of its gain is circular. Here the studies are split in two fixed halves (fold 0 and fold 1, by a hash of
the study key):
  - the revision sees only the verdicts computed on fold f;
  - the hypotheses before revision ("graph") and after revision ("graph_check") are both scored on fold 1 - f;
  - this is done for f = 0 and f = 1, for every question and run.
"graph" and "graph_check" are therefore compared on the same studies, which the revision never saw.
For reference, the revised hypotheses are also scored on fold f (the circular score, "graph_check_same_fold").

The "graph" hypotheses and their claim extraction are read from the cache of the kg_agentes.py run (same --out),
so only the revision and its extraction are new calls: questions x runs x 2 folds x 2 calls.

Usage (same folder and options as the kg_agentes.py run):
  python3 kg_agentes_pliegues.py --dry-run                # fold sizes and number of new calls
  python3 kg_agentes_pliegues.py --runs 5
Outputs in --out/pliegues/: claims.csv, summary.json
"""
import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kg_agentes import (EXTRACT, GEN, LLM, REVISE, Subgraph, check_claims, fmt_hyps, graph_context,  # noqa: E402
                        verdict_text)
from kg_checker import CheckDB  # noqa: E402

ARMS = ["graph", "graph_check", "graph_check_same_fold"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="preguntas.csv")
    ap.add_argument("--questions-limit", type=int, default=0)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--model", default="google/gemini-2.5-flash")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--graph", default="grafo_v1_fus")
    ap.add_argument("--db", default="../agriwaste_derivadas_20260919.db")
    ap.add_argument("--heldout", default="heldout.txt")
    ap.add_argument("--out", default="agentes_v1", help="the folder of the kg_agentes.py run (its cache is reused)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--allow-new-generation", action="store_true",
                    help="generate the graph hypotheses if they are not in the cache (normally they must be)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = Path(a.out) / "pliegues"; out.mkdir(parents=True, exist_ok=True)

    qs = list(csv.DictReader(open(a.questions, encoding="utf-8")))
    if a.questions_limit:
        qs = qs[:a.questions_limit]
    cdb = CheckDB(a.db, a.heldout)
    folds = [cdb.subset(f, a.seed) for f in (0, 1)]
    for f, v in enumerate(folds):
        print(f"fold {f}: {len(v.by_study)} studies, {sum(len(rs) for rs in v.by_study.values())} records")
    sub = Subgraph(a.graph)
    n_new = len(qs) * a.runs * 2 * 2
    print(f"{len(qs)} questions x {a.runs} runs x 2 folds: about {n_new} new model calls (revision + extraction)")

    import kg_construir as K
    llm = LLM(a.model, Path(a.out) / "cache", None if a.dry_run else K.api_key())

    # the graph generations must come from the cache of the main run
    missing = []
    for q in qs:
        ctx, use = graph_context(sub, q["question"])
        for run in range(1, a.runs + 1):
            if not llm.path(GEN.format(question=q["question"], context=ctx, use_context=use), a.temperature,
                            f"gen-graph-run{run}").exists():
                missing.append((q["id"], run))
    print(f"graph generations in the cache: {len(qs) * a.runs - len(missing)}/{len(qs) * a.runs}")
    if missing and not a.allow_new_generation:
        sys.exit(f"missing in the cache, e.g. {missing[:5]}: run in the same folder and with the same --out, --graph, "
                 f"--questions, --model and --temperature as kg_agentes.py (or add --allow-new-generation)")
    if a.dry_run:
        return

    def task(q, run, f):
        ctx, use = graph_context(sub, q["question"])
        hyps = llm(GEN.format(question=q["question"], context=ctx, use_context=use), a.temperature,
                   f"gen-graph-run{run}").get("hypotheses", [])[:3]
        claims = llm(EXTRACT.format(hypotheses=fmt_hyps(hyps)), 0, "extract").get("claims", [])
        feedback = check_claims(folds[f], claims)
        rev = llm(REVISE.format(question=q["question"], hypotheses=fmt_hyps(hyps), verdicts=verdict_text(feedback)),
                  a.temperature, f"revise-run{run}-fold{f}").get("hypotheses", [])[:3]
        rclaims = llm(EXTRACT.format(hypotheses=fmt_hyps(rev)), 0, "extract").get("claims", [])
        base = dict(qid=q["id"], run=run, fold_feedback=f)
        return dict(base, hypotheses=hyps, revised=rev, rows=(
            [dict(c, arm="graph", fold_eval=1 - f, **base) for c in check_claims(folds[1 - f], claims)] +
            [dict(c, arm="graph_check", fold_eval=1 - f, **base) for c in check_claims(folds[1 - f], rclaims)] +
            [dict(c, arm="graph_check_same_fold", fold_eval=f, **base) for c in check_claims(folds[f], rclaims)]))

    jobs = [(q, run, f) for q in qs for run in range(1, a.runs + 1) for f in (0, 1)]
    recs = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(task, *j): j for j in jobs}
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                recs.append(fu.result())
            except RuntimeError as e:
                if "402" in str(e):
                    sys.exit(f"stopped: {e}; re-run after topping up, finished calls are cached")
                print(f"  {futs[fu][0]['id']} run {futs[fu][1]} fold {futs[fu][2]}: {e}")
            if i % 20 == 0:
                print(f"  {i}/{len(jobs)}; calls {dict(llm.calls)}")
    recs.sort(key=lambda r: (r["qid"], r["run"], r["fold_feedback"]))
    with open(out / "hypotheses.jsonl", "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps({k: v for k, v in r.items() if k != "rows"}, ensure_ascii=False) + "\n")

    cols = ["qid", "run", "fold_feedback", "fold_eval", "arm", "h", "factor", "factor_kind", "direction", "outcome",
            "substrate", "conditions", "shape", "status", "level", "variable", "test", "verdict", "n_studies",
            "votes_for", "votes_against", "details"]
    rows = [r2 for r in recs for r2 in r["rows"]]
    with open(out / "claims.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", restval=""); w.writeheader(); w.writerows(rows)

    # ------------------------------------------------------------ summary with paired intervals (resampling questions)
    def counts(rs):
        chk = [r for r in rs if r["status"] == "checked"]
        sup = sum(r["verdict"] == "supported" for r in chk); con = sum(r["verdict"] == "contradicted" for r in chk)
        wd = sum(r["verdict"] != "no_data" for r in chk)
        return dict(n=len(rs), checked=len(chk), with_data=wd, supported=sup, contradicted=con)

    def metrics(c):
        return dict(supported_of_decided=c["supported"] / (c["supported"] + c["contradicted"])
                    if c["supported"] + c["contradicted"] else None,
                    contradicted_of_with_data=c["contradicted"] / c["with_data"] if c["with_data"] else None,
                    with_data_share=c["with_data"] / c["n"] if c["n"] else None)

    by_q = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_q[r["qid"]][r["arm"]].append(r)
    keys = sorted(by_q)

    def pooled(sample_keys, arm):
        c = defaultdict(int)
        for k in sample_keys:
            for kk, v in counts(by_q[k][arm]).items():
                c[kk] += v
        return metrics(c)

    rng = random.Random(a.seed)
    boots = [[rng.choice(keys) for _ in keys] for _ in range(2000)]

    def ci(fn):
        vals = sorted(x for x in (fn(b) for b in boots) if x is not None)
        return [round(vals[int(.025 * len(vals))], 3), round(vals[int(.975 * len(vals)) - 1], 3)] if vals else None

    summary = {"questions": len(qs), "runs": a.runs, "model": a.model, "seed": a.seed,
               "folds": {f: dict(studies=len(v.by_study)) for f, v in enumerate(folds)},
               "calls": dict(llm.calls), "usage": dict(llm.usage), "by_arm": {}, "paired": {}}
    for arm in ARMS:
        c = defaultdict(int)
        for k in keys:
            for kk, v in counts(by_q[k][arm]).items():
                c[kk] += v
        m = metrics(c)
        summary["by_arm"][arm] = dict(c, **{k: round(v, 3) if v is not None else None for k, v in m.items()},
                                      supported_of_decided_ci95=ci(lambda b: pooled(b, arm)["supported_of_decided"]))
    for a1, a0 in [("graph_check", "graph"), ("graph_check_same_fold", "graph_check")]:
        d = {}
        for met in ("supported_of_decided", "contradicted_of_with_data", "with_data_share"):
            def diff(b, met=met):
                x, y = pooled(b, a1)[met], pooled(b, a0)[met]
                return None if x is None or y is None else x - y
            d[met] = dict(diff=round(diff(keys), 3) if diff(keys) is not None else None, ci95=ci(diff))
        summary["paired"][f"{a1} - {a0}"] = d
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nwritten: {out}/claims.csv, hypotheses.jsonl, summary.json")


if __name__ == "__main__":
    main()
