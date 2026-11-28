#!/usr/bin/env python3
"""Blind judging of the generated hypotheses by LLM judges through the API (RQ3).

Each hypothesis is judged on its own, without the configuration that produced it, by one or more judge models
(by default two, of other families than the generator, Gemini): plausibility, novelty, specificity, relevance
(1-5) and whether it could guide the design of an experiment (yes/no). Temperature 0; every call is cached.

Sets:
  --set todas    all hypotheses of the configurations in --configs from hypotheses.jsonl (default; 900 for
                 llm, rag, graph: 20 questions x 5 runs x 3 hypotheses)
  --set muestra  the 60 items of hipotesis_ciegas.csv / hipotesis_ciegas_clave.csv
graph_check is left out by default: its revised texts mention the database and studies, which tells the judge
where they come from.

Analysis: mean per configuration; paired differences between configurations with 95 % intervals (bootstrap by
question, on the per-question means); agreement between judges (Spearman and share within 1 point).

Usage:
  python3 kg_juez.py --dry-run          # checks the judge models on OpenRouter and estimates the cost
  python3 kg_juez.py
Outputs in agentes_v1/juez/: scores.csv, summary.json
"""
import argparse
import csv
import json
import random
import statistics
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kg_agentes import LLM  # noqa: E402

CRITERIA = ["plausibility", "novelty", "specificity", "relevance"]

JUDGE = """You are an expert reviewer in anaerobic digestion and biogas production. Rate the hypothesis below,
proposed as an answer to a design question. Rate each criterion independently, on its own merits.

Design question: {question}

Hypothesis: {hypothesis}

Rationale given: {rationale}

Criteria:
- plausibility (1-5): consistency with established anaerobic digestion science. 1 = contradicts well-established
  knowledge; 3 = uncertain or partly right; 5 = very likely correct.
- novelty (1-5): 1 = textbook knowledge; 3 = known but not obvious; 5 = non-obvious, goes beyond common knowledge.
- specificity (1-5): states testable conditions (substrate, treatment or factor, dose or level, temperature, time)
  and an expected direction and magnitude. 1 = vague; 3 = direction and some conditions; 5 = fully specified and
  testable in a BMP or reactor experiment.
- relevance (1-5): answers the design question asked. 1 = off-topic; 5 = answers it directly.
- useful (yes/no): could directly guide the design of an experiment.

Return only a JSON object:
{{"plausibility": 1-5, "novelty": 1-5, "specificity": 1-5, "relevance": 1-5, "useful": "yes" or "no",
"reason": "one short sentence"}}"""


def load_items(a):
    qs = {r["id"]: r for r in csv.DictReader(open(a.questions, encoding="utf-8"))}
    items = []
    if a.set == "muestra":
        text = {r["item"]: r for r in csv.DictReader(open(a.sample, encoding="utf-8-sig"))}
        for k in csv.DictReader(open(a.sample_key, encoding="utf-8")):
            t = text[k["item"]]
            items.append(dict(id=f"S{int(k['item']):03d}", qid=k["qid"], config=k["config"], run=int(k["run"]),
                              question=qs[k["qid"]]["question"], hypothesis=t["hipotesis"],
                              rationale=t["justificacion"]))
    else:
        for line in open(Path(a.out) / "hypotheses.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["config"] not in a.configs:
                continue
            for i, h in enumerate(r["hypotheses"], 1):
                items.append(dict(id=f"{r['qid']}-{r['config']}-r{r['run']}-h{i}", qid=r["qid"], config=r["config"],
                                  run=r["run"], question=qs[r["qid"]]["question"],
                                  hypothesis=h.get("hypothesis", ""), rationale=h.get("rationale", "")))
    return items


def check_models(models, n_items):
    import requests
    try:
        data = requests.get("https://openrouter.ai/api/v1/models", timeout=60).json()["data"]
    except Exception as e:
        print(f"could not read the OpenRouter model list ({e}); cost not estimated")
        return True
    by_id = {m["id"]: m for m in data}
    ok = True
    total = 0.0
    for m in models:
        if m not in by_id:
            ok = False
            close = [i for i in by_id if m.split("/")[-1].split("-")[0] in i][:8]
            print(f"  {m}: NOT FOUND on OpenRouter; similar: {close}")
            continue
        p = by_id[m].get("pricing", {})
        cost = n_items * (650 * float(p.get("prompt", 0)) + 120 * float(p.get("completion", 0)))
        total += cost
        print(f"  {m}: ok; about {cost:.3f} $ for {n_items} items")
    print(f"estimated total: about {total:.2f} $ (cached calls are free)")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", nargs="+", default=["openai/gpt-4o-mini", "meta-llama/llama-3.3-70b-instruct"])
    ap.add_argument("--set", choices=["todas", "muestra"], default="todas")
    ap.add_argument("--configs", nargs="+", default=["llm", "rag", "graph"])
    ap.add_argument("--questions", default="preguntas.csv")
    ap.add_argument("--out", default="agentes_v1")
    ap.add_argument("--sample", default="agentes_v1/hipotesis_ciegas.csv")
    ap.add_argument("--sample-key", default="agentes_v1/hipotesis_ciegas_clave.csv")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = Path(a.out) / "juez"; out.mkdir(parents=True, exist_ok=True)

    items = load_items(a)
    print(f"{len(items)} hypotheses ({a.set}); configs: "
          f"{dict((c, sum(i['config'] == c for i in items)) for c in sorted({i['config'] for i in items}))}; "
          f"judges: {a.judges}")
    if a.dry_run:
        check_models(a.judges, len(items))
        return

    import os
    key = os.environ.get("SAIA_API_KEY") or sys.exit("no SAIA_API_KEY: run the read -s line first")
    llms = {m: LLM(m, Path(a.out) / "cache", key) for m in a.judges}

    def judge(it, m):
        r = llms[m](JUDGE.format(question=it["question"], hypothesis=it["hypothesis"], rationale=it["rationale"]),
                    0, "judge-v1", max_tokens=400)
        row = dict(id=it["id"], qid=it["qid"], config=it["config"], run=it["run"], judge=m)
        for c in CRITERIA:
            try:
                row[c] = min(5, max(1, int(r.get(c))))
            except (TypeError, ValueError):
                row[c] = ""
        row["useful"] = 1 if str(r.get("useful", "")).strip().lower().startswith("y") else 0
        row["reason"] = str(r.get("reason", ""))[:300]
        return row

    rows = []
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(judge, it, m): (it["id"], m) for it in items for m in a.judges}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rows.append(f.result())
            except Exception as e:  # noqa: BLE001  (one failed item must not stop the others)
                if "402" in str(e):
                    sys.exit(f"stopped: {e}; re-run after topping up, finished calls are cached")
                print(f"  {futs[f]}: {type(e).__name__}: {str(e)[:200]}")
            if i % 100 == 0:
                print(f"  {i}/{len(futs)}; " + "; ".join(f"{m}: {dict(l.calls)}" for m, l in llms.items()))
    rows.sort(key=lambda r: (r["id"], r["judge"]))
    cols = ["id", "qid", "config", "run", "judge"] + CRITERIA + ["useful", "reason"]
    with open(out / "scores.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)

    # ------------------------------------------------------------ analysis
    metrics = CRITERIA + ["useful"]
    judges = a.judges + (["mean_of_judges"] if len(a.judges) > 1 else [])
    per_item = defaultdict(dict)                       # (id) -> judge -> row
    for r in rows:
        per_item[r["id"]][r["judge"]] = r
    table = []                                         # rows (qid, config, judge, metric values)
    for iid, by_j in per_item.items():
        any_r = next(iter(by_j.values()))
        for j in a.judges:
            if j in by_j:
                table.append(dict(qid=any_r["qid"], config=any_r["config"], judge=j,
                                  **{m: by_j[j][m] for m in metrics if by_j[j][m] != ""}))
        if len(a.judges) > 1 and all(j in by_j for j in a.judges):
            mean = {}
            for m in metrics:
                vals = [by_j[j][m] for j in a.judges if by_j[j][m] != ""]
                if vals:
                    mean[m] = sum(vals) / len(vals)
            table.append(dict(qid=any_r["qid"], config=any_r["config"], judge="mean_of_judges", **mean))

    def q_means(j, cfg, m):
        acc = defaultdict(list)
        for t in table:
            if t["judge"] == j and t["config"] == cfg and m in t:
                acc[t["qid"]].append(t[m])
        return {q: sum(v) / len(v) for q, v in acc.items()}

    rng = random.Random(a.seed)
    summary = {"set": a.set, "items": len(items), "judges": a.judges, "calls": {m: dict(l.calls) for m, l in llms.items()},
               "usage": {m: dict(l.usage) for m, l in llms.items()}, "by_config": {}, "paired": {}, "agreement": {}}
    cfgs = [c for c in a.configs if any(i["config"] == c for i in items)]
    for j in judges:
        summary["by_config"][j] = {c: {m: round(statistics.mean(q_means(j, c, m).values()), 3)
                                       for m in metrics if q_means(j, c, m)} for c in cfgs}
        summary["paired"][j] = {}
        pairs = [(x, y) for i, x in enumerate(cfgs) for y in cfgs[i + 1:]]
        for x, y in pairs:
            d = {}
            for m in metrics:
                qx, qy = q_means(j, x, m), q_means(j, y, m)
                qs = sorted(set(qx) & set(qy))
                if len(qs) < 3:
                    continue
                diffs = [qx[q] - qy[q] for q in qs]
                bs = sorted(statistics.mean(rng.choice(diffs) for _ in diffs) for _ in range(2000))
                d[m] = dict(diff=round(statistics.mean(diffs), 3), ci95=[round(bs[50], 3), round(bs[1949], 3)],
                            questions=len(qs))
            summary["paired"][j][f"{x} - {y}"] = d
    if len(a.judges) > 1:
        from itertools import combinations
        for j1, j2 in combinations(a.judges, 2):
            ag = {}
            for m in metrics:
                xs, ys = [], []
                for by_j in per_item.values():
                    if j1 in by_j and j2 in by_j and by_j[j1][m] != "" and by_j[j2][m] != "":
                        xs.append(by_j[j1][m]); ys.append(by_j[j2][m])
                if len(xs) > 5:
                    def rank(v):
                        s = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
                        while i < len(s):
                            k = i
                            while k + 1 < len(s) and v[s[k + 1]] == v[s[i]]:
                                k += 1
                            for t in range(i, k + 1):
                                r[s[t]] = (i + k) / 2
                            i = k + 1
                        return r
                    rx, ry = rank(xs), rank(ys)
                    mx, my = statistics.mean(rx), statistics.mean(ry)
                    num = sum((p - mx) * (q - my) for p, q in zip(rx, ry))
                    den = (sum((p - mx) ** 2 for p in rx) * sum((q - my) ** 2 for q in ry)) ** .5
                    ag[m] = dict(spearman=round(num / den, 3) if den else None, n=len(xs),
                                 within_1=round(sum(abs(p - q) <= 1 for p, q in zip(xs, ys)) / len(xs), 3),
                                 exact=round(sum(p == q for p, q in zip(xs, ys)) / len(xs), 3))
            summary["agreement"][f"{j1} vs {j2}"] = ag
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("by_config", "paired", "agreement")}, indent=2))
    print(f"\nwritten: {out}/scores.csv, summary.json")


if __name__ == "__main__":
    main()
