#!/usr/bin/env python3
"""Exploratory, post hoc (not in PROTOCOL_v2 or PROTOCOL_v3): our results in the format of the GraphAgents ablation.

GraphAgents (Stewart et al., 2026) scores one output per configuration, for one design question, with one LLM judge,
and reports the scores as a table and a spider chart. This script puts our hypotheses in that format in two ways,
using only the judge scores we already have (no model calls):

  A. Full version of their table: per configuration, the mean of the judges for each criterion with a 95 % interval
     from a bootstrap over the questions, next to the agreement with the measured data from the confirmatory
     analyses (protocolo/summary.json and protocolo_v3/summary_v3.json, primary level set).
  B. Their design, repeated: draw one question, one judge and one hypothesis per configuration, as in a single
     ablation run, and record which configuration wins. Repeated --draws times, this gives the probability that a
     single run of their design ranks the full graph agent first, or above each other configuration.

Score of a hypothesis = mean of plausibility, novelty, specificity and relevance (1-5) for that judge.

    python3 kg_formato_graphagents.py
Writes <out>/graphagents_format.json and <out>/graphagents_format_table.csv.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CRIT = ["plausibility", "novelty", "specificity", "relevance"]


def load_scores(files):
    """rows -> per hypothesis: qid, config, judge -> {crit: value}"""
    H = {}
    for f in files:
        p = Path(f)
        if not p.exists():
            print(f"  (missing {f}, skipped)")
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            h = H.setdefault(r["id"], dict(qid=r["qid"], config=r["config"], judges={}))
            v = {}
            for m in CRIT:
                try:
                    v[m] = float(r[m])
                except (ValueError, TypeError, KeyError):
                    pass
            if len(v) == len(CRIT):
                h["judges"][r["judge"]] = v
    judges = sorted({j for h in H.values() for j in h["judges"]})
    H = {k: h for k, h in H.items() if len(h["judges"]) == len(judges)}
    return H, judges


def load_agree(files):
    ag = {}
    for f in files:
        p = Path(f)
        if not p.exists():
            continue
        js = json.load(open(p, encoding="utf-8"))
        ls = (js.get("level_sets") or {}).get("primary_direct_indirect") or {}
        for c, v in (ls.get("configs") or {}).items():
            if v and v.get("agree") is not None and c not in ag:  # first file wins (v2 for Gemini)
                ag[c] = dict(agree=round(100 * float(v["agree"]), 1),
                             ci=[round(100 * float(x), 1) for x in (v.get("agree_ci95") or [np.nan, np.nan])],
                             units=v.get("units_decided"))
    return ag


def table_a(H, judges, configs, qs, boot, rng):
    # per question x config: mean over its hypotheses of the judge mean
    M = {m: defaultdict(list) for m in CRIT + ["overall"]}
    for h in H.values():
        vals = {m: np.mean([h["judges"][j][m] for j in judges]) for m in CRIT}
        vals["overall"] = np.mean(list(vals.values()))
        for m, x in vals.items():
            M[m][(h["qid"], h["config"])].append(x)
    Q = {m: np.array([[np.mean(M[m][(q, c)]) if M[m].get((q, c)) else np.nan for c in configs] for q in qs])
         for m in M}
    idx = rng.integers(0, len(qs), size=(boot, len(qs)))
    out = {}
    for ci, c in enumerate(configs):
        row = dict(hypotheses=sum(1 for h in H.values() if h["config"] == c))
        for m in M:
            col = Q[m][:, ci]
            pt = np.nanmean(col)
            bs = np.nanmean(col[idx], axis=1)
            row[m] = round(float(pt), 2)
            row[m + "_ci"] = [round(float(np.nanpercentile(bs, 2.5)), 2), round(float(np.nanpercentile(bs, 97.5)), 2)]
        out[c] = row
    return out


def table_b(H, judges, group, full, draws, rng):
    """single-run lottery within one group of configurations (same generator)"""
    by = defaultdict(list)  # (qid, config) -> list of {judge: score}
    for h in H.values():
        if h["config"] in group:
            by[(h["qid"], h["config"])].append({j: np.mean([h["judges"][j][m] for m in CRIT]) for j in judges})
    qs = sorted({q for q, c in by if all((q, g) in by for g in group)})
    if not qs or full not in group:
        return None
    first = 0.0
    pair = {c: dict(win=0, tie=0, lose=0) for c in group if c != full}
    for _ in range(draws):
        q = qs[rng.integers(len(qs))]
        j = judges[rng.integers(len(judges))]
        s = {c: by[(q, c)][rng.integers(len(by[(q, c)]))][j] for c in group}
        top = max(s.values())
        winners = [c for c in group if s[c] == top]
        if full in winners:
            first += 1 / len(winners)
        for c in pair:
            k = "win" if s[full] > s[c] else "lose" if s[full] < s[c] else "tie"
            pair[c][k] += 1
    res = dict(questions=len(qs), draws=draws, configs=list(group),
               full_ranked_first=round(first / draws, 3), chance_first=round(1 / len(group), 3), versus={})
    for c, d in pair.items():
        res["versus"][c] = {k: round(v / draws, 3) for k, v in d.items()}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="*", default=["agentes_v5/juez/scores.csv", "agentes_llama/juez/scores.csv"])
    ap.add_argument("--protocol", nargs="*", default=["protocolo/summary.json", "protocolo_v3/summary_v3.json"])
    ap.add_argument("--full", default="graph_agent_full")
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--out", default="exploratorio")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    H, judges = load_scores(a.scores)
    configs = sorted({h["config"] for h in H.values()})
    qs = sorted({h["qid"] for h in H.values()})
    agree = load_agree(a.protocol)
    print(f"judges {judges}; hypotheses scored by every judge {len(H)}; questions {len(qs)}; configs {len(configs)}")

    A = table_a(H, judges, configs, qs, a.boot, rng)
    order = sorted(configs, key=lambda c: -A[c]["overall"])
    print("\nA. GraphAgents-style table, all hypotheses (mean of judges, 1-5; 95 % CI over questions) "
          "and agreement with the data (%)")
    print(f"  {'configuration':26s} {'n':>5s} " + " ".join(f"{m[:6]:>6s}" for m in CRIT) +
          f" {'overall':>7s} {'95% CI':>12s} | {'data':>5s} {'95% CI':>13s}")
    for c in order:
        r, g = A[c], agree.get(c)
        d = f"{g['agree']:5.1f} ({g['ci'][0]:.1f}-{g['ci'][1]:.1f})" if g else "    -"
        print(f"  {c:26s} {r['hypotheses']:5d} " + " ".join(f"{r[m]:6.2f}" for m in CRIT) +
              f" {r['overall']:7.2f} ({r['overall_ci'][0]:.2f}-{r['overall_ci'][1]:.2f}) | {d}")
        if g:
            A[c]["data_agree"], A[c]["data_agree_ci"], A[c]["data_units"] = g["agree"], g["ci"], g["units"]

    groups = {"gemini": [c for c in configs if not c.startswith("llama_")],
              "llama": [c for c in configs if c.startswith("llama_")]}
    B = {}
    print(f"\nB. Their design repeated: one question, one judge, one hypothesis per configuration ({a.draws} draws)")
    for name, g in groups.items():
        full = a.full if name == "gemini" else "llama_" + a.full
        r = table_b(H, judges, g, full, a.draws, rng)
        if not r:
            continue
        B[name] = r
        print(f"  {name}: {full} ranked first in {100 * r['full_ranked_first']:.1f} % of single runs "
              f"(chance {100 * r['chance_first']:.1f} %, {len(g)} configurations, {r['questions']} questions)")
        for c, d in sorted(r["versus"].items(), key=lambda kv: -kv[1]["win"]):
            print(f"    vs {c:26s} wins {100 * d['win']:5.1f} %  ties {100 * d['tie']:5.1f} %  "
                  f"loses {100 * d['lose']:5.1f} %")

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    res = dict(note="exploratory, post hoc; not part of PROTOCOL_v2 or PROTOCOL_v3; judge scores only, no model calls",
               judges=judges, criteria=CRIT, seed=a.seed, table_a=A, single_run_design=B)
    json.dump(res, open(out / "graphagents_format.json", "w", encoding="utf-8"), indent=1)
    with open(out / "graphagents_format_table.csv", "w", newline="", encoding="utf-8") as fh:
        f = ["config", "hypotheses"] + CRIT + ["overall", "overall_ci_low", "overall_ci_high",
                                               "data_agree", "data_ci_low", "data_ci_high"]
        w = csv.DictWriter(fh, fieldnames=f)
        w.writeheader()
        for c in order:
            r = A[c]
            w.writerow(dict(config=c, hypotheses=r["hypotheses"], **{m: r[m] for m in CRIT}, overall=r["overall"],
                            overall_ci_low=r["overall_ci"][0], overall_ci_high=r["overall_ci"][1],
                            data_agree=r.get("data_agree", ""),
                            data_ci_low=(r.get("data_agree_ci") or ["", ""])[0],
                            data_ci_high=(r.get("data_agree_ci") or ["", ""])[1]))
    print(f"\nwritten: {out}/graphagents_format.json, {out}/graphagents_format_table.csv")


if __name__ == "__main__":
    main()
