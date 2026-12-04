#!/usr/bin/env python3
"""Exploratory, post hoc (not in PROTOCOL_v2 or PROTOCOL_v3): does graph access widen what the hypotheses reach?

Analogue of the coverage criterion of the synthetic Delphi study (Bossler et al., 2026, Eur J Futures Res 14:38),
where graph-derived context raised subdomain recall but not ranking accuracy. Here accuracy is the agreement with
the data (already reported); this script measures coverage, from the claims already checked (no model calls).

Metrics, fixed before running (per question, over the same 15 hypotheses per configuration, then averaged):
  studies      distinct database studies used as evidence by the configuration's claims
  variables    distinct database variables reached (checked claims)
  factors      distinct factors named (lower case, spaces collapsed)
  testable     share of claims that the checker could map to the database (status = checked)
  rare         share of checked claims whose variable is rare: used by < --rare-share of all checked claims,
               pooled over every configuration (the analogue of isolated subdomains)
Contrasts (paired by question, 95 % percentile CI from --boot resamples of questions, Holm over the five metrics
within each contrast): graph_agent_full - agent_full_nograph, and the same with the llama_ prefix.

    python3 kg_cobertura.py
Writes <out>/coverage.json.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

METRICS = ["studies", "variables", "factors", "testable", "rare"]


def norm(s):
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def studies_of(details):
    # same parsing as kg_auditoria.study_keys
    return {p.split(": ", 1)[0].strip() for p in (details or "").split(" | ") if ": " in p}


def load(dirs):
    R, seen = [], set()
    for d in dirs:
        p = Path(d) / "claims.csv"
        if not p.exists():
            continue
        rows = list(csv.DictReader(open(p, encoding="utf-8")))
        new = {r["config"] for r in rows} - seen  # first directory that has a configuration wins
        R += [r for r in rows if r["config"] in new]
        seen |= new
    return R


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [None] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = round(run, 4)
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="*", default=["agentes_v5", "agentes_llama", "agentes_v4", "agentes_v3"])
    ap.add_argument("--rare-share", type=float, default=0.02)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--out", default="exploratorio")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    R = load(a.dirs)
    configs = sorted({r["config"] for r in R})
    qs = sorted({r["qid"] for r in R})
    checked = [r for r in R if r.get("status") == "checked" and r.get("variable")]
    vc = Counter(r["variable"] for r in checked)
    rare = {v for v, n in vc.items() if n < a.rare_share * len(checked)}
    print(f"claims {len(R)} ({len(checked)} checked); configurations {len(configs)}; questions {len(qs)}; "
          f"variables {len(vc)}, rare (< {100 * a.rare_share:.0f} % of checked claims) {len(rare)}")

    G = defaultdict(list)
    for r in R:
        G[(r["qid"], r["config"])].append(r)
    V = {m: np.full((len(qs), len(configs)), np.nan) for m in METRICS}
    for qi, q in enumerate(qs):
        for ci, c in enumerate(configs):
            rows = G.get((q, c))
            if not rows:
                continue
            ch = [r for r in rows if r.get("status") == "checked" and r.get("variable")]
            V["studies"][qi, ci] = len(set().union(*[studies_of(r.get("details")) for r in ch])) if ch else 0
            V["variables"][qi, ci] = len({r["variable"] for r in ch})
            V["factors"][qi, ci] = len({norm(r.get("factor")) for r in rows if norm(r.get("factor"))})
            V["testable"][qi, ci] = len(ch) / len(rows)
            V["rare"][qi, ci] = sum(r["variable"] in rare for r in ch) / len(ch) if ch else np.nan

    idx = rng.integers(0, len(qs), size=(a.boot, len(qs)))
    res = dict(note="exploratory, post hoc; not part of PROTOCOL_v2 or PROTOCOL_v3; no model calls",
               rare_share=a.rare_share, rare_variables=sorted(rare), seed=a.seed, configs={}, contrasts={})
    print(f"\nper configuration (mean per question; 15 hypotheses per question and configuration)")
    print(f"  {'configuration':26s} " + " ".join(f"{m:>9s}" for m in METRICS))
    for ci, c in enumerate(configs):
        row = {m: round(float(np.nanmean(V[m][:, ci])), 3) for m in METRICS}
        res["configs"][c] = row
        print(f"  {c:26s} " + " ".join(f"{row[m]:9.3f}" for m in METRICS))

    pairs = [("graph_agent_full", "agent_full_nograph"), ("llama_graph_agent_full", "llama_agent_full_nograph")]
    for g, n in pairs:
        if g not in configs or n not in configs:
            continue
        gi, ni = configs.index(g), configs.index(n)
        per, ps = {}, []
        for m in METRICS:
            d = V[m][:, gi] - V[m][:, ni]
            ok = ~np.isnan(d)
            dd = d[ok]
            pt = float(dd.mean())
            bs = np.nanmean(np.where(ok[idx], d[idx], np.nan), axis=1)
            p = min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0)))
            per[m] = dict(diff=round(pt, 3), ci95=[round(float(np.nanpercentile(bs, 2.5)), 3),
                                                   round(float(np.nanpercentile(bs, 97.5)), 3)],
                          p_boot=round(float(p), 4), questions=int(ok.sum()))
            ps.append(p)
        for m, h in zip(METRICS, holm(ps)):
            per[m]["p_holm"] = h
        res["contrasts"][f"{g} - {n}"] = per
        print(f"\n{g} - {n} (paired by question, 95 % CI, Holm over {len(METRICS)} metrics)")
        for m in METRICS:
            v = per[m]
            print(f"  {m:10s} {v['diff']:+8.3f}  ({v['ci95'][0]:+.3f} to {v['ci95'][1]:+.3f})  Holm p {v['p_holm']}")

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    json.dump(res, open(out / "coverage.json", "w", encoding="utf-8"), indent=1)
    print(f"\nwritten: {out}/coverage.json")


if __name__ == "__main__":
    main()
