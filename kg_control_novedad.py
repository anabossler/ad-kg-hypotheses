#!/usr/bin/env python3
"""Matched external control for the novelty of the hypotheses (Experiment III), and novelty rates with explicit
denominators. Exploratory, post hoc; no model calls.

Question: do the concept pairs proposed by the hypotheses (not yet linked in the literature up to --cut) appear in
the following years more often than literature pairs with the same structural position in the --cut graph?

  1. Rebuild the concept co-occurrence graph up to --cut from conceptos/concepts.jsonl (same key normalisation and
     synonyms as kg_novedad.py), and the set of pairs first linked in --test-years.
  2. Check the rebuild against novedad/pairs.csv: the share of hypothesis pairs whose category (open / confirmed)
     is reproduced. If it is low, the rebuild differs from kg_enlaces.py (try --drop-generic or --drop-reviews).
  3. Strata: Adamic-Adar deciles of the hypotheses' own not-yet-linked pairs x tertiles of the smaller degree, plus
     one stratum for pairs with no common neighbour. Control pairs are drawn from the whole --cut graph by random
     walks of length two (and uniform pairs for the no-common-neighbour stratum), and kept per stratum.
  4. Expected rate of each hypothesis pair = rate of the control pairs in its stratum. Observed - expected and
     observed / expected, by configuration and for graph vs no-graph configurations, with 95 % CI from a bootstrap
     over questions. Three denominators are reported: pair instances (a pair proposed twice counts twice), unique
     pairs per configuration, and hypotheses (share with at least one pair that appeared).

    python3 kg_control_novedad.py
Writes exploratorio/novelty_control.json.
"""
import argparse
import bisect
import csv
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def key(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def is_graph(config):
    return "graph" in config and "nograph" not in config


def load_synonyms(path):
    syn = {}
    if Path(path).exists():
        for line in open(path, encoding="utf-8"):
            parts = [x.strip() for x in line.rstrip("\n").split("\t")]
            if len(parts) >= 2 and parts[0] and parts[1]:
                syn[key(parts[0])] = key(parts[1])
    return syn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--concepts", default="conceptos/concepts.jsonl")
    ap.add_argument("--pairs", default="novedad/pairs.csv")
    ap.add_argument("--synonyms", default="synonyms_v4.tsv")
    ap.add_argument("--cut", type=int, default=2024)
    ap.add_argument("--test-years", type=int, nargs="+", default=[2025, 2026])
    ap.add_argument("--drop-generic", action="store_true", help="ignore concepts flagged generic")
    ap.add_argument("--drop-reviews", action="store_true", help="ignore review articles")
    ap.add_argument("--per-stratum", type=int, default=3000, help="control pairs to keep per stratum")
    ap.add_argument("--max-draws", type=int, default=3000000)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--out", default="exploratorio")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    nrng = np.random.default_rng(a.seed)
    t0 = time.time()

    # ---------------------------------------------------------------- 1. graph up to the cut, new pairs after it
    syn = load_synonyms(a.synonyms)
    canon = lambda s: syn.get(key(s), key(s))                     # noqa: E731
    idx, names = {}, []

    def nid(k):
        if k not in idx:
            idx[k] = len(names)
            names.append(k)
        return idx[k]

    adj = defaultdict(set)
    later = []
    n_pub = Counter()
    for line in open(a.concepts, encoding="utf-8"):
        d = json.loads(line)
        y = d.get("year") or 0
        if a.drop_reviews and d.get("is_review"):
            continue
        cs = {canon(c.get("name")) for c in d.get("concepts", [])
              if c.get("name") and not (a.drop_generic and c.get("generic"))}
        cs.discard("")
        ids = sorted(nid(c) for c in cs)
        if y <= a.cut:
            n_pub["graph"] += 1
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    adj[ids[i]].add(ids[j])
                    adj[ids[j]].add(ids[i])
        elif y in a.test_years:
            n_pub["test"] += 1
            later.append(ids)
    nodes_cut = [n for n in adj if adj[n]]
    deg = {n: len(adj[n]) for n in nodes_cut}
    new_pairs = set()
    for ids in later:
        ids = [i for i in ids if i in deg]
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                u, v = ids[i], ids[j]
                if v not in adj[u]:
                    new_pairs.add((u, v) if u < v else (v, u))
    n_edges = sum(deg.values()) // 2
    print(f"graph <= {a.cut}: {n_pub['graph']} works, {len(nodes_cut)} concepts, {n_edges} links; "
          f"{n_pub['test']} works in {a.test_years}: {len(new_pairs)} new links  ({time.time() - t0:.0f} s)")

    inv = {n: (1.0 / math.log(d) if d > 1 else 0.0) for n, d in deg.items()}

    def aa(u, v):
        return sum(inv[w] for w in adj[u] & adj[v])           # set intersection runs in C

    # ---------------------------------------------------------------- 2. hypothesis pairs and agreement check
    H = []
    agree, total = Counter(), Counter()
    for r in csv.DictReader(open(a.pairs, encoding="utf-8")):
        if r["category"] not in ("open", "confirmed"):
            continue
        ka, kb = canon(r["a"]), canon(r["b"])
        u, v = idx.get(ka), idx.get(kb)
        total[r["category"]] += 1
        if u is None or v is None or u == v or u not in deg or v not in deg or v in adj[u]:
            continue
        p = (u, v) if u < v else (v, u)
        mine = "confirmed" if p in new_pairs else "open"
        agree[r["category"]] += mine == r["category"]
        H.append(dict(id=r["id"], qid=r["qid"], config=r["config"], pair=p, y=int(p in new_pairs)))
    print(f"hypothesis pairs not yet linked (open + confirmed): {sum(total.values())}; found in the rebuilt graph "
          f"and unlinked there: {len(H)}")
    for c in ("open", "confirmed"):
        print(f"  {c:9s} reproduced {agree[c]}/{total[c]} = {100 * agree[c] / max(1, total[c]):.1f} %")
    if not H:
        raise SystemExit("no hypothesis pair could be placed in the rebuilt graph: check --synonyms and the concept keys")

    for h in H:
        u, v = h["pair"]
        h["aa"] = aa(u, v)
        h["dmin"] = min(deg[u], deg[v])
    pos = sorted(h["aa"] for h in H if h["aa"] > 0)
    aa_cuts = [pos[int(len(pos) * q / 10)] for q in range(1, 10)] if pos else []
    dm = sorted(h["dmin"] for h in H)
    d_cuts = [dm[len(dm) // 3], dm[2 * len(dm) // 3]]

    def stratum(a_, d_):
        if a_ <= 0:
            return ("aa0", bisect.bisect_right(d_cuts, d_))
        return (bisect.bisect_right(aa_cuts, a_), bisect.bisect_right(d_cuts, d_))
    for h in H:
        h["s"] = stratum(h["aa"], h["dmin"])
    need = Counter(h["s"] for h in H)

    # ---------------------------------------------------------------- 3. matched control pairs
    edges_u = [u for u in nodes_cut for _ in range(len(adj[u]))]
    neigh = {u: list(adj[u]) for u in nodes_cut}
    pool = defaultdict(list)
    seen = set()
    target = {s: a.per_stratum for s in need}
    draws = 0
    while draws < a.max_draws and any(len(pool[s]) < target[s] for s in need):
        draws += 1
        mode = draws % 3
        if mode == 2:                                           # uniform pair (fills the no-common-neighbour strata)
            u, v = rng.choice(nodes_cut), rng.choice(nodes_cut)
        else:                                                   # two-step walk, from a uniform or a degree-biased start
            u = rng.choice(nodes_cut) if mode == 0 else rng.choice(edges_u)
            w = rng.choice(neigh[u])
            v = rng.choice(neigh[w])
        if u == v or v in adj[u]:
            continue
        p = (u, v) if u < v else (v, u)
        if p in seen:
            continue
        seen.add(p)
        s = stratum(aa(u, v), min(deg[u], deg[v]))
        if s in need and len(pool[s]) < target[s]:
            pool[s].append(int(p in new_pairs))
        if draws % 500000 == 0:
            short = sum(1 for s in need if len(pool[s]) < target[s])
            print(f"  {draws} draws; strata still filling {short}/{len(need)}  ({time.time() - t0:.0f} s)")
    rate = {s: (sum(pool[s]) / len(pool[s]) if pool[s] else None) for s in need}
    thin = {str(s): len(pool[s]) for s in need if len(pool[s]) < 30}
    covered = [h for h in H if rate[h["s"]] is not None]
    print(f"control: {draws} draws, {sum(len(v) for v in pool.values())} pairs in {len(need)} strata; strata with "
          f"fewer than 30 controls: {len(thin)}; hypothesis pairs with a control rate: {len(covered)}/{len(H)}")
    for h in covered:
        h["e"] = rate[h["s"]]

    # ---------------------------------------------------------------- 4. observed vs expected, three denominators
    qs = sorted({h["qid"] for h in covered})
    qi = {q: i for i, q in enumerate(qs)}
    B = nrng.integers(0, len(qs), size=(a.boot, len(qs)))
    W = np.stack([np.bincount(b, minlength=len(qs)) for b in B])      # times each question is drawn

    def summarise(rows, unit):
        """rows: dicts with qid, y (observed 0/1) and e (expected probability)"""
        if not rows:
            return None
        O = np.zeros(len(qs)); E = np.zeros(len(qs)); N = np.zeros(len(qs))
        for r in rows:
            k = qi[r["qid"]]
            O[k] += r["y"]; E[k] += r["e"]; N[k] += 1
        o, e, n = O.sum(), E.sum(), N.sum()
        bo, be, bn = W @ O, W @ E, W @ N
        diff = (bo - be) / bn
        ratio = bo / np.where(be > 0, be, np.nan)
        return dict(unit=unit, n=int(n), observed=round(o / n, 4), expected=round(e / n, 4),
                    diff_pp=round(100 * (o - e) / n, 2),
                    diff_ci=[round(100 * float(np.nanpercentile(diff, 2.5)), 2),
                             round(100 * float(np.nanpercentile(diff, 97.5)), 2)],
                    ratio=round(o / e, 3) if e else None,
                    ratio_ci=[round(float(np.nanpercentile(ratio, 2.5)), 3), round(float(np.nanpercentile(ratio, 97.5)), 3)],
                    _O=O, _E=E, _N=N)

    def units(rows):
        inst = rows
        uniq = {}
        for r in rows:                                          # unique pair within a configuration
            uniq.setdefault((r["config"], r["pair"]), r)
        byh = {}
        for r in rows:                                          # hypothesis: any pair appeared
            d = byh.setdefault(r["id"], dict(id=r["id"], qid=r["qid"], config=r["config"], y=0, q=1.0))
            d["y"] = max(d["y"], r["y"])
            d["q"] *= 1 - r["e"]
        hyps = [dict(d, e=1 - d["q"]) for d in byh.values()]
        return dict(pair_instances=inst, unique_pairs=list(uniq.values()), hypotheses=hyps)

    res = dict(note="exploratory, post hoc; matched control from the rebuilt concept graph; no model calls",
               cut=a.cut, test_years=a.test_years, drop_generic=a.drop_generic, drop_reviews=a.drop_reviews,
               rebuild_agreement={c: [agree[c], total[c]] for c in total}, strata=len(need), thin_strata=thin,
               control_draws=draws, overall={}, configs={}, graph_vs_nograph={})
    U = units(covered)
    print(f"\nall hypotheses: observed vs matched expectation (95 % CI over {len(qs)} questions)")
    for unit, rows in U.items():
        s = summarise(rows, unit)
        res["overall"][unit] = {k: v for k, v in s.items() if not k.startswith("_")}
        print(f"  {unit:15s} n {s['n']:6d}  observed {100 * s['observed']:5.2f} %  expected {100 * s['expected']:5.2f} %  "
              f"O-E {s['diff_pp']:+5.2f} pp ({s['diff_ci'][0]:+.2f} to {s['diff_ci'][1]:+.2f})  "
              f"O/E {s['ratio']} ({s['ratio_ci'][0]}-{s['ratio_ci'][1]})")

    print("\nby configuration (unit: hypotheses; pair instances in brackets)")
    for cfg in sorted({r["config"] for r in covered}):
        Uc = units([r for r in covered if r["config"] == cfg])
        sh, sp = summarise(Uc["hypotheses"], "hypotheses"), summarise(Uc["pair_instances"], "pair_instances")
        res["configs"][cfg] = {u: {k: v for k, v in s.items() if not k.startswith("_")}
                               for u, s in (("hypotheses", sh), ("pair_instances", sp))}
        print(f"  {cfg:26s} {'graph' if is_graph(cfg) else '     '}  hyp n {sh['n']:4d} O {100 * sh['observed']:5.1f} % "
              f"E {100 * sh['expected']:5.1f} %  O-E {sh['diff_pp']:+5.1f} pp ({sh['diff_ci'][0]:+.1f} to "
              f"{sh['diff_ci'][1]:+.1f})   [pairs O-E {sp['diff_pp']:+.2f} pp]")

    print("\ngraph - no graph: difference in (observed - expected), 95 % CI over questions")
    pairs_ = [("all graph configurations", lambda c: is_graph(c), lambda c: not is_graph(c)),
              ("graph_agent_full - agent_full_nograph", lambda c: c == "graph_agent_full",
               lambda c: c == "agent_full_nograph"),
              ("llama_graph_agent_full - llama_agent_full_nograph", lambda c: c == "llama_graph_agent_full",
               lambda c: c == "llama_agent_full_nograph")]
    for name, fg, fn in pairs_:
        out = {}
        for unit in ("hypotheses", "pair_instances"):
            sg = summarise(units([r for r in covered if fg(r["config"])])[unit], unit)
            sn = summarise(units([r for r in covered if fn(r["config"])])[unit], unit)
            if not sg or not sn:
                continue
            dg = (W @ sg["_O"] - W @ sg["_E"]) / (W @ sg["_N"])
            dn = (W @ sn["_O"] - W @ sn["_E"]) / (W @ sn["_N"])
            d = 100 * (dg - dn)
            point = sg["diff_pp"] - sn["diff_pp"]
            out[unit] = dict(diff_pp=round(point, 2), ci=[round(float(np.nanpercentile(d, 2.5)), 2),
                                                          round(float(np.nanpercentile(d, 97.5)), 2)])
        res["graph_vs_nograph"][name] = out
        if not out:
            continue
        txt = "; ".join(f"{u} {v['diff_pp']:+.2f} pp ({v['ci'][0]:+.2f} to {v['ci'][1]:+.2f})" for u, v in out.items())
        print(f"  {name}: {txt}")

    Path(a.out).mkdir(exist_ok=True)
    json.dump(res, open(Path(a.out) / "novelty_control.json", "w", encoding="utf-8"), indent=1, default=str)
    print(f"\nwritten: {a.out}/novelty_control.json  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
