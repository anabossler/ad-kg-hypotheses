#!/usr/bin/env python3
"""Analyses asked for by the meta-review (no model calls, no cost). Run in the kg folder:

    python3 kg_revision.py

  1. TRIVIAL BASELINES. How often would a predictor that ignores the hypotheses get the direction right on the same
     clear evidence units?  (a) "always increases";  (b) majority direction of the same variable and test in the
     OTHER studies of the database (leave-one-study-out). Compared with each configuration (bootstrap over studies).
  2. PREDICTABLE vs CONTRARIAN claims. Units whose claimed direction agrees with (b) are "predictable" (a trivial
     rule gives the same answer); units that go against (b) are "contrarian". Agreement in each group.
  3. RARE vs COMMON claims. Popularity of a unit = share of the 35 runs of its question (7 configurations x 5 runs)
     that made a claim on the same study comparison in the same direction. Rare <= 3 runs, common >= 7 runs.
  4. TESTABILITY CONTROL. Agreement of two configurations on the study comparisons BOTH of them tested, so that a
     configuration cannot look better only because it tests easier comparisons; also the comparisons all seven tested.
  5. MULTIPLICITY. Two-sided bootstrap p-values of every paired difference (agreement and clear units per question)
     and of the pooled post hoc contrast, with Holm adjustment within each family.
  6. GRAPH CONNECTIVITY and the paths the graph agent actually used (components, degrees, hubs, path lengths).

Everything is computed twice: all known studies, and only the studies outside the graph corpus
(evidencia/studies_not_in_corpus.txt from kg_solape.py). Writes evidencia/revision.json.
"""
import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import kg_evidencia as E

CONFIGS = E.CONFIGS
PAIRS = E.PAIRS
GROUPS = E.GROUPS


# ---------------------------------------------------------------- helpers
def pct(xs):
    return E.pct(xs)


def boot_p(ds):
    """two-sided percentile-bootstrap p for 'difference = 0'"""
    ds = [d for d in ds if d is not None]
    if not ds:
        return None
    lo = sum(d <= 0 for d in ds) / len(ds)
    hi = sum(d >= 0 for d in ds) / len(ds)
    return min(1.0, 2 * min(lo, hi))


def holm(ps):
    items = sorted(((k, p) for k, p in ps.items() if p is not None), key=lambda x: x[1])
    m, run, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = round(run, 4)
    return out


def fmt(x, d=3):
    return "  -  " if x is None else f"{x:.{d}f}"


# ---------------------------------------------------------------- data
def build(a):
    ns = argparse.Namespace(source="known", dirs=a.dirs, rq2="rq2")
    rows = [r for r in E.load(ns) if r["_status"] == "checked"]
    for r in rows:
        r["_cs"] = E.claim_sign(r["direction"])
        r["_votes"] = E.parse_votes(r["_details"])
    # popularity: distinct (config, run) per question that claimed a direction on a study comparison
    pop = defaultdict(set)
    for r in rows:
        if r["_cs"]:
            for v in r["_votes"]:
                pop[(r["qid"], v["study"], r["variable"], r["_test"], v["body"], r["_cs"])].add((r["config"], r["run"]))
    units = {}
    for r in rows:
        if not r["_cs"]:
            continue
        for v in r["_votes"]:
            if not E.clear_alpha(v, a.alpha):
                continue                                 # only clear units (p < alpha for correlations)
            comp = (v["study"], r["variable"], r["_test"], v["body"])
            key = (r["config"],) + comp + (r["_cs"],)
            u = units.setdefault(key, dict(config=r["config"], study=v["study"], comp=comp, var=r["variable"],
                                           test=r["_test"], cs=r["_cs"], sign=v["sign"], qids=set(), pop=0))
            u["qids"].add(r["qid"])
            u["pop"] = max(u["pop"], len(pop[(r["qid"],) + comp + (r["_cs"],)]))
    return rows, list(units.values())


def add_baselines(U):
    # data sign of every distinct clear comparison (the data do not depend on the configuration)
    comp_sign = {u["comp"]: u["sign"] for u in U}
    by_vt = defaultdict(list)                            # (variable, test) -> [(study, sign)]
    for (st, var, test, body), s in comp_sign.items():
        by_vt[(var, test)].append((st, s))
    for u in U:
        others = [s for st, s in by_vt[(u["var"], u["test"])] if st != u["study"]]
        c = Counter(others)
        u["maj"] = 1 if c[1] > c[-1] else -1 if c[-1] > c[1] else None
        u["ok"] = u["sign"] == u["cs"]
        u["ok_plus"] = u["sign"] == 1
        u["ok_maj"] = None if u["maj"] is None else u["sign"] == u["maj"]
        u["kind"] = None if u["maj"] is None else ("predictable" if u["cs"] == u["maj"] else "contrarian")
        u["popclass"] = "rare" if u["pop"] <= 3 else "common" if u["pop"] >= 7 else "middle"


# ---------------------------------------------------------------- analysis
def analyse(U, a, label, qs_all=None):
    rng = random.Random(a.seed)
    studies = sorted({u["study"] for u in U})
    qs = sorted(qs_all or {q for u in U for q in u["qids"]})   # all questions, also those with no clear unit
    S = [[rng.choice(studies) for _ in studies] for _ in range(a.boot)]
    Q = [[rng.choice(qs) for _ in qs] for _ in range(a.boot)]
    by_cs = defaultdict(list)
    for u in U:
        by_cs[(u["config"], u["study"])].append(u)
    present = [c for c in CONFIGS if any(u["config"] == c for u in U)]

    def share(c, sample, field="ok", flt=lambda u: True):
        ag = tot = 0
        for s in sample:
            for u in by_cs.get((c, s), []):
                if flt(u) and u[field] is not None:
                    tot += 1
                    ag += bool(u[field])
        return ag / tot if tot else None

    def count(c, flt=lambda u: True):
        return sum(1 for u in U if u["config"] == c and flt(u))

    res = dict(label=label, studies=len(studies), questions=len(qs))
    print(f"\n==================== {label}: {len(U)} clear units, {len(studies)} studies, {len(qs)} questions")

    # 1. trivial baselines on each configuration's own units
    print("\n1. trivial baselines on the same clear units (agreement; bootstrap over studies)")
    print(f"{'config':15s} {'units':>5s} {'claims':>7s} {'always +':>9s} {'majority':>9s} {'(cover)':>8s}"
          f"   claims - majority (points, 95% CI)")
    b = {}
    for c in present:
        sc, sp = share(c, studies), share(c, studies, "ok_plus")
        has = lambda u: u["ok_maj"] is not None
        sm, scm = share(c, studies, "ok_maj"), share(c, studies, "ok", has)
        cover = count(c, has) / max(1, count(c))
        d = [None if (x := share(c, s, "ok", has)) is None or (y := share(c, s, "ok_maj")) is None else 100 * (x - y)
             for s in S]
        b[c] = dict(units=count(c), agree=sc, always_plus=sp, majority=sm, majority_cover=round(cover, 3),
                    agree_where_majority_defined=scm,
                    diff_vs_majority=None if scm is None or sm is None else round(100 * (scm - sm), 1),
                    diff_vs_majority_ci95=pct(d))
        print(f"{c:15s} {count(c):5d} {fmt(sc):>7s} {fmt(sp):>9s} {fmt(sm):>9s} {cover:8.2f}   "
              f"{b[c]['diff_vs_majority']} {b[c]['diff_vs_majority_ci95']}")
    res["baselines"] = b

    # 2. predictable vs contrarian, 3. rare vs common (all configurations pooled, each unit once per config)
    print("\n2-3. agreement by kind of claim (all configurations together; bootstrap over studies)")
    groups = {}
    for name, flt in [("predictable (claim = majority of other studies)", lambda u: u["kind"] == "predictable"),
                      ("contrarian (claim against that majority)", lambda u: u["kind"] == "contrarian"),
                      ("no majority available", lambda u: u["kind"] is None),
                      ("rare (<= 3 of 35 runs)", lambda u: u["popclass"] == "rare"),
                      ("middle (4-6 runs)", lambda u: u["popclass"] == "middle"),
                      ("common (>= 7 runs)", lambda u: u["popclass"] == "common")]:
        sel = [u for u in U if flt(u)]
        by_s = defaultdict(list)
        for u in sel:
            by_s[u["study"]].append(u["ok"])
        sh = lambda smp: (lambda t: t[0] / t[1] if t[1] else None)(
            (sum(sum(by_s.get(s, [])) for s in smp), sum(len(by_s.get(s, [])) for s in smp)))
        groups[name] = dict(units=len(sel), share_of_units=round(len(sel) / max(1, len(U)), 3), agree=sh(studies),
                            ci95=pct(sh(s) for s in S))
        print(f"  {name:48s} units {len(sel):4d} ({100 * len(sel) / max(1, len(U)):4.1f} %)  agreement "
              f"{fmt(sh(studies))} {groups[name]['ci95']}")
    per_cfg = {c: dict(predictable=count(c, lambda u: u["kind"] == "predictable"),
                       contrarian=count(c, lambda u: u["kind"] == "contrarian"),
                       rare=count(c, lambda u: u["popclass"] == "rare")) for c in present}
    print("  per configuration (units): " + "; ".join(f"{c} pred {v['predictable']} / contr {v['contrarian']} / rare "
                                                      f"{v['rare']}" for c, v in per_cfg.items()))
    res["kinds"], res["kinds_per_config"] = groups, per_cfg

    # 4. testability control
    print("\n4. agreement on the study comparisons BOTH configurations tested (bootstrap over studies)")
    comps = {c: {u["comp"] for u in U if u["config"] == c} for c in present}
    tc = {}
    for x, y in [p for p in PAIRS if p[0] in present and p[1] in present]:
        common = comps[x] & comps[y]
        f = lambda u, common=common: u["comp"] in common
        px, py = share(x, studies, "ok", f), share(y, studies, "ok", f)
        d = [None if (p := share(x, s, "ok", f)) is None or (q := share(y, s, "ok", f)) is None else 100 * (p - q)
             for s in S]
        tc[f"{x} - {y}"] = dict(common_comparisons=len(common), agree_x=px, agree_y=py,
                                diff=None if px is None or py is None else round(100 * (px - py), 1), ci95=pct(d),
                                p=boot_p(d))
        print(f"  {x + ' - ' + y:32s} common {len(common):3d}  {fmt(px)} vs {fmt(py)}  diff "
              f"{tc[f'{x} - {y}']['diff']} {tc[f'{x} - {y}']['ci95']}")
    allc = set.intersection(*comps.values()) if comps else set()
    on_all = {c: share(c, studies, "ok", lambda u: u["comp"] in allc) for c in present}
    print(f"  comparisons tested by all {len(present)} configurations: {len(allc)}; agreement there: "
          + ", ".join(f"{c} {fmt(v)}" for c, v in on_all.items()))
    res["testability_control"], res["tested_by_all"] = tc, dict(comparisons=len(allc), agree=on_all)

    # 5. multiplicity
    yq = {c: Counter() for c in present}
    for u in U:
        for q in u["qids"]:
            yq[u["config"]][q] += 1
    yld = lambda c, smp: sum(yq[c][q] for q in smp) / len(smp)
    pa, py_, est = {}, {}, {}
    for x, y in [p for p in PAIRS if p[0] in present and p[1] in present]:
        k = f"{x} - {y}"
        da = [None if (p := share(x, s)) is None or (q := share(y, s)) is None else 100 * (p - q) for s in S]
        dy = [yld(x, s) - yld(y, s) for s in Q]
        pa[k], py_[k] = boot_p(da), boot_p(dy)
        est[k] = dict(agreement=round(100 * (share(x, studies) - share(y, studies)), 1), agreement_ci95=pct(da),
                      units_per_question=round(yld(x, qs) - yld(y, qs), 2), units_per_question_ci95=pct(dy))
    # pooled post hoc contrast (each study comparison once per group)
    gu = {}
    for g, cs in GROUPS.items():
        for u in U:
            if u["config"] in cs:
                gu.setdefault((g, u["study"]), {})[(u["comp"], u["cs"])] = u["ok"]

    def gshare(g, smp):
        t = [gu.get((g, s), {}) for s in smp]
        n = sum(len(v) for v in t)
        return sum(sum(v.values()) for v in t) / n if n else None
    (g1, _), (g2, _) = GROUPS.items()
    dg = [None if (p := gshare(g1, s)) is None or (q := gshare(g2, s)) is None else 100 * (p - q) for s in S]
    pa["pooled: literature context - none"] = boot_p(dg)
    est["pooled: literature context - none"] = dict(agreement=round(100 * (gshare(g1, studies) - gshare(g2, studies)), 1),
                                                     agreement_ci95=pct(dg))
    ha, hy = holm(pa), holm(py_)
    print("\n5. bootstrap p (two-sided) and Holm-adjusted p, within each family")
    print(f"  {'difference':36s} {'agreement':>10s} {'p':>7s} {'Holm':>7s}   {'units/q':>8s} {'p':>7s} {'Holm':>7s}")
    for k in est:
        e = est[k]
        print(f"  {k:36s} {e['agreement']:+10.1f} {fmt(pa.get(k)):>7s} {fmt(ha.get(k)):>7s}   "
              + (f"{e['units_per_question']:+8.2f} {fmt(py_.get(k)):>7s} {fmt(hy.get(k)):>7s}" if k in py_ else ""))
    res["multiplicity"] = dict(estimates=est, p_agreement=pa, holm_agreement=ha, p_units=py_, holm_units=hy,
                               boot=a.boot, method="two-sided percentile bootstrap p; Holm within each family")
    return res


def graph_stats(a):
    out = {}
    try:
        import networkx as nx
    except ImportError:
        print("\n6. networkx not installed: pip install networkx, then run again for the graph statistics")
        return out
    p = Path(a.graph) / "graph.graphml"
    if not p.exists():
        print(f"\n6. {p} not found")
        return out
    G = nx.read_graphml(p)
    H = G.to_undirected() if G.is_directed() else G
    deg = sorted((d for _, d in H.degree()), reverse=True)
    comps = sorted((len(c) for c in nx.connected_components(H)), reverse=True)
    n, m = H.number_of_nodes(), H.number_of_edges()
    hubs = {v for v, d in H.degree() if d > a.hub}
    hub_edges = sum(1 for u, v in H.edges() if u in hubs or v in hubs)
    med = deg[len(deg) // 2] if deg else 0
    out = dict(nodes=n, relations=G.number_of_edges(), undirected_edges=m, components=len(comps),
               largest_component=comps[0] if comps else 0, largest_component_share=round(comps[0] / n, 3) if n else None,
               mean_degree=round(2 * m / n, 2) if n else None, median_degree=med, max_degree=deg[0] if deg else 0,
               degree1_share=round(sum(1 for d in deg if d == 1) / n, 3) if n else None,
               hubs_over=a.hub, hubs=len(hubs), hub_edge_share=round(hub_edges / m, 3) if m else None,
               top10=[(v, d) for v, d in sorted(H.degree(), key=lambda x: -x[1])[:10]])
    # sampled shortest-path lengths in the largest component
    big = H.subgraph(max(nx.connected_components(H), key=len))
    rng = random.Random(a.seed)
    nodes = list(big.nodes())
    ls = []
    for s in rng.sample(nodes, min(30, len(nodes))):
        ls += list(nx.single_source_shortest_path_length(big, s).values())
    out["sampled_path_length_mean"] = round(sum(ls) / len(ls), 2) if ls else None
    # paths the graph agent used
    f = Path(a.agent_dir) / "hypotheses.jsonl"
    if f.exists():
        recs = [json.loads(l) for l in open(f, encoding="utf-8")]
        ag = [r for r in recs if r.get("config") == "graph_agent" and r.get("agent")]
        steps, hubpaths, npath, matched, named = [], 0, 0, 0, 0
        rel = re.compile(r"\s(?:--[^-\s]+-->|<--[^-\s]+--)\s")
        dmap = dict(H.degree())
        for v, d in list(dmap.items()):                  # paths print node names; graphml ids may differ
            for k in ("label", "name", "title"):
                nm = H.nodes[v].get(k)
                if isinstance(nm, str):
                    dmap.setdefault(nm.strip().lower(), d)
        dmap = {str(k).strip().lower(): d for k, d in dmap.items()}
        for r in ag:
            for line in str(r["agent"].get("paths", "")).splitlines():
                if not line.startswith("- "):
                    continue
                parts = [re.sub(r"\s*\[\d+\]\s*$", "", x).strip() for x in rel.split(line[2:])]
                if len(parts) < 2:
                    continue
                npath += 1
                steps.append(len(parts) - 1)
                matched += sum(x.lower() in dmap for x in parts)
                named += len(parts)
                hubpaths += any(dmap.get(x.lower(), 0) > a.hub for x in parts)
        out["agent"] = dict(runs=len(ag), mean_paths_per_run=round(sum(r["agent"].get("n_paths", 0) for r in ag) / max(1, len(ag)), 2),
                            fallback_share=round(sum(bool(r["agent"].get("fallback")) for r in ag) / max(1, len(ag)), 3),
                            path_lines=npath, steps=dict(Counter(steps)),
                            paths_touching_a_hub=round(hubpaths / max(1, npath), 3),
                            path_nodes_found_in_graph=round(matched / max(1, named), 3))
    print("\n6. graph connectivity")
    for k, v in out.items():
        print(f"  {k}: {v}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="*", default=["agentes_v2", "agentes_v3", "agentes_v4"])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--outside", default="evidencia/studies_not_in_corpus.txt")
    ap.add_argument("--graph", default="grafo_v1")
    ap.add_argument("--agent-dir", default="agentes_v3")
    ap.add_argument("--hub", type=int, default=250, help="degree above which a node is a hub (HUB_DEGREE of the agent)")
    ap.add_argument("--boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=20261127)
    ap.add_argument("--out", default="evidencia/revision.json")
    a = ap.parse_args()

    rows, U = build(a)
    add_baselines(U)
    print(f"{len(rows)} checked claims; {len(U)} clear evidence units (p < {a.alpha}), once per configuration")
    qs_all = {r["qid"] for r in rows}
    res = dict(alpha=a.alpha, all_studies=analyse(U, a, "ALL KNOWN STUDIES", qs_all))
    ref = Path("evidencia/summary_known.json")
    if ref.exists():                                     # self-check against kg_evidencia.py
        bc = json.load(open(ref))["by_config"]
        mine = {c: v["agree"] for c, v in res["all_studies"]["baselines"].items()}
        diff = {c: (round(mine[c], 3), round(bc[c]["agree_alpha"], 3)) for c in mine
                if c in bc and bc[c].get("agree_alpha") is not None and abs(mine[c] - bc[c]["agree_alpha"]) > 0.001}
        print("\nSELF-CHECK against evidencia/summary_known.json (agreement p < alpha): "
              + ("identical for every configuration" if not diff else f"DIFFERENT (mine, kg_evidencia): {diff}"))
    if Path(a.outside).exists():
        keep = {l.strip() for l in open(a.outside, encoding="utf-8") if l.strip()}
        res["outside_corpus"] = analyse([u for u in U if u["study"] in keep], a, "STUDIES OUTSIDE THE GRAPH CORPUS", qs_all)
    res["graph"] = graph_stats(a)
    Path(a.out).parent.mkdir(exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    print(f"\nwritten: {a.out}")


if __name__ == "__main__":
    main()
