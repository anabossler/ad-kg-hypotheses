#!/usr/bin/env python3
"""Experiment III, exploratory analysis (EXPLORATORY_BRIDGES.md): do research communities and the bridges between them
help to anticipate new combinations, and do the LLM hypotheses bridge communities?

No model calls (cost 0). Uses files written by kg_enlaces.py and kg_novedad.py:
  enlaces/graph_2024.pkl      co-occurrence graph of the works up to 2024
  conceptos/concepts.jsonl    concepts of the 24,482 abstracts (to find the new links of 2025-2026)
  novedad/pairs.csv           concept pairs of the 3,900 Experiment II hypotheses

Communities: Louvain (networkx), unweighted graph up to 2024, resolution 1.0, seed 20261201; sensitivity 0.5 and 2.0.
A pair of concepts is a bridge pair if its two concepts lie in different communities.

A. Literature: among unconnected pairs of the 2024 graph (all new links of 2025-2026 plus the 2,000,000 weighted negatives
   of kg_enlaces.py, same seed), the rate of a new link for bridge and within-community pairs, inside bins of the
   Adamic-Adar score; Mantel-Haenszel rate ratio (bridge / within).
B. Hypotheses: among their non-known pairs that are unconnected nodes of the 2024 graph, the share of bridge pairs per
   configuration, against the share expected for literature pairs with the same Adamic-Adar bin; and the confirmation
   rate of bridge and within pairs against the rate of literature pairs with the same bin and the same bridge status.
C. Graph effect: share of bridge pairs, graph_agent_full - agent_full_nograph and the Llama pair; paired bootstrap over
   questions (2,000 resamples), Holm over the two contrasts.

Usage:
  python3 kg_puentes.py --dry-run
  python3 kg_puentes.py --run
Outputs in puentes/: summary.json, communities_r1.0.csv
"""
import argparse
import csv
import json
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kg_enlaces import eval_set, load_synonyms, load_works, targets  # noqa: E402

SEED = 20261201
RESOLUTIONS = (1.0, 0.5, 2.0)                      # first = main analysis
BINS = (0.5, 0.8, 0.9, 0.95, 0.99, 0.999)          # quantiles of Adamic-Adar among unconnected pairs (bin edges)
CONTRASTS = [("graph_agent_full", "agent_full_nograph"), ("llama_graph_agent_full", "llama_agent_full_nograph")]


class G24:
    """the pickled 2024 graph with what kg_enlaces.targets / eval_set need"""
    def __init__(self, d):
        self.nodes = d["nodes"]; self.display = d["display"]
        self.n = len(self.nodes); self.idx = {k: i for i, k in enumerate(self.nodes)}
        self.A = d["A"].tocsr()
        u, v = sp_triu(self.A)
        self.ever = np.unique(u.astype(np.int64) * self.n + v)
        self.deg = np.asarray(self.A.sum(axis=1)).ravel()
        self.aa_w = np.where(self.deg >= 2, 1.0 / np.log(np.maximum(self.deg, 2)), 0.0)

    def aa(self, u, v, batch=50000):
        out = np.zeros(len(u))
        for s in range(0, len(u), batch):
            uu, vv = u[s:s + batch], v[s:s + batch]
            out[s:s + batch] = np.asarray(self.A[uu].multiply(self.A[vv]) @ self.aa_w).ravel()
        return out


def sp_triu(A):
    c = A.tocoo()
    m = c.row < c.col
    return c.row[m], c.col[m]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def weighted_quantiles(x, w, qs):
    o = np.argsort(x); x, w = x[o], w[o]
    c = np.cumsum(w) / w.sum()
    return [float(x[min(np.searchsorted(c, q), len(x) - 1)]) for q in qs]


def communities(g, res):
    import networkx as nx
    H = nx.Graph()
    H.add_nodes_from(range(g.n))
    u, v = sp_triu(g.A)
    H.add_edges_from(zip(u.tolist(), v.tolist()))
    comms = nx.community.louvain_communities(H, resolution=res, seed=SEED)
    lab = np.zeros(g.n, dtype=np.int64)
    for c_i, c in enumerate(sorted(comms, key=len, reverse=True)):
        lab[list(c)] = c_i
    q = nx.community.modularity(H, comms, resolution=res)
    return lab, comms, q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="enlaces/graph_2024.pkl")
    ap.add_argument("--concepts", default="conceptos/concepts.jsonl")
    ap.add_argument("--synonyms", default="synonyms_v4.tsv")
    ap.add_argument("--pairs", default="novedad/pairs.csv")
    ap.add_argument("--negatives", type=int, default=2_000_000)
    ap.add_argument("--out", default="puentes")
    m = ap.add_mutually_exclusive_group(required=True)
    m.add_argument("--dry-run", action="store_true")
    m.add_argument("--run", action="store_true")
    a = ap.parse_args()
    t0 = time.time()

    g = G24(pickle.load(open(a.graph, "rb")))
    print(f"graph <= 2024: {g.n} nodes, {len(g.ever)} edges")
    by_display = defaultdict(list)
    for i, d in enumerate(g.display):
        by_display[d].append(i)

    # hypothesis pairs that are unconnected nodes of the 2024 graph (Adamic-Adar given)
    hp, skipped = [], Counter()
    for r in csv.DictReader(open(a.pairs, encoding="utf-8")):
        if r["category"] not in ("open", "confirmed") or r["adamic_adar"] in ("", "None"):
            continue
        iu, iv = by_display.get(r["a"], []), by_display.get(r["b"], [])
        if len(iu) != 1 or len(iv) != 1:
            skipped["display name not unique in the graph"] += 1
            continue
        hp.append(dict(qid=r["qid"], config=r["config"], u=iu[0], v=iv[0], aa=float(r["adamic_adar"]),
                       confirmed=int(r["category"] == "confirmed")))
    hp_cfg = Counter(p["config"] for p in hp)
    print(f"hypothesis pairs (non-known, unconnected nodes of the 2024 graph): {len(hp)}; skipped {dict(skipped)}")
    print("per configuration:", dict(sorted(hp_cfg.items())))
    try:
        import networkx as nx
        ok = hasattr(nx.community, "louvain_communities")
        print(f"networkx {nx.__version__}; louvain_communities {'available' if ok else 'MISSING: pip install -U networkx'}")
    except ImportError:
        ok = False
        print("networkx MISSING: pip install networkx")
    print("cost: 0 $ (no model calls)")
    if a.dry_run or not ok:
        return

    # ---- literature: new links 2025-2026 and weighted negatives, as in kg_enlaces.py (test step, t = 1)
    works, _, _, _ = load_works(a.concepts, load_synonyms(a.synonyms), False)
    tg = targets(g, works, 2025, 2027)
    u, v, y, w, _, info = eval_set(g, tg, 1, a.negatives, SEED)
    aa = g.aa(u, v)
    neg = y == 0
    edges = weighted_quantiles(aa[neg], w[neg], BINS)
    bin_lit = np.searchsorted(edges, aa, side="right")
    print(f"literature: {info['positives']} new links, {info['negatives_sampled']} sampled negatives; "
          f"Adamic-Adar bin edges {[round(e, 3) for e in edges]}  [{time.time() - t0:.0f} s]", flush=True)
    for p in hp:
        p["bin"] = int(np.searchsorted(edges, p["aa"], side="right"))

    out = Path(a.out); out.mkdir(exist_ok=True)
    summary = dict(settings=dict(seed=SEED, resolutions=RESOLUTIONS, aa_bin_quantiles=BINS, negatives=a.negatives),
                   literature=info, hypothesis_pairs=len(hp), skipped=dict(skipped), by_resolution={})
    nb = len(BINS) + 1
    for res in RESOLUTIONS:
        lab, comms, q = communities(g, res)
        sizes = sorted((len(c) for c in comms), reverse=True)
        if res == RESOLUTIONS[0]:
            with open(out / f"communities_r{res}.csv", "w", newline="", encoding="utf-8") as fh:
                wr = csv.writer(fh); wr.writerow(["concept", "community", "degree"])
                for i in range(g.n):
                    wr.writerow([g.display[i], int(lab[i]), int(g.deg[i])])
        R = dict(communities=len(comms), modularity=round(q, 3), largest=sizes[:10],
                 share_in_10_largest=round(sum(sizes[:10]) / g.n, 3))

        # A. literature
        br = lab[u] != lab[v]
        rows, num, den = [], 0.0, 0.0
        rate = np.zeros((nb, 2)); share_bridge = np.zeros(nb)
        for b in range(nb):
            s = bin_lit == b
            W = w[s].sum()
            n1, n0 = w[s & br].sum(), w[s & ~br].sum()
            a1, a0 = (w * y)[s & br].sum(), (w * y)[s & ~br].sum()
            r1, r0 = (a1 / n1 if n1 else np.nan), (a0 / n0 if n0 else np.nan)
            rate[b] = [r0, r1]; share_bridge[b] = n1 / W if W else np.nan
            if W:
                num += a1 * n0 / W; den += a0 * n1 / W
            rows.append(dict(bin=b, share_bridge=round(float(share_bridge[b]), 3), rate_within=float(r0),
                             rate_bridge=float(r1), ratio=round(float(r1 / r0), 3) if r0 else None,
                             new_links=int(y[s].sum())))
        R["literature"] = dict(mh_rate_ratio=round(num / den, 3) if den else None,
                               share_bridge_unconnected=round(float(w[br].sum() / w.sum()), 3),
                               share_bridge_new_links=round(float(y[br].sum() / y.sum()), 3), by_bin=rows)

        # B. hypotheses
        for p in hp:
            p["bridge"] = int(lab[p["u"]] != lab[p["v"]])
        cfgs = {}
        for cfg in sorted(hp_cfg):
            ps = [p for p in hp if p["config"] == cfg]
            obs = np.mean([p["bridge"] for p in ps]); exp = np.mean([share_bridge[p["bin"]] for p in ps])
            cfgs[cfg] = dict(pairs=len(ps), share_bridge=round(float(obs), 3), expected_same_aa=round(float(exp), 3),
                             ratio=round(float(obs / exp), 3) if exp else None)
        conf = {}
        for k, name in ((1, "bridge"), (0, "within")):
            ps = [p for p in hp if p["bridge"] == k]
            if ps:
                obs = np.mean([p["confirmed"] for p in ps]); exp = np.mean([rate[p["bin"], k] for p in ps])
                conf[name] = dict(pairs=len(ps), confirmed=round(float(obs), 4),
                                  expected_literature_same_aa=round(float(exp), 4),
                                  ratio=round(float(obs / exp), 2) if exp else None)
        R["hypotheses"] = dict(by_config=cfgs, confirmation=conf)

        # C. graph effect on the share of bridge pairs
        byq = defaultdict(lambda: defaultdict(list))
        for p in hp:
            byq[p["config"]][p["qid"]].append(p["bridge"])
        rng = np.random.default_rng(5)
        cres, ps_ = [], []
        for A_, B_ in CONTRASTS:
            qs = sorted(set(byq[A_]) & set(byq[B_]))
            if not qs:
                continue

            def share(cfg, qsel):
                x = [b for q_ in qsel for b in byq[cfg][q_]]
                return np.mean(x) if x else np.nan
            d = share(A_, qs) - share(B_, qs)
            bs = []
            for _ in range(2000):
                qq = rng.choice(qs, len(qs), replace=True)
                bs.append(share(A_, qq) - share(B_, qq))
            bs = np.array(bs); bs = bs[~np.isnan(bs)]
            p_ = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
            cres.append(dict(contrast=f"{A_} - {B_}", diff=round(float(d), 3),
                             ci95=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                             p=round(float(p_), 4), questions=len(qs)))
            ps_.append(p_)
        for c, h in zip(cres, holm(ps_)):
            c["holm"] = round(h, 4)
        R["graph_effect"] = cres
        summary["by_resolution"][str(res)] = R

        print(f"\n== Louvain resolution {res}: {len(comms)} communities, modularity {q:.3f}, "
              f"10 largest hold {R['share_in_10_largest']:.0%} of concepts  [{time.time() - t0:.0f} s]")
        L = R["literature"]
        print(f"A. literature: bridge pairs are {L['share_bridge_unconnected']:.0%} of unconnected pairs and "
              f"{L['share_bridge_new_links']:.0%} of new links; rate ratio bridge/within at equal Adamic-Adar "
              f"(Mantel-Haenszel) {L['mh_rate_ratio']}")
        if res == RESOLUTIONS[0]:
            print(f"   {'AA bin':>6s} {'bridge share':>12s} {'rate within':>12s} {'rate bridge':>12s} {'ratio':>6s} {'new links':>9s}")
            for r_ in L["by_bin"]:
                print(f"   {r_['bin']:6d} {r_['share_bridge']:12.3f} {r_['rate_within']:12.2e} {r_['rate_bridge']:12.2e} "
                      f"{(r_['ratio'] or float('nan')):6.2f} {r_['new_links']:9d}")
            print(f"B. hypotheses: {'config':26s} {'pairs':>6s} {'bridge':>7s} {'expected':>8s} {'ratio':>6s}")
            for cfg, c in cfgs.items():
                print(f"   {'':13s}{cfg:26s} {c['pairs']:6d} {c['share_bridge']:7.3f} {c['expected_same_aa']:8.3f} "
                      f"{(c['ratio'] or float('nan')):6.2f}")
            for k, c in conf.items():
                print(f"   confirmed, {k:7s} pairs: {c['confirmed']:.4f} (n={c['pairs']}); literature at the same "
                      f"Adamic-Adar and status {c['expected_literature_same_aa']:.4f}; ratio {c['ratio']}")
        for c in cres:
            print(f"C. {c['contrast']:52s} {c['diff']:+.3f}  {c['ci95']}  p={c['p']:.4f}  Holm={c['holm']:.4f}")

    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(f"\nwritten: {out}/summary.json, communities_r{RESOLUTIONS[0]}.csv  [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
