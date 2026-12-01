#!/usr/bin/env python3
"""Experiment III, step 4: temporal link prediction on concept co-occurrence graphs (PROTOCOL_v4, section 6).

Three prediction steps, each using only works published up to its cutoff to build the graph and every feature:
  train       graph <= 2019  ->  new links in 2020-2022
  validation  graph <= 2022  ->  new links in 2023-2024
  test        graph <= 2024  ->  new links in 2025-2026   (evaluated once, at the end)

Concepts (section 4): traced, not generic, valid category; abbreviations mapped with synonyms_v4.tsv, then names that
differ only in spaces or hyphens merged. Nodes: concepts in >= 2 works up to the cutoff. Edges: co-occurrence in an
abstract up to the cutoff. A new link: both concepts are nodes, never co-occur up to the cutoff, co-occur in >= t works
of the target period (t = 1 main, t = 2 robustness; pairs with 0 < count < t are left out of both classes).

Evaluation (clarification 1 in PROTOCOL_v4): all positive pairs plus a uniform random sample of negative pairs
(unconnected, never linked in the target period); negatives carry the weight (all negatives / sampled negatives), so
average precision, precision@k and recall@k estimate the values over every unconnected pair; AUC-ROC is unaffected by
the weighting. Ties in a score are broken at random with a fixed seed.

Predictors: common neighbours, Adamic-Adar, Jaccard, preferential attachment, DeepWalk embedding cosine (node2vec with
p = q = 1; gensim), and gradient boosting on all features plus node frequency and recent growth. Gradient boosting:
trained on the train step, hyperparameters chosen by average precision on the validation step, refitted on train +
validation, applied once to the test step.

Usage:
  python3 kg_enlaces.py                      # all works
  python3 kg_enlaces.py --no-reviews         # sensitivity analysis without reviews
Outputs in --out (default enlaces/ or enlaces_noreview/): summary.json, metrics.csv, graph_<cutoff>.pkl
"""
import argparse
import csv
import json
import math
import pickle
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kg_conceptos import GENERIC, norm_name, spelling_key  # noqa: E402

STEPS = [("train", 2019, (2020, 2022)), ("validation", 2022, (2023, 2024)), ("test", 2024, (2025, 2027))]
KS = (100, 1000, 10000)


# ------------------------------------------------------------------ concepts
def load_synonyms(path):
    m = {}
    for line in open(path, encoding="utf-8"):
        if line.strip() and not line.startswith("#"):
            a, b = line.rstrip("\n").split("\t")
            m[norm_name(a)] = norm_name(b)
    return m


def load_works(path, synonyms, no_reviews):
    """returns list of (year, is_review, set of concept keys) and key -> display name, key -> majority category"""
    raw, surface, cats = [], defaultdict(Counter), defaultdict(Counter)
    stats = Counter()
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        stats["works"] += 1
        if no_reviews and r.get("is_review"):
            stats["reviews left out"] += 1; continue
        if not r["concepts"]:
            stats["works without concepts"] += 1; continue
        keys = set()
        for c in r["concepts"]:
            stats["concepts"] += 1
            if not c.get("traced"):
                stats["dropped: evidence not traced"] += 1; continue
            if c["category"].startswith("invalid"):
                stats["dropped: invalid category"] += 1; continue
            name = synonyms.get(c["name"], c["name"])
            if name in GENERIC or c.get("generic"):
                stats["dropped: generic"] += 1; continue
            k = spelling_key(name)
            if not k:
                continue
            keys.add(k)
            surface[k][name] += 1
            cats[k][c["category"]] += 1
        if keys:
            raw.append((min(r["year"], 2027), bool(r.get("is_review")), keys))
    display = {k: v.most_common(1)[0][0] for k, v in surface.items()}
    stats["distinct concepts"] = len(display)
    return raw, display, cats, stats


# ------------------------------------------------------------------ graph up to a cutoff
class Graph:
    def __init__(self, works, cutoff, cats):
        before = [w for w in works if w[0] <= cutoff]
        freq = Counter(k for _, _, ks in before for k in ks)
        recent = Counter(k for y, _, ks in before if y > cutoff - 3 for k in ks)
        self.nodes = sorted(k for k, c in freq.items() if c >= 2)
        self.idx = {k: i for i, k in enumerate(self.nodes)}
        n = len(self.nodes)
        self.n = n
        keys = []                               # pair (u < v) encoded as u * n + v
        for _, _, ks in before:
            ids = np.array(sorted(self.idx[k] for k in ks if k in self.idx), dtype=np.int64)
            if len(ids) > 1:
                a, b = np.triu_indices(len(ids), 1)
                keys.append(ids[a] * n + ids[b])
        self.ever = np.unique(np.concatenate(keys)) if keys else np.zeros(0, dtype=np.int64)
        u, v = self.ever // n, self.ever % n
        self.A = sp.csr_matrix((np.ones(2 * len(u), dtype=np.float32), (np.r_[u, v], np.r_[v, u])), shape=(n, n))
        self.deg = np.asarray(self.A.sum(axis=1)).ravel()
        with np.errstate(divide="ignore"):
            self.aa_w = np.where(self.deg >= 2, 1.0 / np.log(np.maximum(self.deg, 2)), 0.0)
        self.freq = np.array([freq[k] for k in self.nodes], dtype=float)
        self.recent = np.array([recent[k] for k in self.nodes], dtype=float)
        self.cat = [cats[k].most_common(1)[0][0] for k in self.nodes]
        self.cutoff = cutoff
        self.emb = None

    def embed(self, dim=64, walks=10, length=40, seed=7):
        try:
            from gensim.models import Word2Vec
        except ImportError:
            sys.exit("gensim is needed for the embeddings: pip install gensim")
        rng = random.Random(seed)
        A = self.A
        nbrs = [A.indices[A.indptr[i]:A.indptr[i + 1]] for i in range(A.shape[0])]
        corpus = []
        for _ in range(walks):
            order = list(range(A.shape[0])); rng.shuffle(order)
            for s in order:
                w, cur = [str(s)], s
                for _ in range(length - 1):
                    nb = nbrs[cur]
                    if len(nb) == 0:
                        break
                    cur = int(nb[rng.randrange(len(nb))]); w.append(str(cur))
                corpus.append(w)
        model = Word2Vec(corpus, vector_size=dim, window=5, min_count=1, sg=1, negative=5, epochs=2,
                         workers=1, seed=seed)
        E = np.zeros((A.shape[0], dim), dtype=np.float32)
        for i in range(A.shape[0]):
            E[i] = model.wv[str(i)]
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
        self.emb = E

    def features(self, u, v, batch=50000):
        out = []
        for s in range(0, len(u), batch):
            uu, vv = u[s:s + batch], v[s:s + batch]
            M = self.A[uu].multiply(self.A[vv])
            cn = np.asarray(M.sum(axis=1)).ravel()
            aa = np.asarray(M @ self.aa_w).ravel()
            du, dv = self.deg[uu], self.deg[vv]
            jac = cn / np.maximum(du + dv - cn, 1)
            pa = np.log1p(du * dv)
            fu, fv = self.freq[uu], self.freq[vv]
            gu = self.recent[uu] / np.maximum(fu, 1); gv = self.recent[vv] / np.maximum(fv, 1)
            emb = np.einsum("ij,ij->i", self.emb[uu], self.emb[vv]) if self.emb is not None else np.zeros(len(uu))
            same = np.array([self.cat[a] == self.cat[b] for a, b in zip(uu, vv)], dtype=float)
            out.append(np.column_stack([cn, aa, jac, pa, np.minimum(du, dv), np.maximum(du, dv),
                                        np.log1p(np.minimum(fu, fv)), np.log1p(np.maximum(fu, fv)),
                                        np.minimum(gu, gv), np.maximum(gu, gv), emb, same]))
        return np.vstack(out)


FEATURES = ["common_neighbours", "adamic_adar", "jaccard", "pref_attachment", "deg_min", "deg_max",
            "freq_min", "freq_max", "growth_min", "growth_max", "embedding_cosine", "same_category"]
HEURISTICS = {"common_neighbours": 0, "adamic_adar": 1, "jaccard": 2, "pref_attachment": 3, "embedding_cosine": 10}


# ------------------------------------------------------------------ targets and evaluation set
def targets(g, works, lo, hi):
    """unconnected node pairs that co-occur in the target period: keys, number of works, first year"""
    n, keys, years = g.n, [], []
    for y, _, ks in works:
        if lo <= y <= hi:
            ids = np.array(sorted(g.idx[k] for k in ks if k in g.idx), dtype=np.int64)
            if len(ids) > 1:
                a, b = np.triu_indices(len(ids), 1)
                keys.append(ids[a] * n + ids[b]); years.append(np.full(len(a), y))
    if not keys:
        return dict(keys=np.zeros(0, dtype=np.int64), count=np.zeros(0), first=np.zeros(0))
    k, yr = np.concatenate(keys), np.concatenate(years)
    new = ~np.isin(k, g.ever)
    k, yr = k[new], yr[new]
    order = np.lexsort((yr, k))
    k, yr = k[order], yr[order]
    uk, start, count = np.unique(k, return_index=True, return_counts=True)
    return dict(keys=uk, count=count, first=yr[start])


def eval_set(g, tg, t, n_neg, seed):
    n = g.n
    pos = tg["keys"][tg["count"] >= t]
    first_pos = tg["first"][tg["count"] >= t]
    total_pairs = n * (n - 1) // 2
    n_negatives = total_pairs - len(g.ever) - len(tg["keys"])
    want = min(n_neg, n_negatives)
    rng = np.random.default_rng(seed)
    neg = np.zeros(0, dtype=np.int64)
    while len(neg) < want:
        need = int((want - len(neg)) * 1.3) + 1000
        a = rng.integers(0, n, need); b = rng.integers(0, n, need)
        lo_, hi_ = np.minimum(a, b), np.maximum(a, b)
        k = (lo_ * n + hi_)[lo_ != hi_]
        k = k[~np.isin(k, g.ever) & ~np.isin(k, tg["keys"])]
        neg = np.unique(np.r_[neg, k])
    neg = np.random.default_rng(seed + 1).permutation(neg)[:want]
    keys = np.r_[pos, neg]
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    w = np.r_[np.ones(len(pos)), np.full(len(neg), n_negatives / max(1, len(neg)))]
    first = np.r_[first_pos, np.zeros(len(neg))]
    return keys // n, keys % n, y, w, first, dict(nodes=n, edges=int(len(g.ever)), positives=int(len(pos)),
                                                  negatives_total=int(n_negatives), negatives_sampled=int(len(neg)),
                                                  negative_weight=round(n_negatives / max(1, len(neg)), 1),
                                                  positive_rate=len(pos) / max(1, len(pos) + n_negatives))


def metrics(score, y, w, seed=11):
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(score)), -score))   # by score, ties at random
    ys, ws = y[order], w[order]
    cw = np.cumsum(ws); cp = np.cumsum(ys); P = ys.sum()
    out = dict(auc=round(float(roc_auc_score(y, score)), 4),
               ap=round(float(average_precision_score(y, score, sample_weight=w)), 5))
    for k in KS:
        i = int(np.searchsorted(cw, k))
        i = min(i, len(cw) - 1)
        out[f"p@{k}"] = round(float(cp[i] / max(cw[i], 1)), 4)
        out[f"r@{k}"] = round(float(cp[i] / max(P, 1)), 4)
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concepts", default="conceptos/concepts.jsonl")
    ap.add_argument("--synonyms", default="synonyms_v4.tsv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-reviews", action="store_true")
    ap.add_argument("--negatives", type=int, default=2_000_000)
    ap.add_argument("--no-embeddings", action="store_true", help="skip DeepWalk (quick check only)")
    ap.add_argument("--seed", type=int, default=20261201)
    a = ap.parse_args()
    out = Path(a.out or ("enlaces_noreview" if a.no_reviews else "enlaces")); out.mkdir(exist_ok=True)
    t0 = time.time()

    works, display, cats, stats = load_works(a.concepts, load_synonyms(a.synonyms), a.no_reviews)
    print(json.dumps(dict(stats), indent=1), flush=True)

    steps = {}
    for name, cutoff, (lo, hi) in STEPS:
        g = Graph(works, cutoff, cats)
        if not a.no_embeddings:
            g.embed(seed=a.seed)
        tg = targets(g, works, lo, hi)
        steps[name] = dict(graph=g, tg=tg, lo=lo, hi=hi)
        pickle.dump(dict(nodes=g.nodes, display=[display[k] for k in g.nodes], cat=g.cat, A=g.A, freq=g.freq,
                         recent=g.recent, emb=g.emb, cutoff=cutoff), open(out / f"graph_{cutoff}.pkl", "wb"))
        print(f"{name}: graph <= {cutoff}: {len(g.nodes)} nodes, {len(g.ever)} edges; "
              f"pairs first linked in {lo}-{min(hi, 2026)}: {len(tg['keys'])} (>=2 works: {int((tg['count'] >= 2).sum())})"
              f"  [{time.time() - t0:.0f} s]", flush=True)

    summary = dict(settings=dict(no_reviews=a.no_reviews, negatives=a.negatives, seed=a.seed,
                                 embeddings=not a.no_embeddings), corpus=dict(stats), results={})
    rows = []
    for t in (1, 2):
        sets = {}
        for name, s in steps.items():
            u, v, y, w, first, info = eval_set(s["graph"], s["tg"], t, a.negatives, a.seed + t)
            X = s["graph"].features(u, v)
            sets[name] = dict(u=u, v=v, y=y, w=w, X=X, first=first, info=info)
        # supervised: tune on validation, refit on train + validation, test once
        grid = [dict(learning_rate=lr, max_depth=d, max_iter=300) for lr in (0.05, 0.1) for d in (3, 6)]
        rng = np.random.default_rng(a.seed)

        def training(names):
            Xs, ys = [], []
            for nm in names:
                S = sets[nm]
                pos = np.where(S["y"] == 1)[0]; neg = np.where(S["y"] == 0)[0]
                neg = rng.choice(neg, min(len(neg), 20 * max(1, len(pos))), replace=False)
                idx = np.r_[pos, neg]
                Xs.append(S["X"][idx]); ys.append(S["y"][idx])
            return np.vstack(Xs), np.r_[tuple(ys)]

        Xtr, ytr = training(["train"])
        tuning = []
        for params in grid:
            m = HistGradientBoostingClassifier(random_state=a.seed, **params).fit(Xtr, ytr)
            S = sets["validation"]
            tuning.append((metrics(m.predict_proba(S["X"])[:, 1], S["y"], S["w"])["ap"], params))
        best = max(tuning, key=lambda x: x[0])[1]
        Xtv, ytv = training(["train", "validation"])
        final = HistGradientBoostingClassifier(random_state=a.seed, **best).fit(Xtv, ytv)
        early = HistGradientBoostingClassifier(random_state=a.seed, **best).fit(Xtr, ytr)

        res = {}
        for name, S in sets.items():
            r = dict(info=S["info"])
            for h, j in HEURISTICS.items():
                if a.no_embeddings and h == "embedding_cosine":
                    continue
                r[h] = metrics(S["X"][:, j], S["y"], S["w"])
            model = final if name == "test" else early
            score = model.predict_proba(S["X"])[:, 1]
            r["gradient_boosting"] = metrics(score, S["y"], S["w"])
            if name == "test":
                # recall by year of first co-occurrence, and AUC by category pair (gradient boosting)
                g = steps[name]["graph"]
                yrs = S["first"]
                by_year = {}
                for yr in sorted(set(yrs[S["y"] == 1])):
                    keep = (S["y"] == 0) | (yrs == yr)
                    by_year[int(yr)] = metrics(score[keep], S["y"][keep], S["w"][keep])
                r["gradient_boosting_by_first_year"] = by_year
                cp = np.array(["|".join(sorted((g.cat[x], g.cat[z]))) for x, z in zip(S["u"], S["v"])])
                groups = Counter(cp[S["y"] == 1]).most_common(10)
                r["gradient_boosting_auc_by_category_pair"] = {
                    k: dict(positives=int(c), auc=round(float(roc_auc_score(S["y"][cp == k], score[cp == k])), 3))
                    for k, c in groups if len(set(S["y"][cp == k])) == 2}
            res[name] = r
            for meth, m in r.items():
                if isinstance(m, dict) and "auc" in m:
                    rows.append(dict(threshold=t, step=name, method=meth, **m))
        res["gradient_boosting_tuning"] = [dict(ap_validation=s, **p) for s, p in tuning]
        res["gradient_boosting_chosen"] = best
        res["gradient_boosting_importance_note"] = FEATURES
        summary["results"][f"new_link_threshold_{t}"] = res

    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(out / "metrics.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    for t in (1, 2):
        res = summary["results"][f"new_link_threshold_{t}"]
        print(f"\n===== new link = co-occurrence in >= {t} work(s) of the target period"
              f"{' (no reviews)' if a.no_reviews else ''}")
        for name in ("train", "validation", "test"):
            i = res[name]["info"]
            lab = name + (" (gradient boosting in-sample)" if name == "train" else "")
            print(f"{lab} nodes {i['nodes']}, edges {i['edges']}, positives {i['positives']}, "
                  f"unconnected pairs {i['negatives_total']}, base rate {i['positive_rate']:.2e}")
            for meth in list(HEURISTICS) + ["gradient_boosting"]:
                if meth in res[name]:
                    m = res[name][meth]
                    print(f"   {meth:20s} AUC {m['auc']:.3f}  AP {m['ap']:.4f}  " +
                          "  ".join(f"P@{k} {m[f'p@{k}']:.3f} R@{k} {m[f'r@{k}']:.4f}" for k in KS))
        print("   gradient boosting chosen on validation:", res["gradient_boosting_chosen"])
        print("   test, by year of first co-occurrence:",
              {y: (m["auc"], m["r@1000"]) for y, m in res["test"]["gradient_boosting_by_first_year"].items()})
    print(f"\nwritten: {out}/summary.json, metrics.csv, graph_*.pkl  [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
