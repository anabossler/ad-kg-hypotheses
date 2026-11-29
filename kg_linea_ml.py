#!/usr/bin/env python3
"""Exploratory, post hoc (not in PROTOCOL_v2): machine-learning baselines that predict the direction of an experimental
comparison from the OTHER studies of the database, without reading any hypothesis (no model calls, no cost).

Training data: every clear within-study comparison of the known studies, built with the checker's own rules
(kg_checker: treatment family vs control, temperature regime vs the other, Spearman correlation of a design variable
with an outcome), per study and substrate class. Features: test type, factor (treatment family, regime or design
variable), outcome variable, substrate class. Label: the data direction (+ or -); correlations only if p < --alpha.
Validation: leave one study out (a study's own comparisons never train the prediction for it).

Baselines:
  always_plus     always "increases"
  majority_vt     majority direction of the same outcome and test type in the other studies (as kg_protocolo.py)
  backoff         majority of the most specific feature combination with >= --min-n training comparisons:
                  (type, factor, outcome, class) -> (type, factor, outcome) -> (type, factor) -> (type, outcome) -> all
  logistic        L2 logistic regression on one-hot features and the interactions factor x outcome and factor x class

Reported: (1) leave-one-study-out accuracy of each baseline over all clear database comparisons; (2) on the units of the
primary analysis (direct + indirect, rules of kg_protocolo.py), each configuration's agreement minus the baseline's,
with the crossed bootstrap over studies and questions. For correlation units the design variable is recovered by
anchoring each claim's factor phrase, as the checker does.

    python3 kg_linea_ml.py
Writes <out>/ml_baseline.json.
"""
import argparse
import json
import math
import re
from argparse import Namespace
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import kg_evidencia as E
import kg_protocolo as P


# ---------------------------------------------------------------- training comparisons from the database
def db_comparisons(cdb, K, alpha):
    rows = []
    for sid, rs in cdb.by_study.items():
        groups = defaultdict(list)
        for r in rs:
            groups[r["cls"]].append(r)
        for cls, gr in groups.items():
            for code in sorted({c for r in gr for c in r["vals"]} & K.OUTCOME):
                have = [r for r in gr if code in r["vals"]]
                ctl = [r for r in have if re.search(K.CONTROL, r["text"])]
                for fam, _, pat in K.TREATMENT_FAMILIES:
                    t = [r["vals"][code] for r in have if re.search(pat, r["text"])]
                    c = [r["vals"][code] for r in ctl if not re.search(pat, r["text"])]
                    if t and c:
                        v = K.diff_vote(code, t, c)[0]
                        if v:
                            rows.append(dict(study=sid, type="treatment", factor=fam, outcome=code, cls=cls, sign=v))
                for reg, oth in K.TEMP_OTHER.items():
                    t = [r["vals"][code] for r in have if r["temp"].startswith(reg)]
                    u = [r["vals"][code] for r in have if r["temp"].startswith(oth)]
                    if t and u:
                        v = K.diff_vote(code, t, u)[0]
                        if v:
                            rows.append(dict(study=sid, type="temperature_regime", factor=reg, outcome=code, cls=cls, sign=v))
                for x in sorted(K.DESIGN):
                    pts = [(r["vals"][x], r["vals"][code]) for r in have if x in r["vals"]]
                    if len(pts) >= 4 and len({p[0] for p in pts}) >= 3:
                        rho = K.spearman([p[0] for p in pts], [p[1] for p in pts])
                        if rho is not None and abs(rho) >= 0.3 and E.spearman_p(rho, len(pts)) < alpha:
                            rows.append(dict(study=sid, type="correlation", factor=x, outcome=code, cls=cls,
                                             sign=1 if rho > 0 else -1))
    return rows


# ---------------------------------------------------------------- models
def maj(signs):
    c = Counter(signs)
    return 1 if c[1] > c[-1] else -1 if c[-1] > c[1] else 0


def backoff_predict(train, f, min_n):
    keys = [("type", "factor", "outcome", "cls"), ("type", "factor", "outcome"), ("type", "factor"), ("type", "outcome")]
    for ks in keys:
        s = [t["sign"] for t in train if all(t[k] == f[k] for k in ks)]
        if len(s) >= min_n and maj(s):
            return maj(s)
    return maj([t["sign"] for t in train]) or 1


def feats(d):
    return [f"t={d['type']}|{d['factor']}", f"o={d['outcome']}", f"c={d['cls']}", f"to={d['type']}|{d['factor']}|{d['outcome']}",
            f"tc={d['type']}|{d['factor']}|{d['cls']}", f"ty={d['type']}"]


def logistic_fit(train, l2=1.0, iters=300, lr=0.5):
    vocab = {}
    for t in train:
        for k in feats(t):
            vocab.setdefault(k, len(vocab))
    X = np.zeros((len(train), len(vocab) + 1))
    X[:, -1] = 1
    for i, t in enumerate(train):
        for k in feats(t):
            X[i, vocab[k]] = 1
    y = np.array([1.0 if t["sign"] == 1 else 0.0 for t in train])
    w = np.zeros(X.shape[1])
    reg = np.full(X.shape[1], l2)
    reg[-1] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) / len(y) + reg * w / len(y)
        w -= lr * g
    return vocab, w


def logistic_predict(model, f):
    vocab, w = model
    z = w[-1] + sum(w[vocab[k]] for k in feats(f) if k in vocab)
    return 1 if z >= 0 else -1


def predict_all(train_by_study, f, study, min_n, cache):
    train = [t for s, ts in train_by_study.items() if s != study for t in ts]
    if study not in cache:
        cache[study] = logistic_fit(train)
    return dict(always_plus=1,
                majority_vt=maj([t["sign"] for t in train if t["type"] == f["type"] and t["outcome"] == f["outcome"]]),
                backoff=backoff_predict(train, f, min_n),
                logistic=logistic_predict(cache[study], f))


# ---------------------------------------------------------------- units of the primary analysis with their features
def unit_features(rows, cdb, A, alpha):
    """unit key (study, variable, test, body) -> feature dict, from the claims that produced it"""
    F = defaultdict(Counter)
    for r in rows:
        if r["_status"] != "checked" or P.level_kind(r["_level"]) not in ("direct", "indirect"):
            continue
        if not E.claim_sign(r["direction"]):
            continue
        lvl = r["_level"]
        if lvl.startswith("class:"):
            cls = lvl[6:]
        else:
            ids = cdb.substrate_ids(r["substrate"]) if r["substrate"] else set()
            cls = Counter(cdb.subs[i]["cls"] for i in ids).most_common(1)[0][0] if ids else "unknown"
        test = r["_test"]
        factor = None
        if test == "correlation":
            fn = cdb.normalize_phrase(r["factor"])
            an = cdb.anchor_phrase(fn, r["factor_kind"])
            factor = cdb.var_of(an, fn)[0] if "variable" in an else None
        for v in E.parse_votes(r["_details"]):
            if not E.clear_alpha(v, alpha):
                continue
            body = v["body"]
            if test == "treatment":
                factor = body.split(":")[0].strip()
            elif test == "temperature_regime":
                factor = body.split()[0].strip()
            if factor:
                F[(v["study"], r["variable"], test, body)][(test, factor, r["variable"], cls)] += 1
    return {k: dict(zip(("type", "factor", "outcome", "cls"), c.most_common(1)[0][0])) for k, c in F.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="../agriwaste_derivadas_20260919.db")
    ap.add_argument("--heldout", default="heldout.txt")
    ap.add_argument("--dirs", nargs="*", default=["agentes_v5", "agentes_v4", "agentes_v3", "agentes_v2"])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--min-n", type=int, default=3)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--out", default="exploratorio")
    a = ap.parse_args()
    import kg_agentes as A
    import kg_checker as K
    from kg_checker import CheckDB

    cdb = CheckDB(a.db, a.heldout, verbose=False)
    comp = db_comparisons(cdb, K, a.alpha)
    by_study = defaultdict(list)
    for c in comp:
        by_study[c["study"]].append(c)
    print(f"{len(comp)} clear database comparisons (study x class) from {len(by_study)} studies: "
          f"{dict(Counter(c['type'] for c in comp))}")
    models = ["always_plus", "majority_vt", "backoff", "logistic"]
    cache = {}

    # 1. leave-one-study-out accuracy over the database comparisons
    hit = {m: Counter() for m in models}
    tot = Counter()
    for c in comp:
        p = predict_all(by_study, c, c["study"], a.min_n, cache)
        tot["all"] += 1
        tot[c["type"]] += 1
        for m in models:
            ok = p[m] == c["sign"]
            hit[m]["all"] += ok
            hit[m][c["type"]] += ok
    acc = {m: {k: round(hit[m][k] / tot[k], 3) for k in tot} for m in models}
    print("\nleave-one-study-out accuracy on the database comparisons (n per type: " + str(dict(tot)) + ")")
    for m in models:
        print(f"  {m:12s} " + "  ".join(f"{k} {v:.3f}" for k, v in acc[m].items()))

    # 2. on the units of the primary analysis
    rows, src = P.load(Namespace(source="known", dirs=a.dirs), P.ALL)
    U = P.build_units(rows, ("direct", "indirect"), a.alpha)
    P.add_majority_baseline(U)
    feat = unit_features(rows, cdb, A, a.alpha)
    qs = sorted({r["qid"] for r in rows})
    studies = sorted({u["study"] for c in U for u in U[c].values()})
    sidx, qidx = {s: i for i, s in enumerate(studies)}, {q: i for i, q in enumerate(qs)}
    sid_of = {}
    for s in cdb.by_study:
        sid_of[cdb.studies[s]["key"]] = s
    rng = np.random.default_rng(a.seed)
    Ms = rng.multinomial(len(studies), [1 / len(studies)] * len(studies), size=a.boot).astype(np.float64)
    Mq = rng.multinomial(len(qs), [1 / len(qs)] * len(qs), size=a.boot).astype(np.float64)
    one_s, one_q = np.ones((1, len(studies))), np.ones((1, len(qs)))
    pred = {}
    missing = 0
    for c in U:
        for k, u in U[c].items():
            if k in pred:
                continue
            f = feat.get(k)
            if f is None:
                missing += 1
                pred[k] = None
                continue
            pred[k] = predict_all(by_study, f, sid_of.get(u["study"], u["study"]), a.min_n, cache)
    nun = len(pred)
    print(f"\nprimary units: {nun} distinct, {missing} without recoverable features (left out of the baseline rows)")
    res = dict(note="exploratory, post hoc; not part of PROTOCOL_v2", alpha=a.alpha, min_n=a.min_n, boot=a.boot, seed=a.seed,
               db_comparisons=len(comp), db_studies=len(by_study), by_type=dict(tot), loso_accuracy=acc,
               primary_units=nun, units_without_features=missing, configs={})
    print(f"\n{'config':19s} {'units':>5s} {'agree':>6s}   " +
          "   ".join(f"{m}: base / agree-base (95% CI)" for m in models[1:]))
    for c in P.ALL:
        r = {}
        line = []
        for m in models[1:]:
            V = {k: dict(u, maj=(pred.get(k) or {}).get(m, 0) or 0) for k, u in U.get(c, {}).items()}
            C = P.Config(V, sidx, qidx)
            pt = {k2: float(v[0]) for k2, v in C.stats(one_s, one_q).items()}
            B = defaultdict(list)
            for i in range(0, a.boot, a.chunk):
                for k2, v in C.stats(Ms[i:i + a.chunk], Mq[i:i + a.chunk]).items():
                    B[k2].append(v)
            B = {k2: np.concatenate(v) for k2, v in B.items()}
            d = 100 * (B["agree_m"] - B["maj"])
            r[m] = dict(baseline=round(pt["maj"], 3) if not math.isnan(pt["maj"]) else None,
                        agree_on_same_units=round(pt["agree_m"], 3) if not math.isnan(pt["agree_m"]) else None,
                        diff_points=None if math.isnan(pt["maj"]) else round(100 * (pt["agree_m"] - pt["maj"]), 1),
                        diff_ci95=P.ci(d, 1), units=int(((C.maj != 0) & (C.dir != 0)).sum()))
            line.append(f"{r[m]['baseline']} / {r[m]['diff_points']} {r[m]['diff_ci95']}")
            agree = pt["agree"]
        res["configs"][c] = dict(agree=round(agree, 3) if not math.isnan(agree) else None, **r)
        print(f"{c:19s} {len(U.get(c, {})):5d} {P.f3(agree)}   " + "   ".join(line))
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    json.dump(P.clean(res), open(out / "ml_baseline.json", "w", encoding="utf-8"), indent=1)
    print(f"\nwritten: {out}/ml_baseline.json")


if __name__ == "__main__":
    main()
