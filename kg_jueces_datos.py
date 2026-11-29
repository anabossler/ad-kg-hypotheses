#!/usr/bin/env python3
"""Exploratory, post hoc (not in PROTOCOL_v2): do the blind judges' scores predict agreement with the measured data?

Per hypothesis: the mean of the judges (only hypotheses scored by every judge; "useful" yes = 1, no = 0), joined to
the claims extracted from that hypothesis (id = qid-config-r<run>-h<h>; the 0/1 base of h is detected and reported).
Outcomes per hypothesis, from the checker output already in claims.csv (no new checks, no model calls):
  any_testable   1 if at least one claim got a verdict on the database (supported, contradicted, mixed, no_effect)
  sup_share      supported / (supported + contradicted) over its claims (hypotheses with a decided claim)
  vote_agree     share of its clear votes (direct + indirect level; correlation votes only if p < --alpha) whose sign
                 is the claimed direction (hypotheses with a clear vote)
Statistics:
  * Spearman correlation between each judge criterion and each outcome, pooled over all configurations and within
    configuration (mean of the per-configuration correlations weighted by n, which removes differences between
    configurations); 95 % percentile intervals from a bootstrap over the questions.
  * sup_share and vote_agree by tertile of the judges' plausibility and specificity (claim- or vote-weighted).
  * Configuration level: mean judge score vs agreement of the confirmatory analysis (protocolo/summary.json, primary
    level set) and vs claim-level sup_share; Kendall tau over the configurations (descriptive, n <= 10).

    python3 kg_jueces_datos.py
Writes <out>/judges_vs_data.json and <out>/judges_vs_data_hypotheses.csv.
"""
import argparse
import csv
import json
import math
from argparse import Namespace
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import kg_evidencia as E
import kg_protocolo as P

CRIT = ["plausibility", "novelty", "specificity", "relevance", "useful"]
OUT = ["any_testable", "sup_share", "vote_agree"]
DECIDED = ("supported", "contradicted")
VERDICTS = ("supported", "contradicted", "mixed", "no_effect")


def rank(x):
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[o]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 5:
        return np.nan
    rx, ry = rank(x), rank(y)
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return np.nan
    return float(((rx - rx.mean()) * (ry - ry.mean())).mean() / (sx * sy))


def within(x, y, g):
    num = den = 0.0
    for k in np.unique(g):
        m = g == k
        r = spearman(x[m], y[m])
        n = int((~(np.isnan(x[m]) | np.isnan(y[m]))).sum())
        if not math.isnan(r):
            num += n * r
            den += n
    return num / den if den else np.nan


def kendall(a, b):
    n, s, t = len(a), 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            p = (a[i] - a[j]) * (b[i] - b[j])
            if p:
                s += 1 if p > 0 else -1
                t += 1
    return round(s / t, 3) if t else None


def pct(v):
    v = np.asarray([z for z in v if not math.isnan(z)])
    return [round(float(np.quantile(v, 0.025)), 3), round(float(np.quantile(v, 0.975)), 3)] if len(v) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default="agentes_v5/juez/scores.csv")
    ap.add_argument("--dirs", nargs="*", default=["agentes_v5", "agentes_v4", "agentes_v3", "agentes_v2"])
    ap.add_argument("--protocol", default="protocolo/summary.json")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--out", default="exploratorio")
    a = ap.parse_args()

    # judges: mean per hypothesis over judges, only hypotheses scored by every judge
    S = list(csv.DictReader(open(a.scores, encoding="utf-8")))
    judges = sorted({r["judge"] for r in S})
    by = defaultdict(dict)
    for r in S:
        by[r["id"]][r["judge"]] = r
    H = {}
    left = 0
    for iid, d in by.items():
        if len(d) < len(judges):
            left += 1
            continue
        r0 = next(iter(d.values()))
        h = dict(id=iid, qid=r0["qid"], config=r0["config"])
        for m in CRIT:
            vals = []
            for j in judges:
                v = str(d[j].get(m, "")).strip().lower()
                if m == "useful":
                    v = {"yes": "1", "no": "0", "true": "1", "false": "0"}.get(v, v)
                try:
                    vals.append(float(v))
                except ValueError:
                    pass
            h[m] = sum(vals) / len(vals) if vals else np.nan
        H[iid] = h
    configs = sorted({h["config"] for h in H.values()})
    print(f"judges {judges}; hypotheses scored by every judge: {len(H)} (left out {left}); configurations {configs}")

    # claims of those configurations (first directory that has a configuration wins, as in kg_protocolo.py)
    rows, src = P.load(Namespace(source="known", dirs=a.dirs), configs)
    best = None
    for off in (0, 1):
        keys = {f"{r['qid']}-{r['config']}-r{r['run']}-h{int(r['h']) + off}" for r in rows if str(r["h"]).strip().isdigit()}
        n = len(keys & set(H))
        if best is None or n > best[1]:
            best = (off, n)
    off = best[0]
    print(f"h offset {off}: {best[1]} judged hypotheses have claims")
    C = defaultdict(list)
    for r in rows:
        if str(r["h"]).strip().isdigit():
            C[f"{r['qid']}-{r['config']}-r{r['run']}-h{int(r['h']) + off}"].append(r)
    unknown = sum(1 for k in C if k not in H)
    match = {}
    for c in configs:
        ids = [i for i, h in H.items() if h["config"] == c]
        match[c] = dict(judged=len(ids), with_claims=sum(1 for i in ids if i in C), file=src.get(c, "MISSING"))
        print(f"  {c:19s} judged {match[c]['judged']:4d}  with claims {match[c]['with_claims']:4d}  {match[c]['file']}")
    print(f"  claim groups with no judged hypothesis: {unknown}")

    # outcomes per hypothesis
    for iid, h in H.items():
        cl = C.get(iid, [])
        v = Counter(r["_verdict"] for r in cl if r["_status"] == "checked")
        h["claims"] = len(cl)
        h["any_testable"] = 1.0 if any(v[k] for k in VERDICTS) else 0.0
        h["supported"], h["decided"] = v["supported"], v["supported"] + v["contradicted"]
        h["sup_share"] = h["supported"] / h["decided"] if h["decided"] else np.nan
        ok = tot = 0
        for r in cl:
            if r["_status"] != "checked" or P.level_kind(r["_level"]) not in ("direct", "indirect"):
                continue
            cs = E.claim_sign(r["direction"])
            if not cs:
                continue
            for vt in E.parse_votes(r["_details"]):
                if E.clear_alpha(vt, a.alpha):
                    tot += 1
                    ok += vt["sign"] == cs
        h["votes_ok"], h["votes"] = ok, tot
        h["vote_agree"] = ok / tot if tot else np.nan

    L = list(H.values())
    qs = sorted({h["qid"] for h in L})
    X = {m: np.array([h[m] for h in L], dtype=float) for m in CRIT + OUT}
    G = np.array([configs.index(h["config"]) for h in L])
    qi = {q: np.array([i for i, h in enumerate(L) if h["qid"] == q]) for q in qs}
    print(f"\nhypotheses: {len(L)}; with a testable claim {int(np.nansum(X['any_testable']))}; with a decided claim "
          f"{int((~np.isnan(X['sup_share'])).sum())}; with a clear direct/indirect vote {int((~np.isnan(X['vote_agree'])).sum())}")

    rng = np.random.default_rng(a.seed)
    draws = [np.concatenate([qi[q] for q in rng.choice(qs, len(qs))]) for _ in range(a.boot)]
    res = dict(note="exploratory, post hoc; not part of PROTOCOL_v2", judges=judges, h_offset=off, match=match,
               alpha=a.alpha, boot=a.boot, seed=a.seed, hypotheses=len(L), correlations={})
    print(f"\nSpearman, judge criterion vs outcome (95 % CI, bootstrap over {len(qs)} questions, {a.boot} resamples)")
    print(f"  {'criterion':13s} {'outcome':13s} {'pooled':>7s} {'95% CI':>17s}  {'within config':>13s} {'95% CI':>17s}")
    for m in CRIT:
        for o in OUT:
            pr, wr = spearman(X[m], X[o]), within(X[m], X[o], G)
            bp = [spearman(X[m][d], X[o][d]) for d in draws]
            bw = [within(X[m][d], X[o][d], G[d]) for d in draws]
            n = int((~(np.isnan(X[m]) | np.isnan(X[o]))).sum())
            res["correlations"][f"{m}~{o}"] = dict(n=n, pooled=round(pr, 3), pooled_ci95=pct(bp),
                                                   within_config=round(wr, 3), within_config_ci95=pct(bw))
            print(f"  {m:13s} {o:13s} {pr:+7.3f} {str(pct(bp)):>17s}  {wr:+13.3f} {str(pct(bw)):>17s}   n={n}")

    print("\nby tertile of the judges' score (pooled; claim-weighted supported/decided, vote-weighted agreement)")
    res["tertiles"] = {}
    for m in ("plausibility", "specificity", "novelty"):
        x = X[m]
        cut = np.nanquantile(x, [1 / 3, 2 / 3])
        t = np.where(x <= cut[0], 0, np.where(x <= cut[1], 1, 2))
        out = []
        for k in range(3):
            s = [h for h, tk in zip(L, t) if tk == k]
            sup, dec = sum(h["supported"] for h in s), sum(h["decided"] for h in s)
            vo, vt = sum(h["votes_ok"] for h in s), sum(h["votes"] for h in s)
            out.append(dict(tertile=k + 1, hypotheses=len(s), any_testable=round(sum(h["any_testable"] for h in s) / len(s), 3)
                            if s else None, decided=dec, sup_share=round(sup / dec, 3) if dec else None,
                            clear_votes=vt, vote_agree=round(vo / vt, 3) if vt else None))
        res["tertiles"][m] = dict(cuts=[round(float(c), 2) for c in cut], groups=out)
        print(f"  {m} (cuts {res['tertiles'][m]['cuts']}): " + "; ".join(
            f"T{g['tertile']} n={g['hypotheses']} testable {g['any_testable']} sup/dec {g['sup_share']} ({g['decided']})"
            f" votes {g['vote_agree']} ({g['clear_votes']})" for g in out))

    # configuration level
    agree = {}
    if Path(a.protocol).exists():
        js = json.load(open(a.protocol, encoding="utf-8"))
        for c, v in js.get("level_sets", {}).get("primary_direct_indirect", {}).get("configs", {}).items():
            if v.get("agree") is not None:
                agree[c] = v["agree"]
    cl = {}
    for c in configs:
        s = [h for h in L if h["config"] == c]
        sup, dec = sum(h["supported"] for h in s), sum(h["decided"] for h in s)
        cl[c] = dict(n=len(s), **{m: round(float(np.nanmean([h[m] for h in s])), 3) for m in CRIT},
                     sup_share=round(sup / dec, 3) if dec else None, protocol_agree=agree.get(c))
    print("\nconfiguration level (judge means; claim-level supported/decided; protocol agreement, direct+indirect)")
    for c, v in cl.items():
        print(f"  {c:19s} " + " ".join(f"{m[:5]} {v[m]:.2f}" for m in CRIT) +
              f"  sup/dec {v['sup_share']}  protocol {None if v['protocol_agree'] is None else round(v['protocol_agree'], 3)}")
    res["config_level"] = cl
    res["config_level_kendall"] = {}
    for m in CRIT:
        for o in ("sup_share", "protocol_agree"):
            cs = [c for c in configs if cl[c][o] is not None]
            tau = kendall([cl[c][m] for c in cs], [cl[c][o] for c in cs]) if len(cs) >= 3 else None
            res["config_level_kendall"][f"{m}~{o}"] = dict(configs=len(cs), tau=tau)
    print("  Kendall tau over configurations: " + ", ".join(
        f"{k} {v['tau']} (n={v['configs']})" for k, v in res["config_level_kendall"].items()))

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    with open(out / "judges_vs_data_hypotheses.csv", "w", newline="", encoding="utf-8") as fh:
        f = ["id", "qid", "config"] + CRIT + ["claims", "any_testable", "supported", "decided", "sup_share",
                                              "votes_ok", "votes", "vote_agree"]
        w = csv.DictWriter(fh, fieldnames=f, extrasaction="ignore")
        w.writeheader()
        for h in L:
            w.writerow({k: ("" if isinstance(h[k], float) and math.isnan(h[k]) else h[k]) for k in f})
    json.dump(P.clean(res), open(out / "judges_vs_data.json", "w", encoding="utf-8"), indent=1)
    print(f"\nwritten: {out}/judges_vs_data.json, {out}/judges_vs_data_hypotheses.csv")


if __name__ == "__main__":
    main()
