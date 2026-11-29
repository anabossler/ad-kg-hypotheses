#!/usr/bin/env python3
"""Exploratory, post hoc (not in PROTOCOL_v2): how sensitive is the confirmatory analysis to checker errors?

Simulated checker errors: in each draw a fixed fraction f of the distinct experimental comparisons (study x variable
x test x compared groups, the same comparison in every configuration) gets its data sign flipped; the
leave-one-study-out majority baseline is recomputed from the flipped signs; then agreement, the baselines and the
primary contrast (graph_agent_full - agent_full_nograph, with its crossed bootstrap over studies and questions) are
recomputed with the rules of kg_protocolo.py. Primary level set (direct + indirect) only. No model calls.

Analytic reference: with errors at rate f that do not depend on the configuration, expected agreement is
a (1 - f) + (1 - a) f, so every difference in agreement shrinks by the factor (1 - 2 f); a contrast observed as d
corresponds to d / (1 - 2 f) with a perfect checker (the interval widens by the same factor).

    python3 kg_sensibilidad.py                            # f = 0.05, 0.10, 0.20; 200 draws; 1,000 resamples each
Writes <out>/checker_sensitivity.json.
"""
import argparse
import copy
import json
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import numpy as np

import kg_protocolo as P

KINDS = ("direct", "indirect")


def point(U, configs, sidx, qidx):
    one_s, one_q = np.ones((1, len(sidx))), np.ones((1, len(qidx)))
    out = {}
    for c in configs:
        k = P.Config(U.get(c, {}), sidx, qidx)
        s = k.stats(one_s, one_q)
        out[c] = {m: float(s[m][0]) for m in ("agree", "plus", "maj", "agree_m")}
    return out


def primary_ci(U, sidx, qidx, Ms, Mq, chunk):
    x, y = P.PRIMARY
    cx, cy = P.Config(U.get(x, {}), sidx, qidx), P.Config(U.get(y, {}), sidx, qidx)
    d = []
    for i in range(0, len(Ms), chunk):
        d.append(100 * (cx.stats(Ms[i:i + chunk], Mq[i:i + chunk])["agree"] -
                        cy.stats(Ms[i:i + chunk], Mq[i:i + chunk])["agree"]))
    d = np.concatenate(d)
    return P.ci(d, 1)


def q(v, d=3):
    v = np.asarray([z for z in v if z is not None and not np.isnan(z)])
    if not len(v):
        return None
    return dict(mean=round(float(v.mean()), d), p2_5=round(float(np.quantile(v, 0.025)), d),
                p97_5=round(float(np.quantile(v, 0.975)), d))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="*", default=["agentes_v5", "agentes_v4", "agentes_v3", "agentes_v2"])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--rates", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples per draw for the primary contrast")
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--out", default="exploratorio")
    a = ap.parse_args()

    configs = P.ALL
    rows, src = P.load(Namespace(source="known", dirs=a.dirs), configs)
    U0 = P.build_units(rows, KINDS, a.alpha)
    P.add_majority_baseline(U0)
    qs = sorted({r["qid"] for r in rows})
    studies = sorted({u["study"] for c in U0 for u in U0[c].values()})
    sidx, qidx = {s: i for i, s in enumerate(studies)}, {x: i for i, x in enumerate(qs)}
    comps = sorted({k for c in U0 for k in U0[c]})
    print(f"{len(comps)} distinct clear comparisons, {len(studies)} studies, {len(qs)} questions")

    rng = np.random.default_rng(a.seed)
    Ms = rng.multinomial(len(studies), [1 / len(studies)] * len(studies), size=a.boot).astype(np.float64)
    Mq = rng.multinomial(len(qs), [1 / len(qs)] * len(qs), size=a.boot).astype(np.float64)

    base = point(U0, configs, sidx, qidx)
    x, y = P.PRIMARY
    d0 = 100 * (base[x]["agree"] - base[y]["agree"])
    ci0 = primary_ci(U0, sidx, qidx, Ms, Mq, a.chunk)
    print(f"observed (no flips, {a.boot} resamples): primary {d0:+.1f} points, 95 % CI {ci0} -> {P.interpret(*ci0)}")
    res = dict(note="exploratory, post hoc; not part of PROTOCOL_v2", files=src, level_set="direct+indirect",
               comparisons=len(comps), draws=a.draws, boot_per_draw=a.boot, seed=a.seed,
               observed=dict(primary=round(d0, 1), primary_ci95=ci0, interpretation=P.interpret(*ci0),
                             configs={c: {k: round(v, 3) for k, v in base[c].items()} for c in configs}), rates={})

    for f in a.rates:
        nflip = int(round(f * len(comps)))
        acc = defaultdict(list)
        interp = defaultdict(int)
        for _ in range(a.draws):
            flip = {comps[i] for i in rng.choice(len(comps), nflip, replace=False)}
            U = copy.deepcopy(U0)
            for c in U:
                for k, u in U[c].items():
                    if k in flip:
                        u["sign"] = -u["sign"]
            P.add_majority_baseline(U)
            pt = point(U, configs, sidx, qidx)
            for c in configs:
                acc[(c, "agree")].append(pt[c]["agree"])
                acc[(c, "maj")].append(pt[c]["maj"])
                acc[(c, "plus")].append(pt[c]["plus"])
                acc[(c, "agree_minus_maj")].append(100 * (pt[c]["agree_m"] - pt[c]["maj"]))
            acc["primary"].append(100 * (pt[x]["agree"] - pt[y]["agree"]))
            lo, hi = primary_ci(U, sidx, qidx, Ms, Mq, a.chunk) or (None, None)
            acc["lo"].append(np.nan if lo is None else lo)
            acc["hi"].append(np.nan if hi is None else hi)
            interp[P.interpret(lo, hi)] += 1
        att = 1 - 2 * f
        r = dict(flipped=nflip, primary=q(acc["primary"], 1), primary_ci_low=q(acc["lo"], 1),
                 primary_ci_high=q(acc["hi"], 1), interpretations=dict(interp),
                 analytic=dict(attenuation=round(att, 2), expected_observed=round(d0 * att, 1),
                               corrected_for_perfect_checker=round(d0 / att, 1),
                               corrected_ci95=[round(ci0[0] / att, 1), round(ci0[1] / att, 1)],
                               corrected_interpretation=P.interpret(ci0[0] / att, ci0[1] / att)),
                 configs={c: {m: q(acc[(c, m)], 3 if m != "agree_minus_maj" else 1)
                              for m in ("agree", "maj", "plus", "agree_minus_maj")} for c in configs})
        res["rates"][str(f)] = r
        print(f"\nf = {f:.2f}: {nflip} comparisons flipped per draw, {a.draws} draws")
        print(f"  primary contrast {r['primary']}  (expected {d0 * att:+.1f} = observed x {att:.2f})")
        print(f"  its 95 % CI, low end {r['primary_ci_low']}, high end {r['primary_ci_high']}")
        print(f"  interpretations over draws: {dict(interp)}")
        print(f"  if the observed data already contain errors at this rate: perfect-checker contrast "
              f"{d0 / att:+.1f}, CI {r['analytic']['corrected_ci95']} -> {r['analytic']['corrected_interpretation']}")
        print(f"  {'config':19s} {'agree':>22s} {'LOSO maj':>22s} {'agree-maj (points)':>24s}")
        for c in configs:
            g = r["configs"][c]
            fm = lambda z: "-" if z is None else f"{z['mean']} [{z['p2_5']}, {z['p97_5']}]"
            print(f"  {c:19s} {fm(g['agree']):>22s} {fm(g['maj']):>22s} {fm(g['agree_minus_maj']):>24s}")

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    json.dump(P.clean(res), open(out / "checker_sensitivity.json", "w", encoding="utf-8"), indent=1)
    print(f"\nwritten: {out}/checker_sensitivity.json")


if __name__ == "__main__":
    main()
