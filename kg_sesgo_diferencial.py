#!/usr/bin/env python3
"""Exploratory, post hoc (not in PROTOCOL_v2): how much DIFFERENTIAL checker error would change the primary contrast?

kg_sensibilidad.py flips data signs at random, the same for every configuration. Here the error favours one arm:
in one configuration only, k of its decided units on which the data disagree with its majority direction are turned
into agreements (k = 1, 2, ...; the other arm unchanged), or k agreements into disagreements. For each k: the primary
contrast graph_agent_full - agent_full_nograph (points) and its 95 % CI from the crossed bootstrap over studies and
questions, averaged over random choices of the k units. The tipping points are the smallest k that reverse the sign of
the observed contrast and the smallest k that make its interval exclude zero. Primary level set (direct + indirect).

    python3 kg_sesgo_diferencial.py
Writes <out>/checker_differential_bias.json.
"""
import argparse
import copy
import json
from argparse import Namespace
from pathlib import Path

import numpy as np

import kg_protocolo as P


def contrast(U, sidx, qidx, Ms, Mq, chunk):
    x, y = P.PRIMARY
    cx, cy = P.Config(U.get(x, {}), sidx, qidx), P.Config(U.get(y, {}), sidx, qidx)
    one_s, one_q = np.ones((1, len(sidx))), np.ones((1, len(qidx)))
    pt = 100 * float(cx.stats(one_s, one_q)["agree"][0] - cy.stats(one_s, one_q)["agree"][0])
    d = np.concatenate([100 * (cx.stats(Ms[i:i + chunk], Mq[i:i + chunk])["agree"] -
                               cy.stats(Ms[i:i + chunk], Mq[i:i + chunk])["agree"]) for i in range(0, len(Ms), chunk)])
    return pt, P.ci(d, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="*", default=["agentes_v5", "agentes_v4", "agentes_v3", "agentes_v2"])
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--kmax", type=int, default=8)
    ap.add_argument("--draws", type=int, default=50)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--out", default="exploratorio")
    a = ap.parse_args()

    rows, src = P.load(Namespace(source="known", dirs=a.dirs), P.ALL)
    U0 = P.build_units(rows, ("direct", "indirect"), a.alpha)
    P.add_majority_baseline(U0)                     # Config needs it; the baseline itself is not used here
    qs = sorted({r["qid"] for r in rows})
    studies = sorted({u["study"] for c in U0 for u in U0[c].values()})
    sidx, qidx = {s: i for i, s in enumerate(studies)}, {q: i for i, q in enumerate(qs)}
    rng = np.random.default_rng(a.seed)
    Ms = rng.multinomial(len(studies), [1 / len(studies)] * len(studies), size=a.boot).astype(np.float64)
    Mq = rng.multinomial(len(qs), [1 / len(qs)] * len(qs), size=a.boot).astype(np.float64)

    def majority(u):
        p, m = sum(u["plus"].values()), sum(u["minus"].values())
        return 1 if p > m else -1 if m > p else 0

    pt0, ci0 = contrast(U0, sidx, qidx, Ms, Mq, a.chunk)
    print(f"observed: {pt0:+.1f} points, 95 % CI {ci0} ({a.boot} resamples)")
    res = dict(note="exploratory, post hoc; not part of PROTOCOL_v2", files=src, observed=round(pt0, 1),
               observed_ci95=ci0, draws=a.draws, boot=a.boot, seed=a.seed, scenarios={})
    x, y = P.PRIMARY
    for arm in (x, y):
        dec = {k: u for k, u in U0.get(arm, {}).items() if majority(u) != 0}
        wrong = [k for k, u in dec.items() if u["sign"] != majority(u)]
        right = [k for k, u in dec.items() if u["sign"] == majority(u)]
        for kind, pool in (("favourable", wrong), ("unfavourable", right)):
            name = f"{kind} to {arm}"
            rows_k = []
            print(f"\n{name}: {len(dec)} decided units, {len(pool)} available to change")
            for k in range(1, min(a.kmax, len(pool)) + 1):
                pts, los, his = [], [], []
                for _ in range(a.draws):
                    U = copy.deepcopy(U0)
                    for key in rng.choice(len(pool), k, replace=False):
                        u = U[arm][pool[key]]
                        u["sign"] = -u["sign"]
                    p, c = contrast(U, sidx, qidx, Ms, Mq, a.chunk)
                    pts.append(p)
                    los.append(c[0])
                    his.append(c[1])
                r = dict(k=k, net_bias_points=round(100 * k / len(dec), 1), contrast=round(float(np.mean(pts)), 1),
                         ci_low=round(float(np.mean(los)), 1), ci_high=round(float(np.mean(his)), 1),
                         share_ci_excludes_zero=round(float(np.mean([(lo > 0 or hi < 0) for lo, hi in zip(los, his)])), 3),
                         share_sign_reversed=round(float(np.mean([np.sign(p) != np.sign(pt0) for p in pts])), 3))
                rows_k.append(r)
                print(f"  k={k} (net bias {r['net_bias_points']:4.1f} points in {arm}): contrast {r['contrast']:+.1f}, "
                      f"mean CI [{r['ci_low']}, {r['ci_high']}], sign reversed {r['share_sign_reversed']:.2f}, "
                      f"CI excludes 0 {r['share_ci_excludes_zero']:.2f}")
            res["scenarios"][name] = dict(decided_units=len(dec), available=len(pool), by_k=rows_k)
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    json.dump(P.clean(res), open(out / "checker_differential_bias.json", "w", encoding="utf-8"), indent=1)
    print(f"\nwritten: {out}/checker_differential_bias.json")


if __name__ == "__main__":
    main()
