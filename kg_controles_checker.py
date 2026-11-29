#!/usr/bin/env python3
"""Exploratory, post hoc (not in PROTOCOL_v2): synthetic controls of the checker (reduced version, no model calls).

A random sample of claims that the checker could test on the known studies is re-checked with the checking part of
kg_agentes.py (kg_rq2.recheck) after a controlled change. Expected behaviour of a sound checker:
  0. unchanged claim         -> the verdict in claims.csv is reproduced (self-test)
  1. direction inverted      -> supported <-> contradicted, mixed and no_effect unchanged, same level and same
                                evidence (the data do not depend on the claim)
  2. substrate swapped for one of another class that has records (claims tested at the substrate or class level)
                             -> the evidence changes (other records, or another level); identical evidence at the
                                same level would mean the substrate is ignored
  3. factor replaced by a phrase that names nothing in the database -> not anchored, no verdict

    python3 kg_controles_checker.py                     # 400 claims, seed 20261128
Writes <out>/checker_controls.json and <out>/checker_controls_cases.csv (the last one holds database values: do
not commit it).
"""
import argparse
import csv
import json
import random
from argparse import Namespace
from collections import Counter
from pathlib import Path

import kg_protocolo as P

SWAP = {"supported": "contradicted", "contradicted": "supported", "mixed": "mixed", "no_effect": "no_effect",
        "no_data": "no_data"}
NONSENSE = "zorbitane quuxification index"


def claim_class(cdb, r):
    ids = cdb.substrate_ids(r["substrate"]) if r["substrate"] else set()
    if not ids:
        return None
    return Counter(cdb.subs[i]["cls"] for i in ids).most_common(1)[0][0]


def other_substrate(cdb, cls, rng, with_recs):
    names = sorted({s["name"] for i, s in cdb.subs.items() if i in with_recs and s["cls"] not in (cls, "unknown")})
    rng.shuffle(names)
    for n in names:
        ids = cdb.substrate_ids(n)
        if ids and all(cdb.subs[i]["cls"] not in (cls, "unknown") for i in ids):
            return n
    return None


def run_controls(sample, recheck, cdb, rng):
    with_recs = {x["sub"] for x in cdb.recs.values()}
    cases, res = [], dict(selftest=Counter(), direction=Counter(), substrate=Counter(), nonsense=Counter())
    for r in sample:
        base = recheck(r)
        ok0 = base.get("h_status") == "checked" and base.get("h_verdict") == r["_verdict"]
        res["selftest"]["reproduced" if ok0 else "differs"] += 1
        case = dict(config=r["config"], qid=r["qid"], factor=r["factor"], direction=r["direction"], outcome=r["outcome"],
                    substrate=r["substrate"], level=base.get("h_level"), verdict=base.get("h_verdict"))
        if not ok0:
            cases.append(case)
            continue
        # 1. direction inverted
        s = P.E.claim_sign(r["direction"])
        inv = recheck(dict(r, direction="decreases" if s == 1 else "increases"))
        same_ev = inv.get("h_level") == base.get("h_level") and inv.get("h_details") == base.get("h_details")
        exp = SWAP.get(base["h_verdict"], base["h_verdict"])
        res["direction"]["as expected" if inv.get("h_verdict") == exp and same_ev else
                         "verdict as expected, evidence differs" if inv.get("h_verdict") == exp else "unexpected"] += 1
        case.update(inverted_verdict=inv.get("h_verdict"), inverted_same_evidence=same_ev)
        # 2. substrate of another class (only claims tested at the substrate or class level)
        if P.level_kind(base.get("h_level")) in ("direct", "indirect"):
            cls = claim_class(cdb, r) or (base["h_level"][6:] if str(base["h_level"]).startswith("class:") else None)
            new = other_substrate(cdb, cls, rng, with_recs) if cls else None
            if new is None:
                res["substrate"]["no substitute found"] += 1
            else:
                sw = recheck(dict(r, substrate=new))
                if sw.get("h_status") != "checked":
                    k = "not checked after the swap"
                elif sw.get("h_level") == base["h_level"] and sw.get("h_details") == base["h_details"]:
                    k = "identical evidence (substrate ignored)"
                elif P.level_kind(sw.get("h_level")) == "general":
                    k = "moved to the general level"
                else:
                    k = "other evidence at the substrate or class level"
                res["substrate"][k] += 1
                res["substrate"]["verdict changed" if sw.get("h_verdict") != base["h_verdict"] else "verdict same"] += 1
                case.update(swapped_to=new, swapped_level=sw.get("h_level"), swapped_verdict=sw.get("h_verdict"),
                            swap_result=k)
        # 3. nonsense factor
        ns = recheck(dict(r, factor=NONSENSE))
        res["nonsense"]["not anchored / no verdict" if ns.get("h_status") != "checked" else "checked (unexpected)"] += 1
        cases.append(case)
    return {k: dict(v) for k, v in res.items()}, cases


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="../agriwaste_derivadas_20260919.db")
    ap.add_argument("--heldout", default="heldout.txt")
    ap.add_argument("--dirs", nargs="*", default=["agentes_v5", "agentes_v4", "agentes_v3", "agentes_v2"])
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--out", default="exploratorio")
    a = ap.parse_args()
    import kg_rq2
    from kg_checker import CheckDB

    rows, src = P.load(Namespace(source="known", dirs=a.dirs), P.ALL)
    pool = [r for r in rows if r["_status"] == "checked" and r["_verdict"] in ("supported", "contradicted", "mixed")]
    rng = random.Random(a.seed)
    sample = rng.sample(pool, min(a.n, len(pool)))
    print(f"{len(pool)} claims with a verdict on the known studies; sample {len(sample)} (seed {a.seed})")
    cdb = CheckDB(a.db, a.heldout, verbose=False)
    res, cases = run_controls(sample, lambda r: kg_rq2.recheck(r, cdb), cdb, rng)
    print(f"\n0. self-test: {res['selftest']}")
    print(f"1. direction inverted: {res['direction']}")
    print(f"2. substrate of another class: {res['substrate']}")
    print(f"3. factor that names nothing: {res['nonsense']}")
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    json.dump(dict(note="exploratory, post hoc; not part of PROTOCOL_v2", files=src, sample=len(sample), seed=a.seed,
                   verdict_mix=dict(Counter(r["_verdict"] for r in sample)), results=res),
              open(out / "checker_controls.json", "w", encoding="utf-8"), indent=1)
    keys = sorted({k for c in cases for k in c}, key=lambda k: list(cases[0]).index(k) if k in cases[0] else 99)
    with open(out / "checker_controls_cases.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(cases)
    print(f"\nwritten: {out}/checker_controls.json, {out}/checker_controls_cases.csv")


if __name__ == "__main__":
    main()
