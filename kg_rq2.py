#!/usr/bin/env python3
"""RQ2: do the hypotheses predict studies nobody saw?

Re-checks the claims already extracted (agentes_v2/claims.csv for llm, rag, graph, graph_concrete, llm_concrete and
agentes_v3/claims.csv for graph_agent) against ONLY the held-out studies (heldout.txt and every study published in
or after 2025). The generator, the graph, the literature index and the feedback never saw those studies.
Same anchoring, scope rules, levels (substrate -> class -> all) and within-study tests as kg_agentes.py.
No model calls, no cost.

Self-test first: the same re-check against the KNOWN studies must reproduce the verdicts in claims.csv; if the
agreement is not ~100 % the replication of kg_agentes.py is off and the held-out numbers should not be trusted.

Writes <out>/claims_heldout.csv and <out>/summary.json.
"""
import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import kg_agentes as A
from kg_checker import CheckDB

CONFIGS = ["llm", "rag", "graph", "graph_concrete", "llm_concrete", "graph_agent"]
PAIRS = [("graph_agent", "llm_concrete"), ("graph_agent", "graph_concrete"), ("graph_agent", "graph"),
         ("graph_concrete", "llm_concrete"), ("graph", "llm"), ("llm_concrete", "llm")]
# --claims <one claims.csv>: all ten configurations of the confirmatory run (protocol v2), with its contrasts
CONFIGS_V2 = ["llm", "rag", "graph", "graph_concrete", "llm_concrete", "graph_agent", "agent_nograph", "dense_rag",
              "graph_agent_full", "agent_full_nograph"]
PAIRS_V2 = [("graph_agent_full", "agent_full_nograph"), ("dense_rag", "rag"), ("graph_agent_full", "graph_agent"),
            ("agent_full_nograph", "agent_nograph")] + PAIRS + [("graph_agent", "agent_nograph")]
VERDICTS = ["supported", "contradicted", "mixed", "no_effect"]
H_FIELDS = ["h_status", "h_level", "h_test", "h_verdict", "h_n_studies", "h_votes_for", "h_votes_against",
            "h_details"]


def load_claims(base, agent):
    rows = [r for r in csv.DictReader(open(Path(base) / "claims.csv", encoding="utf-8"))
            if r["config"] in CONFIGS and r["config"] != "graph_agent"]
    rows += [r for r in csv.DictReader(open(Path(agent) / "claims.csv", encoding="utf-8"))
             if r["config"] == "graph_agent"]
    return rows


def recheck(r, cdb):
    """the checking part of kg_agentes.py (anchoring, scope rules, levels, test) for one claim"""
    f, o, kind = r["factor"], r["outcome"], r["factor_kind"]
    sign = A.direction_sign(r["direction"])
    fn, on = cdb.normalize_phrase(f), cdb.normalize_phrase(o)
    f_an = cdb.anchor_phrase(fn, kind)
    o_an = cdb.anchor_phrase(on, "outcome")
    if re.search(A.NOT_DIGESTION_TEMP, fn):
        f_an = {}
    if re.search(A.NOT_OUTCOME, on) and not re.search(r"\blag\b", on):
        o_an = {}
    if sign is None or not f_an or not o_an:
        return dict(h_status="not_anchored")
    levels = []
    ids = cdb.substrate_ids(r["substrate"]) if r["substrate"] else set()
    if ids:
        levels.append(("substrate", lambda x, ids=ids: x["sub"] in ids))
        cls = Counter(cdb.subs[i]["cls"] for i in ids).most_common(1)[0][0]
        if cls != "unknown":
            levels.append((f"class:{cls}", lambda x, cls=cls: x["cls"] == cls))
    elif r["substrate"]:
        cls = next((c for pat, c in A.CLASS_KEYWORDS if re.search(pat, r["substrate"].lower())), None)
        if cls:
            levels.append((f"class:{cls}", lambda x, cls=cls: x["cls"] == cls))
    levels.append(("all", None))
    res, lvl = None, None
    for lvl, keep in levels:
        res = cdb.check(fn, f_an, sign, on, o_an, keep=keep, threshold_re=A.THRESHOLD_WORDS)
        if "skip" in res or res["verdict_independent"] != "no_data":
            break
    if "skip" in res:
        return dict(h_status=res["skip"])
    return dict(h_status="checked", h_level=lvl, h_test=res["test"], h_verdict=res["verdict_independent"],
                h_n_studies=res["n_studies_independent"], h_votes_for=res["votes_for"],
                h_votes_against=res["votes_against"], h_details=str(res["details"])[:300])


def pct(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return [round(xs[int(0.025 * (len(xs) - 1))], 3), round(xs[int(0.975 * (len(xs) - 1))], 3)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="../agriwaste_derivadas_20260919.db")
    ap.add_argument("--heldout", default="heldout.txt")
    ap.add_argument("--base", default="agentes_v2", help="claims.csv of the five generator configs")
    ap.add_argument("--agent", default="agentes_v3", help="claims.csv of graph_agent")
    ap.add_argument("--claims", help="one claims.csv with every configuration (e.g. agentes_v5/claims.csv); "
                                     "replaces --base/--agent and checks all ten configurations")
    ap.add_argument("--out", default="rq2")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261127)
    a = ap.parse_args()

    global CONFIGS, PAIRS
    if a.claims:
        CONFIGS, PAIRS = CONFIGS_V2, PAIRS_V2
        rows = [r for r in csv.DictReader(open(a.claims, encoding="utf-8")) if r["config"] in CONFIGS]
    else:
        rows = load_claims(a.base, a.agent)
    print(f"{len(rows)} claims; per config: {dict(Counter(r['config'] for r in rows))}")
    todo = [r for r in rows if r["status"] == "checked"]
    print(f"{len(todo)} were checkable on the known studies (status 'checked'); only those are re-checked")

    # 1. self-test: the replication must reproduce the verdicts on the known studies
    known = CheckDB(a.db, a.heldout, verbose=False)
    mism = [(r, v) for r in todo if (v := recheck(r, known).get("h_verdict")) != r["verdict"]]
    agree = 1 - len(mism) / len(todo) if todo else None
    print(f"\nSELF-TEST on the known studies: {len(todo) - len(mism)}/{len(todo)} verdicts reproduced"
          f" ({100 * agree:.1f} %)")
    for r, v in mism[:5]:
        print(f"  differs: [{r['config']}] {r['factor']} {r['direction']} {r['outcome']}: claims.csv={r['verdict']}"
              f" re-check={v}")
    if agree is not None and agree < 0.98:
        print("  WARNING: below 98 %: the held-out numbers below are not comparable with summary.json")

    # 2. the held-out studies only
    held = CheckDB(a.db, a.heldout, only_heldout=True, verbose=False)
    print(f"\nheld-out database: {len(held.by_study)} studies, {sum(len(x) for x in held.by_study.values())} records")
    for r in rows:
        for k in H_FIELDS:
            r[k] = ""
        if r["status"] == "checked":
            r.update(recheck(r, held))

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    fields = list(rows[0].keys())
    with open(out / "claims_heldout.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # per config and question: claims, with held-out data, supported, decided
    qs = sorted({r["qid"] for r in rows})
    cnt = {c: {q: [0, 0, 0, 0] for q in qs} for c in CONFIGS}
    for r in rows:
        k = cnt[r["config"]][r["qid"]]
        k[0] += 1
        if r["h_status"] == "checked" and r["h_verdict"] != "no_data":
            k[1] += 1
            k[2] += r["h_verdict"] == "supported"
            k[3] += r["h_verdict"] in ("supported", "contradicted")

    def rate(c, sample, m):
        t = [sum(cnt[c][q][i] for q in sample) for i in range(4)]
        if m == "with_data":
            return t[1] / t[0] if t[0] else None
        return t[2] / t[3] if t[3] else None

    rng = random.Random(a.seed)
    samples = [[rng.choice(qs) for _ in qs] for _ in range(a.boot)]

    print(f"\n{'config':15s} {'claims':>6s} {'w/ data':>7s} " + " ".join(f"{v[:7]:>7s}" for v in VERDICTS)
          + "   sup/dec  95% CI (questions)   questions w/ decided")
    by_config = {}
    for c in CONFIGS:
        rs = [r for r in rows if r["config"] == c]
        v = Counter(r["h_verdict"] for r in rs if r["h_status"] == "checked")
        wd = sum(n for k, n in v.items() if k != "no_data")
        dec = v["supported"] + v["contradicted"]
        sod = round(v["supported"] / dec, 3) if dec else None
        ci = pct(rate(c, s, "sod") for s in samples)
        nq = sum(1 for q in qs if cnt[c][q][3])
        by_config[c] = dict(claims=len(rs), checkable=sum(r["status"] == "checked" for r in rs),
                            with_heldout_data=wd, verdicts={k: v[k] for k in VERDICTS + ["no_data"]},
                            supported_of_decided=sod, supported_of_decided_ci95=ci, questions_with_decided=nq,
                            with_data_ci95=pct(rate(c, s, "with_data") for s in samples))
        print(f"{c:15s} {len(rs):6d} {wd:7d} " + " ".join(f"{v[k]:7d}" for k in VERDICTS)
              + f"   {str(sod):7s}  {str(ci):20s} {nq}")

    print("\npaired differences A - B (points; bootstrap over questions; same resamples for A and B)")
    paired = {}
    for x, y in PAIRS:
        d = {}
        for m in ("with_data", "sod"):
            diffs = [None if (ra := rate(x, s, m)) is None or (rb := rate(y, s, m)) is None else 100 * (ra - rb)
                     for s in samples]
            ok = [z for z in diffs if z is not None]
            pa, pb = rate(x, qs, m), rate(y, qs, m)
            d["with_heldout_data" if m == "with_data" else "supported_of_decided"] = dict(
                diff_points=None if pa is None or pb is None else round(100 * (pa - pb), 1),
                ci95=pct(ok), valid_resamples=len(ok))
        paired[f"{x} - {y}"] = d
        print(f"  {x + ' - ' + y:32s} with held-out data: {d['with_heldout_data']['diff_points']} "
              f"{d['with_heldout_data']['ci95']}   sup/dec: {d['supported_of_decided']['diff_points']} "
              f"{d['supported_of_decided']['ci95']}")

    # 3. carry-over: does the verdict on the known studies predict the verdict on the new ones?
    both = [r for r in rows if r["status"] == "checked" and r["verdict"] in VERDICTS
            and r["h_status"] == "checked" and r["h_verdict"] in VERDICTS]
    tab = Counter((r["verdict"], r["h_verdict"]) for r in both)
    print(f"\ncarry-over, {len(both)} claims with a verdict on both (rows: known studies, columns: held-out)")
    print(f"{'':14s}" + "".join(f"{v[:10]:>12s}" for v in VERDICTS))
    for k in VERDICTS:
        print(f"{k:14s}" + "".join(f"{tab[(k, h)]:12d}" for h in VERDICTS))
    dd = [r for r in both if r["verdict"] in ("supported", "contradicted") and r["h_verdict"] in ("supported", "contradicted")]
    same = sum(r["verdict"] == r["h_verdict"] for r in dd)
    print(f"decided on both: {len(dd)}; same direction: {same}" + (f" ({100 * same / len(dd):.0f} %)" if dd else ""))

    # which held-out studies carry the tests (from the votes)
    json.dump(dict(selftest=dict(rechecked=len(todo), reproduced=len(todo) - len(mism), agreement=agree),
                   heldout_db=dict(studies=len(held.by_study), records=sum(len(x) for x in held.by_study.values())),
                   by_config=by_config, paired=paired,
                   carry_over=dict(table={f"{k}->{h}": tab[(k, h)] for k in VERDICTS for h in VERDICTS},
                                   decided_both=len(dd), same_direction=same)),
              open(out / "summary.json", "w"), indent=2)
    print(f"\nwritten: {out / 'claims_heldout.csv'}, {out / 'summary.json'}")


if __name__ == "__main__":
    main()
