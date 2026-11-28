#!/usr/bin/env python3
"""Evidence-unit analysis and graded verdicts (no model calls, no cost).

Claim-level verdicts count the same evidence many times: one correlation in one study can decide dozens of claims
repeated across runs and configurations. This script

  1. parses the per-study votes stored in the checker details of every checked claim;
  2. SELF-TEST: the checker's 2/3 rule applied to the parsed votes must give back the verdict stored in the file
     (if it does not, the parsing is off and nothing below should be used);
  3. grades every verdict: a correlation vote counts only if its two-sided p < --alpha (Spearman, t approximation),
     and a verdict is "strong" only with >= 2 independent studies on its side:
        supported_strong / supported_weak / contradicted_strong / contradicted_weak / indeterminate / no_data
  4. builds EVIDENCE UNITS = study x outcome variable x test x comparison x claimed direction, counted once per
     configuration however many claims repeat it, and compares configurations on them:
        yield     = clear units per question (paired bootstrap over questions)
        agreement = share of clear units whose data go in the claimed direction (bootstrap clustered by study,
                    paired: the same resampled studies for both configurations)

--source known   claims checked on the known studies (claims.csv of --dirs: agentes_v2, v3, v4)
--source heldout the same claims re-checked on the held-out studies (rq2/claims_heldout.csv from kg_rq2.py)

Writes <out>/units_<source>.csv and <out>/summary_<source>.json.
"""
import argparse
import csv
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import kg_agentes as A

CONFIGS = ["llm", "rag", "graph", "graph_concrete", "llm_concrete", "graph_agent", "agent_nograph"]
PAIRS = [("graph_agent", "llm_concrete"), ("graph_agent", "graph_concrete"), ("graph_agent", "graph"),
         ("graph_concrete", "llm_concrete"), ("graph", "llm"), ("llm_concrete", "llm"),
         ("graph_agent", "agent_nograph"), ("agent_nograph", "llm_concrete")]
# post hoc grouping: literature in the context (retrieved passages, subgraph or paths) or not
GROUPS = {"with literature context": ["rag", "graph", "graph_concrete", "graph_agent"],
          "without context": ["llm", "llm_concrete"]}
GRADES = ["supported_strong", "supported_weak", "contradicted_strong", "contradicted_weak", "indeterminate"]

VOTE_RE = re.compile(r"^\s*(?P<study>[^:|]+?):\s*(?P<sign>[+\-0])\s+(?P<body>.*?)\s*$")
RHO_RE = re.compile(r"rho=(-?\d*\.?\d+)\s*\(n=(\d+)\)")
N_RE = re.compile(r"\(n=(\d+)\)")


# ---------- statistics helpers ----------
def _betacf(a, b, x):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-30 else 1e-30)
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-30 else 1e-30
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-30 else 1e-30)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-30 else 1e-30
        de = d * c
        h *= de
        if abs(de - 1) < 1e-10:
            break
    return h


def betainc(a, b, x):
    """regularized incomplete beta I_x(a, b)"""
    try:
        from scipy.special import betainc as sb
        return float(sb(a, b, x))
    except Exception:
        if x <= 0:
            return 0.0
        if x >= 1:
            return 1.0
        lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
        if x < (a + 1) / (a + b + 2):
            return math.exp(lbt) * _betacf(a, b, x) / a
        return 1 - math.exp(lbt) * _betacf(b, a, 1 - x) / b


def spearman_p(rho, n):
    """two-sided p of a Spearman correlation, t approximation; 1.0 when it cannot be computed"""
    if rho is None or n is None or n < 4:
        return 1.0
    if abs(rho) >= 0.999999:
        return 0.0
    df = n - 2
    t2 = rho * rho * df / (1 - rho * rho)
    return betainc(df / 2, 0.5, df / (df + t2))


def pct(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return [round(xs[int(0.025 * (len(xs) - 1))], 3), round(xs[int(0.975 * (len(xs) - 1))], 3)]


# ---------- parsing and rules ----------
def claim_sign(direction):
    s = A.direction_sign(direction)
    if s in (1, "+", "increase", "increases", "up"):
        return 1
    if s in (-1, "-", "decrease", "decreases", "down"):
        return -1
    return None


def parse_votes(details):
    votes = []
    for seg in str(details or "").split(" | "):
        m = VOTE_RE.match(seg)
        if not m:
            continue
        body = m["body"]
        rho = RHO_RE.search(body)
        ns = [int(x) for x in N_RE.findall(body)]
        votes.append(dict(study=m["study"].strip(), sign={"+": 1, "-": -1, "0": 0}[m["sign"]], body=body,
                          rho=float(rho[1]) if rho else None,
                          n=int(rho[2]) if rho else (min(ns) if ns else None)))
    return votes


def two_thirds(agree, against):
    tot = agree + against
    if tot == 0:
        return None
    if 3 * agree >= 2 * tot:
        return "for"
    if 3 * against >= 2 * tot:
        return "against"
    return "mixed"


def old_rule(votes, cs):
    """the checker's binary rule, to self-test the parsing"""
    if not votes:
        return "no_data"
    agree = len({v["study"] for v in votes if v["sign"] == cs})
    against = len({v["study"] for v in votes if v["sign"] == -cs})
    r = two_thirds(agree, against)
    return {None: "no_effect", "for": "supported", "against": "contradicted", "mixed": "mixed"}[r]


def clear_alpha(v, alpha):
    return v["sign"] != 0 and (v["rho"] is None or spearman_p(v["rho"], v["n"]) < alpha)


def graded(votes, cs, alpha):
    if not votes:
        return "no_data"
    agree = len({v["study"] for v in votes if clear_alpha(v, alpha) and v["sign"] == cs})
    against = len({v["study"] for v in votes if clear_alpha(v, alpha) and v["sign"] == -cs})
    r = two_thirds(agree, against)
    if r == "for":
        return "supported_strong" if agree >= 2 else "supported_weak"
    if r == "against":
        return "contradicted_strong" if against >= 2 else "contradicted_weak"
    return "indeterminate"


# ---------- main ----------
def load(a):
    if a.source == "heldout":
        rows = list(csv.DictReader(open(Path(a.rq2) / "claims_heldout.csv", encoding="utf-8")))
        for r in rows:
            r["_status"], r["_verdict"], r["_details"], r["_test"] = (r["h_status"], r["h_verdict"], r["h_details"],
                                                                      r["h_test"])
        return [r for r in rows if r["config"] in CONFIGS]
    rows, taken = [], set()
    for d in a.dirs:                                   # the first directory that has a configuration wins
        f = Path(d) / "claims.csv"
        if not f.exists():
            print(f"  ({f} not found, skipped)")
            continue
        new = [r for r in csv.DictReader(open(f, encoding="utf-8")) if r["config"] in CONFIGS and r["config"] not in taken]
        taken |= {r["config"] for r in new}
        rows += new
    for r in rows:
        r["_status"], r["_verdict"], r["_details"], r["_test"] = r["status"], r["verdict"], r["details"], r["test"]
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["known", "heldout"], default="known")
    ap.add_argument("--dirs", nargs="*", default=["agentes_v2", "agentes_v3", "agentes_v4"],
                    help="run directories with claims.csv; the first one that has a configuration wins")
    ap.add_argument("--rq2", default="rq2")
    ap.add_argument("--alpha", type=float, default=0.10, help="a correlation vote counts only if p < alpha")
    ap.add_argument("--only-studies", help="file with study keys, one per line: keep only their evidence units")
    ap.add_argument("--skip-studies", help="file with study keys, one per line: drop their evidence units")
    ap.add_argument("--tag", default="", help="suffix for the output files (e.g. _notincorpus)")
    ap.add_argument("--out", default="evidencia")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261127)
    a = ap.parse_args()

    rows = [r for r in load(a) if r["_status"] == "checked"]
    present = [c for c in CONFIGS if any(r["config"] == c for r in rows)]
    print(f"source: {a.source}; {len(rows)} checked claims; per config: {dict(Counter(r['config'] for r in rows))}")

    # 1-2. parse and self-test
    bad = []
    for r in rows:
        r["_cs"] = claim_sign(r["direction"])
        r["_votes"] = parse_votes(r["_details"])
        r["_old"] = old_rule(r["_votes"], r["_cs"]) if r["_cs"] else "no_direction"
        if r["_old"] != r["_verdict"]:
            bad.append(r)
    ok = 1 - len(bad) / len(rows) if rows else None
    print(f"\nSELF-TEST (2/3 rule on the parsed votes = verdict in the file): {len(rows) - len(bad)}/{len(rows)}"
          f" ({100 * ok:.1f} %)")
    for r in bad[:5]:
        print(f"  differs: file={r['_verdict']} parsed={r['_old']} | {str(r['_details'])[:160]}")
    if ok is not None and ok < 0.98:
        print("  WARNING: below 98 %: the vote format is not the one assumed; paste these lines before using the rest")

    # 3. graded verdicts (claim level, descriptive)
    for r in rows:
        r["_grade"] = graded(r["_votes"], r["_cs"], a.alpha) if r["_cs"] else "no_data"
    print(f"\ngraded verdicts, claim level (correlation vote counts only if p < {a.alpha}; strong = >= 2 studies)")
    print(f"{'config':15s} " + " ".join(f"{g.replace('supported', 'sup').replace('contradicted', 'con'):>13s}"
                                        for g in GRADES))
    grades = {}
    for c in present:
        g = Counter(r["_grade"] for r in rows if r["config"] == c)
        grades[c] = {k: g[k] for k in GRADES + ["no_data"]}
        print(f"{c:15s} " + " ".join(f"{g[k]:13d}" for k in GRADES))

    # 4. evidence units
    units = {}
    for r in rows:
        if not r["_cs"]:
            continue
        for v in r["_votes"]:
            key = (r["config"], v["study"], r["variable"], r["_test"], v["body"], r["_cs"])
            u = units.setdefault(key, dict(config=r["config"], study=v["study"], variable=r["variable"],
                                           test=r["_test"], body=v["body"], cs=r["_cs"], sign=v["sign"], rho=v["rho"],
                                           n=v["n"], clear=v["sign"] != 0, clear_a=clear_alpha(v, a.alpha),
                                           p=round(spearman_p(v["rho"], v["n"]), 4) if v["rho"] is not None else "",
                                           qids=set(), claims=0))
            u["qids"].add(r["qid"])
            u["claims"] += 1
    U = list(units.values())
    keys = lambda f: {l.strip() for l in open(f, encoding="utf-8") if l.strip() and not l.startswith("#")}
    if a.only_studies:
        keep = keys(a.only_studies)
        U = [u for u in U if u["study"] in keep]
        print(f"\nonly the studies in {a.only_studies}: {len(U)} evidence units kept")
    if a.skip_studies:
        drop = keys(a.skip_studies)
        U = [u for u in U if u["study"] not in drop]
        print(f"\nstudies in {a.skip_studies} dropped: {len(U)} evidence units kept")
    decided = sum(1 for r in rows if r["_verdict"] in ("supported", "contradicted"))
    print(f"\n{decided} decided claims and {sum(1 for r in rows if r['_votes'])} claims with votes rest on {len(U)} "
          f"evidence units (study x variable x test x comparison x direction, once per configuration); "
          f"{len({(u['study'], u['variable'], u['test'], u['body']) for u in U})} distinct study comparisons;"
          f" {len({u['study'] for u in U})} studies")

    qs = sorted({r["qid"] for r in rows} | {q for u in U for q in u["qids"]})
    studies = sorted({u["study"] for u in U})
    by_cs = defaultdict(list)                      # (config, study) -> units
    for u in U:
        by_cs[(u["config"], u["study"])].append(u)

    def share(c, sample, mode):
        ag = tot = 0
        for s in sample:
            for u in by_cs.get((c, s), []):
                if u[mode]:
                    tot += 1
                    ag += u["sign"] == u["cs"]
        return ag / tot if tot else None

    yq = {c: {q: 0 for q in qs} for c in present}
    for u in U:
        if u["clear_a"]:
            for q in u["qids"]:
                yq[u["config"]][q] += 1

    def yld(c, sample):
        return sum(yq[c][q] for q in sample) / len(sample)

    rng = random.Random(a.seed)
    s_samples = [[rng.choice(studies) for _ in studies] for _ in range(a.boot)]
    q_samples = [[rng.choice(qs) for _ in qs] for _ in range(a.boot)]

    print(f"\n{'config':15s} {'units':>6s} {'clear':>6s} {'agree':>7s} {'95% CI (studies)':>18s}   "
          f"{'clear p<' + str(a.alpha):>11s} {'agree':>7s} {'95% CI (studies)':>18s}   units/question")
    by_config = {}
    for c in present:
        us = [u for u in U if u["config"] == c]
        nc, na = sum(u["clear"] for u in us), sum(u["clear_a"] for u in us)
        sh, sha = share(c, studies, "clear"), share(c, studies, "clear_a")
        ci = pct(share(c, s, "clear") for s in s_samples)
        cia = pct(share(c, s, "clear_a") for s in s_samples)
        by_config[c] = dict(units=len(us), clear=nc, agree=sh, agree_ci95=ci, clear_alpha=na, agree_alpha=sha,
                            agree_alpha_ci95=cia, units_per_question=round(yld(c, qs), 2),
                            units_per_question_ci95=pct(yld(c, s) for s in q_samples), graded_claims=grades[c])
        f = lambda x: "  -  " if x is None else f"{x:.3f}"
        print(f"{c:15s} {len(us):6d} {nc:6d} {f(sh):>7s} {str(ci):>18s}   {na:11d} {f(sha):>7s} {str(cia):>18s}"
              f"   {yld(c, qs):.2f}")

    print("\npaired differences A - B: clear units per question (bootstrap over questions) and agreement in points"
          f" (p < {a.alpha} rule; bootstrap over studies, same resamples for A and B)")
    paired = {}
    for x, y in [p for p in PAIRS if p[0] in present and p[1] in present]:
        dy = [yld(x, s) - yld(y, s) for s in q_samples]
        da = [None if (p := share(x, s, "clear_a")) is None or (q := share(y, s, "clear_a")) is None
              else 100 * (p - q) for s in s_samples]
        px, py = share(x, studies, "clear_a"), share(y, studies, "clear_a")
        paired[f"{x} - {y}"] = dict(
            units_per_question=dict(diff=round(yld(x, qs) - yld(y, qs), 2), ci95=pct(dy)),
            agreement_points=dict(diff=None if px is None or py is None else round(100 * (px - py), 1), ci95=pct(da)))
        d = paired[f"{x} - {y}"]
        print(f"  {x + ' - ' + y:32s} units/question: {d['units_per_question']['diff']:+.2f} "
              f"{d['units_per_question']['ci95']}   agreement: {d['agreement_points']['diff']} "
              f"{d['agreement_points']['ci95']}")

    # post hoc: configurations pooled by whether literature reaches the context; a study comparison counts once
    gu = {}
    for g, cs in GROUPS.items():
        for u in U:
            if u["config"] in cs and u["clear_a"]:
                gu.setdefault((g, u["study"]), {})[(u["variable"], u["test"], u["body"], u["cs"])] = u["sign"] == u["cs"]

    def gshare(g, sample):
        ag = tot = 0
        for st in sample:
            v = gu.get((g, st), {})
            tot += len(v)
            ag += sum(v.values())
        return ag / tot if tot else None

    (g1, _), (g2, _) = GROUPS.items()
    p1, p2 = gshare(g1, studies), gshare(g2, studies)
    dg = [None if (x := gshare(g1, s)) is None or (y := gshare(g2, s)) is None else 100 * (x - y) for s in s_samples]
    pooled = dict(groups=GROUPS, agree={g1: p1, g2: p2},
                  diff_points=None if p1 is None or p2 is None else round(100 * (p1 - p2), 1), ci95=pct(dg))
    print(f"\npost hoc, pooled (p < {a.alpha} rule, each study comparison once per group): {g1} {p1:.3f}, {g2} "
          f"{p2:.3f}; difference {pooled['diff_points']} points {pooled['ci95']} (bootstrap over studies)")

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    with open(out / f"units_{a.source}{a.tag}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "study", "variable", "test", "comparison", "claimed_sign", "data_sign", "rho", "n", "p",
                    "clear", f"clear_p<{a.alpha}", "claims", "questions"])
        for u in sorted(U, key=lambda u: (u["config"], u["study"], u["variable"])):
            w.writerow([u["config"], u["study"], u["variable"], u["test"], u["body"], u["cs"], u["sign"], u["rho"],
                        u["n"], u["p"], int(u["clear"]), int(u["clear_a"]), u["claims"], " ".join(sorted(u["qids"]))])
    json.dump(dict(source=a.source, alpha=a.alpha, selftest=dict(claims=len(rows), reproduced=len(rows) - len(bad),
                                                                   agreement=ok),
                   units=len(U), studies=len(studies), by_config=by_config, paired=paired, pooled=pooled),
              open(out / f"summary_{a.source}{a.tag}.json", "w"), indent=2)
    print(f"\nwritten: {out / ('units_' + a.source + a.tag + '.csv')}, {out / ('summary_' + a.source + a.tag + '.json')}")


if __name__ == "__main__":
    main()
