#!/usr/bin/env python3
"""Confirmatory analysis of PROTOCOL_v2.md, sections 3-6 (no model calls, no cost). Run in the kg folder:

    python3 kg_protocolo.py                      # all 10 configurations
    python3 kg_protocolo.py --configs v1         # only the 7 v1 configurations, re-analysed with the v2 rules

Rules (PROTOCOL_v2.md):
  * Evidence unit = study x variable x test x compared groups (the checker's detail body, as in v1: group labels and
    the record subset), WITHOUT the predicted direction. Per configuration a unit takes the majority direction of that
    configuration's claims on it; ties are dropped and counted.
  * A unit is clear when its data vote is + or - and, for a correlation, Spearman p < 0.1.
  * Levels from the checker's field "level": direct = "substrate", indirect = "class:...", general = "all".
    Primary analysis: direct + indirect. Sensitivity: direct only. General ("all") reported separately.
  * Agreement = weighted share of a configuration's decided clear units whose data go in its majority direction.
    Units per question = decided clear units per question (a unit counts once for each question that claimed it).
  * Bootstrap: 10,000 resamples, seed 20261128, studies and questions resampled independently (crossed). In every
    resample each unit is weighted by the multiplicity of its study times the multiplicity of its question; the
    majority direction is recomputed from the claims of the drawn questions (weighted by their multiplicity).
    Clarification for units claimed from several questions: the question factor is the mean multiplicity of the
    unit's questions (exactly the question's multiplicity when the unit has one question; weight 1 in the data).
  * Primary contrast: graph_agent_full - agent_full_nograph in agreement, two-sided, alpha 0.05, not adjusted.
    95 % CI excludes 0 -> effect; CI inside [-10, +10] points -> no effect larger than 10 points; else inconclusive.
  * Secondary contrasts, Holm within each family (agreement; units per question): dense_rag - rag,
    graph_agent_full - graph_agent, agent_full_nograph - agent_nograph. The v1 pairs are re-analysed as a separate,
    exploratory family.
  * Trivial baselines on the same units: always increases; leave-one-study-out majority direction of the same
    variable and test.
  * Verdict shares over ALL generated claims (not testable included).
  * Magnitude (section 6): treatment and temperature tests, observed change = treated / reference - 1 per study;
    claimed magnitude parsed as an interval ("X-Y %" -> [X, Y]; "at least X" -> [X, inf); "more than X" -> (X, inf);
    "about X" or a single X -> [0.5 X, 1.5 X]; "N-fold" is first turned into (N - 1) x 100 %, an N-fold drop into
    -(1 - 1/N) x 100 %). Magnitudes in absolute units (e.g. mL/g) are not relative changes and are counted as unparsed. Share of claim-study pairs inside the
    interval, and median |log(observed / claimed midpoint)| over pairs with the same sign. Correlations not used.

Writes <out>/units_<level set>.csv, <out>/magnitude_pairs.csv and <out>/summary.json.
"""
import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import kg_evidencia as E

V1 = ["llm", "rag", "graph", "graph_concrete", "llm_concrete", "graph_agent", "agent_nograph"]
NEW = ["dense_rag", "graph_agent_full", "agent_full_nograph"]
ALL = V1 + NEW
PRIMARY = ("graph_agent_full", "agent_full_nograph")
SECONDARY = [("dense_rag", "rag"), ("graph_agent_full", "graph_agent"), ("agent_full_nograph", "agent_nograph")]
V1_PAIRS = E.PAIRS
LEVEL_SETS = {"primary_direct_indirect": ("direct", "indirect"), "sensitivity_direct": ("direct",),
              "general_all": ("general",)}
EQUIV = 10.0   # points


def level_kind(lvl):
    lvl = str(lvl or "")
    return "direct" if lvl == "substrate" else "indirect" if lvl.startswith("class:") else \
        "general" if lvl == "all" else None


# ---------------------------------------------------------------- loading
def load(a, configs):
    rows, taken = [], set()
    if a.source == "heldout":
        f = Path(a.rq2) / "claims_heldout.csv"
        rows = [r for r in csv.DictReader(open(f, encoding="utf-8")) if r["config"] in configs]
        for r in rows:
            for k in ("status", "verdict", "details", "test", "level"):
                r["_" + k] = r.get("h_" + k, r.get(k, ""))
        return rows, {c: str(f) for c in {r["config"] for r in rows}}
    src = {}
    for d in a.dirs:                                   # the first directory that has a configuration wins
        f = Path(d) / "claims.csv"
        if not f.exists():
            print(f"  ({f} not found, skipped)")
            continue
        new = [r for r in csv.DictReader(open(f, encoding="utf-8")) if r["config"] in configs and r["config"] not in taken]
        for c in {r["config"] for r in new}:
            src[c] = str(f)
        taken |= {r["config"] for r in new}
        rows += new
    for r in rows:
        for k in ("status", "verdict", "details", "test", "level"):
            r["_" + k] = r.get(k, "")
    return rows, src


def read_keys(p):
    return {l.strip() for l in open(p, encoding="utf-8") if l.strip()} if p else None


# ---------------------------------------------------------------- units
def build_units(rows, kinds, alpha, only=None, skip=None):
    """per configuration: dict unit_key -> dict(study, var, test, body, data_sign, plus Counter q, minus Counter q)"""
    U = defaultdict(dict)
    for r in rows:
        if r["_status"] != "checked" or level_kind(r["_level"]) not in kinds:
            continue
        cs = E.claim_sign(r["direction"])
        if not cs:
            continue
        for v in E.parse_votes(r["_details"]):
            if only is not None and v["study"] not in only or skip and v["study"] in skip:
                continue
            if not E.clear_alpha(v, alpha):
                continue
            key = (v["study"], r["variable"], r["_test"], v["body"])
            u = U[r["config"]].setdefault(key, dict(study=v["study"], var=r["variable"], test=r["_test"], body=v["body"],
                                                    sign=v["sign"], plus=Counter(), minus=Counter()))
            (u["plus"] if cs == 1 else u["minus"])[r["qid"]] += 1
    return U


def add_majority_baseline(U):
    comp = {}
    for c in U:
        for k, u in U[c].items():
            comp[k] = u["sign"]
    by_vt = defaultdict(list)
    for (st, var, test, body), s in comp.items():
        by_vt[(var, test)].append((st, s))
    for c in U:
        for k, u in U[c].items():
            cnt = Counter(s for st, s in by_vt[(u["var"], u["test"])] if st != u["study"])
            u["maj"] = 1 if cnt[1] > cnt[-1] else -1 if cnt[-1] > cnt[1] else 0


class Config:
    """matrices of one configuration's units for the vectorised bootstrap"""

    def __init__(self, units, sidx, qidx):
        ks = sorted(units)
        n, nq = len(ks), len(qidx)
        self.keys = ks
        self.P = np.zeros((n, nq), dtype=np.float64)
        self.M = np.zeros((n, nq), dtype=np.float64)
        for i, k in enumerate(ks):
            for q, x in units[k]["plus"].items():
                self.P[i, qidx[q]] = x
            for q, x in units[k]["minus"].items():
                self.M[i, qidx[q]] = x
        self.I = ((self.P + self.M) > 0).astype(np.float64)
        self.nqu = self.I.sum(1)
        self.s = np.array([sidx[units[k]["study"]] for k in ks], dtype=np.int64)
        self.d = np.array([units[k]["sign"] for k in ks], dtype=np.float64)
        self.maj = np.array([units[k]["maj"] for k in ks], dtype=np.float64)
        p, m = self.P.sum(1), self.M.sum(1)
        self.dir = np.sign(p - m)
        self.ties = int(((p == m) & (p > 0)).sum())
        self.n = n

    def stats(self, ms, mq):
        """ms (B x nS), mq (B x nQ) multiplicities -> dict of arrays (B,) of the statistics"""
        nQ = mq.shape[1]
        if self.n == 0:
            nan = np.full(ms.shape[0], np.nan)
            return dict(agree=nan, plus=nan, maj=nan, agree_m=nan, upq=np.zeros(ms.shape[0]))
        P, M = mq @ self.P.T, mq @ self.M.T                   # B x n weighted claim counts
        dirb = np.sign(P - M)
        dec = (dirb != 0).astype(np.float64)
        wq = (mq @ self.I.T) / self.nqu                       # mean multiplicity of the unit's questions
        ws = ms[:, self.s]
        w = ws * wq * dec
        W = w.sum(1)
        ok = (dirb == self.d).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            agree = (w * ok).sum(1) / W
            plus = (w * (self.d == 1)).sum(1) / W
            hm = (self.maj != 0).astype(np.float64)
            Wm = (w * hm).sum(1)
            maj = (w * hm * (self.d == self.maj)).sum(1) / Wm
            agree_m = (w * hm * ok).sum(1) / Wm
        upq = (ws * dec * (mq @ self.I.T)).sum(1) / nQ
        return dict(agree=agree, plus=plus, maj=maj, agree_m=agree_m, upq=upq)


def ci(x, d=4):
    x = x[~np.isnan(x)]
    if not len(x):
        return None
    return [round(float(np.quantile(x, 0.025)), d), round(float(np.quantile(x, 0.975)), d)]


def boot_p(x):
    x = x[~np.isnan(x)]
    if not len(x):
        return None
    return float(min(1.0, 2 * min((x <= 0).mean(), (x >= 0).mean())))


def holm(ps):
    items = sorted(((k, p) for k, p in ps.items() if p is not None), key=lambda t: t[1])
    m, run, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = round(run, 4)
    return out


def interpret(lo, hi):
    if lo is None:
        return "not estimable"
    if lo > 0 or hi < 0:
        return "effect (95 % CI excludes 0)"
    if lo >= -EQUIV and hi <= EQUIV:
        return f"no effect larger than {EQUIV:g} points (95 % CI inside [-{EQUIV:g}, +{EQUIV:g}])"
    return "inconclusive"


def f3(x):
    return "   -  " if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:6.3f}"


# ---------------------------------------------------------------- one level set
def analyse(label, U, configs, qs, a):
    studies = sorted({u["study"] for c in U for u in U[c].values()})
    sidx = {s: i for i, s in enumerate(studies)}
    qidx = {q: i for i, q in enumerate(qs)}
    present = [c for c in configs if U.get(c)]
    C = {c: Config(U.get(c, {}), sidx, qidx) for c in configs}
    nS, nQ = len(studies), len(qs)
    res = dict(label=label, studies=nS, questions=nQ, configs={})
    print(f"\n==================== {label}: {nS} studies with clear units, {nQ} questions")
    if not nS:
        print("  no clear units")
        return res
    one_s, one_q = np.ones((1, nS)), np.ones((1, nQ))
    point = {c: {k: float(v[0]) for k, v in C[c].stats(one_s, one_q).items()} for c in configs}
    # bootstrap, in chunks (memory), same resamples for every configuration (paired)
    rng = np.random.default_rng(a.seed)
    Ms = rng.multinomial(nS, [1 / nS] * nS, size=a.boot).astype(np.float64)
    Mq = rng.multinomial(nQ, [1 / nQ] * nQ, size=a.boot).astype(np.float64)
    B = {c: defaultdict(list) for c in configs}
    for i in range(0, a.boot, a.chunk):
        for c in configs:
            for k, v in C[c].stats(Ms[i:i + a.chunk], Mq[i:i + a.chunk]).items():
                B[c][k].append(v)
    B = {c: {k: np.concatenate(v) for k, v in d.items()} for c, d in B.items()}

    print(f"\n{'config':19s} {'units':>5s} {'ties':>4s} {'agree':>6s} {'95% CI':>16s} {'always+':>7s} {'LOSO maj':>8s}"
          f" {'units/q':>7s}   agree - majority (points, 95% CI, units with a majority)")
    for c in configs:
        p, b, k = point[c], B[c], C[c]
        dm = 100 * (b["agree_m"] - b["maj"])
        r = dict(units_decided=int((k.dir != 0).sum()), ties_dropped=k.ties, agree=p["agree"], agree_ci95=ci(b["agree"]),
                 always_increases=p["plus"], loso_majority=p["maj"], agree_where_majority=p["agree_m"],
                 diff_vs_majority=None if math.isnan(p["agree_m"]) or math.isnan(p["maj"])
                 else round(100 * (p["agree_m"] - p["maj"]), 1), diff_vs_majority_ci95=ci(dm, 1),
                 units_per_question=round(p["upq"], 3), units_per_question_ci95=ci(b["upq"], 2))
        res["configs"][c] = r
        cis = "" if r["agree_ci95"] is None else f"[{r['agree_ci95'][0]:.3f}, {r['agree_ci95'][1]:.3f}]"
        print(f"{c:19s} {r['units_decided']:5d} {k.ties:4d} {f3(p['agree'])} {cis:>16s} {f3(p['plus']):>7s} "
              f"{f3(p['maj']):>8s} {p['upq']:7.2f}   {r['diff_vs_majority']} {r['diff_vs_majority_ci95']}")

    def contrast(x, y):
        if x not in present or y not in present:
            return None
        da = 100 * (B[x]["agree"] - B[y]["agree"])
        dy = B[x]["upq"] - B[y]["upq"]
        return dict(agreement=round(100 * (point[x]["agree"] - point[y]["agree"]), 2), agreement_ci95=ci(da, 1),
                    p_agreement=boot_p(da),
                    units_per_question=round(point[x]["upq"] - point[y]["upq"], 3), units_per_question_ci95=ci(dy, 2),
                    p_units=boot_p(dy))

    # primary
    pc = contrast(*PRIMARY)
    name = f"{PRIMARY[0]} - {PRIMARY[1]}"
    print(f"\nPRIMARY CONTRAST {name} (agreement, points; two-sided, alpha 0.05, not adjusted)")
    if pc:
        lo, hi = pc["agreement_ci95"] or (None, None)
        pc["interpretation"] = interpret(lo, hi)
        print(f"  {pc['agreement']:+.1f} points, 95 % CI {pc['agreement_ci95']}, p = {f3(pc['p_agreement'])}  ->  "
              f"{pc['interpretation']}")
        print(f"  units per question {pc['units_per_question']:+.2f}, 95 % CI {pc['units_per_question_ci95']}, "
              f"p = {f3(pc['p_units'])}")
    else:
        print("  not available (configuration missing)")
    res["primary"] = {name: pc}

    def family(pairs, title):
        est = {f"{x} - {y}": contrast(x, y) for x, y in pairs}
        est = {k: v for k, v in est.items() if v}
        ha = holm({k: v["p_agreement"] for k, v in est.items()})
        hy = holm({k: v["p_units"] for k, v in est.items()})
        print(f"\n{title}")
        print(f"  {'difference':38s} {'agree':>7s} {'95% CI':>18s} {'p':>6s} {'Holm':>6s}   {'units/q':>7s} "
              f"{'95% CI':>16s} {'p':>6s} {'Holm':>6s}")
        for k, v in est.items():
            v["holm_agreement"], v["holm_units"] = ha.get(k), hy.get(k)
            ca = "" if v["agreement_ci95"] is None else f"[{v['agreement_ci95'][0]:+.1f}, {v['agreement_ci95'][1]:+.1f}]"
            cu = "" if v["units_per_question_ci95"] is None else \
                f"[{v['units_per_question_ci95'][0]:+.2f}, {v['units_per_question_ci95'][1]:+.2f}]"
            print(f"  {k:38s} {v['agreement']:+7.1f} {ca:>18s} {f3(v['p_agreement'])} {f3(v['holm_agreement'])}   "
                  f"{v['units_per_question']:+7.2f} {cu:>16s} {f3(v['p_units'])} {f3(v['holm_units'])}")
        return est

    res["secondary"] = family(SECONDARY, "SECONDARY CONTRASTS (Holm within agreement and within units per question)")
    res["v1_pairs_exploratory"] = family(V1_PAIRS, "v1 PAIRS RE-ANALYSED (exploratory family, Holm within it)")
    res["boot"], res["seed"] = a.boot, a.seed
    return res, C


# ---------------------------------------------------------------- verdict shares over all claims
def verdict_shares(rows, configs):
    print("\nVERDICT SHARES OVER ALL GENERATED CLAIMS (not testable = any status other than checked)")
    cols = ["supported", "contradicted", "mixed", "no_effect", "no_data", "not_testable"]
    print(f"  {'config':19s} {'claims':>6s} " + " ".join(f"{c:>12s}" for c in cols))
    out = {}
    for c in configs:
        rs = [r for r in rows if r["config"] == c]
        if not rs:
            continue
        cnt = Counter(r["_verdict"] if r["_status"] == "checked" else "not_testable" for r in rs)
        nt = Counter(r["_status"] for r in rs if r["_status"] != "checked")
        lv = Counter(level_kind(r["_level"]) for r in rs if r["_status"] == "checked")
        out[c] = dict(claims=len(rs), shares={k: round(cnt[k] / len(rs), 4) for k in cols}, counts=dict(cnt),
                      not_testable_reasons=dict(nt), checked_levels=dict(lv))
        print(f"  {c:19s} {len(rs):6d} " + " ".join(f"{cnt[k] / len(rs):12.3f}" for k in cols))
    return out


# ---------------------------------------------------------------- v1-style agreement (for comparison)
def v1_style(rows, configs, alpha):
    """v1 rule: unit with the claimed direction, every level, unweighted share over units"""
    out = {}
    for c in configs:
        seen = {}
        for r in rows:
            if r["config"] != c or r["_status"] != "checked":
                continue
            cs = E.claim_sign(r["direction"])
            if not cs:
                continue
            for v in E.parse_votes(r["_details"]):
                if E.clear_alpha(v, alpha):
                    seen[(v["study"], r["variable"], r["_test"], v["body"], cs)] = v["sign"] == cs
        if seen:
            out[c] = dict(units=len(seen), agree=round(sum(seen.values()) / len(seen), 4))
    return out


# ---------------------------------------------------------------- magnitude
NUM = r"(\d+(?:\.\d+)?)"
VAL_RE = re.compile(r"(-?\d*\.?\d+(?:e[+-]?\d+)?)\s*\(n=\d+\)\s+vs\s+.*?(-?\d*\.?\d+(?:e[+-]?\d+)?)\s*\(n=\d+\)", re.I)


def parse_magnitude(text, cs):
    """claimed relative change as a signed interval in % (lo, hi, mid, kind), or None if not parsable"""
    s = str(text or "").lower().replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-").strip()
    if not re.search(r"\d", s):
        return None
    pct_ = "%" in s or "percent" in s
    fold = bool(re.search(r"fold|times|\d\s*x\b|\u00d7", s)) and not pct_
    if not pct_ and not fold:
        return None                                      # absolute values (e.g. mL/g) are not relative changes
    if re.match(r"^\s*\+", s):
        sign = 1
    elif re.match(r"^\s*-\s*\d", s):
        sign = -1
    elif re.search(r"decreas|reduc|lower|drop|declin|loss|inhibit", s):
        sign = -1
    elif re.search(r"increas|higher|enhanc|improv|rise|gain|boost", s):
        sign = 1
    else:
        sign = cs or 1                                   # no sign in the text: the claim's direction
    s2 = re.sub(r"^\s*[-+]\s*", "", s)
    # numbers to unsigned % change; N-fold -> (N - 1) x 100 %, an N-fold drop -> (1 - 1/N) x 100 %
    conv = (lambda v: v) if not fold else (lambda v: (v - 1) * 100) if sign > 0 else \
        (lambda v: (1 - 1 / v) * 100 if v > 0 else 0.0)
    m = re.search(NUM + r"\s*(?:%|-?fold|times)?\s*(?:-|to)\s*" + NUM, s2)
    if m:
        lo, hi = sorted([conv(float(m[1])), conv(float(m[2]))])
        kind, mid = "range", (lo + hi) / 2
    else:
        x = conv(float(re.search(NUM, s2)[1]))
        if re.search(r"at least|>=|\u2265|minimum|no less than", s2):
            lo, hi, kind, mid = x, math.inf, "at_least", x
        elif re.search(r"more than|greater than|over|exceed|above|>", s2):
            lo, hi, kind, mid = x, math.inf, "more_than", x
        else:
            lo, hi, kind, mid = 0.5 * x, 1.5 * x, "about", x
    if sign < 0:
        lo, hi, mid = -hi, -lo, -mid
    return dict(lo=lo, hi=hi, mid=mid, kind=kind, unit="fold" if fold else "%")


def inside(obs, iv):
    if iv["kind"] == "more_than":
        return iv["lo"] < obs < iv["hi"]
    return iv["lo"] <= obs <= iv["hi"]


def magnitude(rows, configs, a, only=None, skip=None):
    print("\nMAGNITUDE (section 6; treatment and temperature tests, direct + indirect levels, claim x study pairs)")
    pairs, unparsed = [], Counter()
    for r in rows:
        if r["config"] not in configs or r["_status"] != "checked" or r["_test"] not in ("treatment", "temperature_regime"):
            continue
        if level_kind(r["_level"]) not in ("direct", "indirect") or not str(r.get("magnitude", "")).strip():
            continue
        cs = E.claim_sign(r["direction"])
        try:
            iv = parse_magnitude(r["magnitude"], cs)
        except Exception:
            iv = None
        if not iv:
            unparsed[r["config"]] += 1
            continue
        for v in E.parse_votes(r["_details"]):
            if only is not None and v["study"] not in only or skip and v["study"] in skip:
                continue
            m = VAL_RE.search(v["body"])
            if not m:
                continue
            t, ref = float(m[1]), float(m[2])
            if ref <= 0 or t < 0:
                continue
            obs = 100 * (t / ref - 1)
            same = obs * iv["mid"] > 0
            pairs.append(dict(config=r["config"], qid=r["qid"], run=r["run"], h=r["h"], magnitude=r["magnitude"],
                              lo=iv["lo"], hi=iv["hi"], mid=iv["mid"], kind=iv["kind"], study=v["study"],
                              observed_pct=round(obs, 2), inside=inside(obs, iv), same_sign=same,
                              abs_log_ratio=round(abs(math.log(obs / iv["mid"])), 4) if same else None))
    out = {}
    print(f"  {'config':19s} {'claims':>6s} {'unparsed':>8s} {'pairs':>6s} {'inside':>7s} {'opp/zero':>8s} "
          f"{'med|log r|':>10s}")
    for c in configs:
        ps = [p for p in pairs if p["config"] == c]
        if not ps and not unparsed[c]:
            continue
        ncl = len({(p["qid"], p["run"], p["h"]) for p in ps})
        lr = sorted(p["abs_log_ratio"] for p in ps if p["abs_log_ratio"] is not None)
        med = lr[len(lr) // 2] if lr and len(lr) % 2 else (lr[len(lr) // 2 - 1] + lr[len(lr) // 2]) / 2 if lr else None
        out[c] = dict(claims=ncl, unparsed=unparsed[c], pairs=len(ps),
                      inside_share=round(sum(p["inside"] for p in ps) / len(ps), 4) if ps else None,
                      opposite_or_zero_share=round(sum(not p["same_sign"] for p in ps) / len(ps), 4) if ps else None,
                      median_abs_log_ratio=None if med is None else round(med, 4))
        o = out[c]
        print(f"  {c:19s} {ncl:6d} {unparsed[c]:8d} {len(ps):6d} {f3(o['inside_share']):>7s} "
              f"{f3(o['opposite_or_zero_share']):>8s} {f3(o['median_abs_log_ratio']):>10s}")
    return out, pairs


# ---------------------------------------------------------------- main
def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if math.isnan(x) or math.isinf(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default="all", help="all | v1 | comma-separated list")
    ap.add_argument("--dirs", nargs="*", default=["agentes_v5", "agentes_v4", "agentes_v3", "agentes_v2"],
                    help="run directories with claims.csv; the first one that has a configuration wins")
    ap.add_argument("--source", choices=["known", "heldout"], default="known")
    ap.add_argument("--rq2", default="rq2")
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--chunk", type=int, default=500, help="resamples per block (memory only, no effect on results)")
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--only-studies")
    ap.add_argument("--skip-studies")
    ap.add_argument("--out", default="protocolo")
    a = ap.parse_args()
    configs = ALL if a.configs == "all" else V1 if a.configs == "v1" else [c.strip() for c in a.configs.split(",")]
    rows, src = load(a, configs)
    if not rows:
        sys.exit("no claims found")
    print("claims per configuration (file):")
    for c in configs:
        n = sum(r["config"] == c for r in rows)
        print(f"  {c:19s} {n:6d}  {src.get(c, 'MISSING')}")
    only, skip = read_keys(a.only_studies), read_keys(a.skip_studies)
    qs = sorted({r["qid"] for r in rows})
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    tag = "" if a.source == "known" else "_heldout"
    summary = dict(protocol="PROTOCOL_v2.md sections 3-6", source=a.source, files=src, configs=configs,
                   alpha=a.alpha, boot=a.boot, seed=a.seed, only_studies=a.only_studies, skip_studies=a.skip_studies,
                   questions=len(qs), level_sets={})
    for label, kinds in LEVEL_SETS.items():
        U = build_units(rows, kinds, a.alpha, only, skip)
        add_majority_baseline(U)
        r = analyse(label, U, configs, qs, a)
        if isinstance(r, tuple):
            r, C = r
            with open(out / f"units_{label}{tag}.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["config", "study", "variable", "test", "body", "data_sign", "claims_plus", "claims_minus",
                            "majority_direction", "questions", "loso_majority"])
                for c in configs:
                    for k in C[c].keys:
                        u = U[c][k]
                        p, m = sum(u["plus"].values()), sum(u["minus"].values())
                        w.writerow([c, u["study"], u["var"], u["test"], u["body"], u["sign"], p, m,
                                    1 if p > m else -1 if m > p else 0,
                                    ";".join(sorted(set(u["plus"]) | set(u["minus"]))), u["maj"]])
        summary["level_sets"][label] = r
    summary["verdict_shares_all_claims"] = verdict_shares(rows, configs)
    summary["v1_rule_agreement_for_comparison"] = v1_style(rows, configs, a.alpha)
    print("\nv1 rule for comparison (directional units, every level, unweighted): " +
          ", ".join(f"{c} {v['agree']:.3f} ({v['units']})" for c, v in summary["v1_rule_agreement_for_comparison"].items()))
    summary["magnitude"], pairs = magnitude(rows, configs, a, only, skip)
    if pairs:
        with open(out / f"magnitude_pairs{tag}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(pairs[0]))
            w.writeheader()
            w.writerows(pairs)
    sfx = tag + ("" if a.configs == "all" else "_" + a.configs.replace(",", "_"))
    with open(out / f"summary{sfx}.json", "w", encoding="utf-8") as fh:
        json.dump(clean(summary), fh, indent=1)
    print(f"\nwritten: {out}/summary{sfx}.json, units_*{tag}.csv, magnitude_pairs{tag}.csv")


if __name__ == "__main__":
    main()
