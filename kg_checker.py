#!/usr/bin/env python3
"""Shared checker: the verified database, the anchoring of free-text claims, the scope rules and the
within-study tests. Used by kg_comprobar.py (graph relations) and kg_agentes.py (hypotheses).
See kg_comprobar.py for the description of the tests and verdicts."""
import argparse
import copy
import csv
import hashlib
import json
import random
import re
import sqlite3
import statistics
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kg_anclar import (TREATMENT_FAMILIES, INHIBITOR_RULES, VAR_RULES, TEMP_RULES, RELATED_ONLY,  # noqa: E402
                       COMPOSITION, GENERIC_SUBSTRATE, core_name, head_words, sing)

SIGN = {"increases": 1, "improves": 1, "decreases": -1, "inhibits": -1}
FLIP = r"\b(drop\w*|decreas\w*|declin\w*|reduc\w*|loss|lower\w*|fall\w*|inhibition|acidic|acidification)\b"
# claims about thresholds or optima are not monotone: a within-study difference or correlation cannot test them
THRESHOLD = r"\b(balanced|close|proper|appropriate|adequate|suitable|post-?treatment|phase|stage|above|below|over|under|exceed\w*|threshold|extreme|excess\w*|optim\w*|sub-?optimal|beyond|too|range|between|outside|limit\w*|critical)\b|\d"
# what the database can test. Process-state variables (VFA, TAN, pH, COD, alkalinity) are measured sometimes on the
# feedstock and sometimes in the reactor, so their correlations do not test process claims; design variables (HRT, OLR)
# are set by the experimenter, so they are not outcomes of a treatment.
DESIGN = {"temperature_c", "olr", "hrt_days", "isr", "vs_pct", "cn_ratio", "lignin_pct", "lipid_pct",
          "protein_pct", "carbohydrate_pct", "cellulose_pct", "hemicellulose_pct", "N_pct", "C_pct"}
OUTCOME = {"bmp_ultimate_ml_g_vs", "bmp_rmax_ml_g_vs_d", "bmp_lag_days", "biodegradability_apparent",
           "ch4_content_pct", "vs_removal_pct", "cod_removal_pct"}
CHEMISTRY = {("ph_initial", "fan_reported_mg_l"), ("fan_reported_mg_l", "bmp_lag_days")}
# cod_g_l is total COD of the substrate (claims are about soluble COD); ts_pct is the substrate's, not the reactor's
TREATMENT_TARGETS = OUTCOME | {"lignin_pct", "cellulose_pct", "hemicellulose_pct", "vfa_total_mg_l", "tan_mg_l"}
EVIDENCE_NONMONOTONE = (r"optim\w*|\brange\b|threshold|\babove\b|\bbelow\b|exceed\w*|higher than \d|lower than \d|"
                        r"more than \d|less than \d|up to \d|\d+(\.\d+)? ?(to|-|–) ?\d+(\.\d+)? ?(g|mg|%|°|c\b)|"
                        r"both (the )?(lower|low) and (the )?higher|\d+(\.\d+)? to \d|increased to \d|"
                        r"after \d+ ?(min|h)|\bdose|dosage")
CONTROL = r"untreated|control|\braw\b|without|non-?pretreated|no pretreat|not pretreated|blank|reference"
ABS_THRESHOLD = {"ph_initial": 0.1, "temperature_c": 1.0}
TEMP_OTHER = {"thermophilic": "mesophilic", "psychrophilic": "mesophilic", "mesophilic": "thermophilic"}


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v); i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    sx = sum((a - mx) ** 2 for a in rx) ** .5; sy = sum((b - my) ** 2 for b in ry) ** .5
    return None if sx == 0 or sy == 0 else sum((a - mx) * (b - my) for a, b in zip(rx, ry)) / (sx * sy)


def diff_vote(code, a, b):
    """+1 if median(a) clearly above median(b), -1 if clearly below, 0 otherwise"""
    ma, mb = statistics.median(a), statistics.median(b)
    thr = ABS_THRESHOLD.get(code, 0.05 * abs(mb) if mb else 1e-9)
    return (1 if ma - mb > thr else -1 if mb - ma > thr else 0), ma, mb


def verdict(votes, stated):
    agree = sum(v == stated for v in votes); against = sum(v == -stated for v in votes)
    if not votes:
        return "no_data"
    if agree + against == 0:
        return "no_effect"
    if agree >= 2 / 3 * (agree + against):
        return "supported"
    if against >= 2 / 3 * (agree + against):
        return "contradicted"
    return "mixed"


def openalex_dois(wids, cache_path, mailto):
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [w for w in wids if w not in cache]
    for i, w in enumerate(todo, 1):
        url = f"https://api.openalex.org/works/{w}?select=id,doi" + (f"&mailto={mailto}" if mailto else "")
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                d = json.load(r)
            cache[w] = (d.get("doi") or "").replace("https://doi.org/", "").lower()
        except Exception as e:  # network: leave unmapped, retry next run
            print(f"  OpenAlex {w}: {type(e).__name__}")
        if i % 25 == 0:
            print(f"  OpenAlex {i}/{len(todo)}")
        time.sleep(0.12)
    cache_path.write_text(json.dumps(cache, indent=1))
    return cache


SUBSTRATE_ACRONYMS = {"was": "waste activated sludge", "fw": "food waste", "ofmsw": "organic fraction of municipal solid waste",
                      "ps": "primary sludge", "ss": "sewage sludge", "pm": "pig manure", "dm": "dairy manure"}


class CheckDB:
    """The verified database as the checker sees it: held-out studies out, one value per record and variable,
    duplicate studies (same article) counted once."""

    def __init__(self, db, heldout="heldout.txt", heldout_year=2025, verbose=True, only_heldout=False):
        con = sqlite3.connect(db)
        q = lambda s: con.execute(s).fetchall()
        held_dois = {l.strip().lower() for l in open(heldout) if l.strip() and not l.startswith("#")} \
            if heldout and Path(heldout).exists() else set()
        self.studies = {}
        for sid, key, doi, yr, title in q("select id, study_key, doi, year, title from studies"):
            held = (doi or "").lower() in held_dois or (yr or 0) >= heldout_year
            if held != only_heldout:          # RQ2: only_heldout=True keeps just the held-out studies
                continue
            self.studies[sid] = dict(key=key, doi=(doi or "").lower(),
                                     title=re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip())
        classes = dict(q("select id, name from substrate_classes"))
        self.subs = {sid: dict(name=n, cls=classes.get(c, "unknown"), head=head_words(n))
                     for sid, n, c in q("select id, name, substrate_class_id from substrates")}
        self.recs = {}
        for rid, sid, subid, lab, cos, tr, fs, inh in q(
                "select id, study_id, substrate_id, treatment_label, co_substrate, temperature_regime, functional_state, "
                "primary_inhibitor from residue_records"):
            if sid in self.studies:
                self.recs[rid] = dict(study=sid, sub=subid, cls=self.subs.get(subid, {}).get("cls", "unknown"),
                                      text=" ".join([self.subs.get(subid, {}).get("name", ""), lab or "", cos or ""]).lower(),
                                      temp=tr or "", state=fs or "", inhib=(inh or "").lower(), vals={})
        derived_vars = {c for (c,) in q("select code from variables where variable_group = 'derived'")}
        for rid, code, val, der in q("select m.record_id, v.code, m.value_numeric, m.is_derived from measurements m "
                                     "join variables v on v.id = m.variable_id"):
            if rid in self.recs and val is not None and (not der or code in derived_vars):
                self.recs[rid]["vals"].setdefault(code, val)          # one value per record and variable
        self.by_study = defaultdict(list)
        for rid, r in self.recs.items():
            self.by_study[r["study"]].append(r)
        # the same article ingested twice (e.g. "Zhang_2018" and "Zhang_2018__10.1038/...") would vote twice
        fp = {sid: {(c, round(v, 3)) for r in rs for c, v in r["vals"].items()} for sid, rs in self.by_study.items()}
        self.dup = {}
        order = sorted(fp, key=lambda x: (-len(fp[x]), x))
        for i, s1 in enumerate(order):
            if s1 in self.dup or not fp[s1]:
                continue
            for s2 in order[i + 1:]:
                if s2 not in self.dup and fp[s2] and len(fp[s1] & fp[s2]) >= 0.8 * min(len(fp[s1]), len(fp[s2])):
                    self.dup[s2] = s1
        # ... or extracted twice with different coverage (same title, partly different values): keep the richer one
        by_title = defaultdict(list)
        for sid in order:
            t = self.studies[sid]["title"]
            if sid not in self.dup and len(t) > 20:
                by_title[t].append(sid)
        for sids in by_title.values():
            for s2 in sids[1:]:
                self.dup[s2] = sids[0]
        for s2 in self.dup:
            del self.by_study[s2]
        if verbose and self.dup:
            print("duplicate studies (same article) counted once: " +
                  "; ".join(f"{self.studies[s2]['key']} = {self.studies[s1]['key']}" for s2, s1 in self.dup.items()))
        self.doi_study = {s["doi"]: self.dup.get(sid, sid) for sid, s in self.studies.items() if s["doi"]}

    def fold(self, sid, seed=20261126):
        """0 or 1: a fixed random half of the studies (order by a hash of the study key, then alternate), for feedback
        on one half and evaluation on the other"""
        if getattr(self, "_folds", (None,))[0] != seed:
            order = sorted(self.by_study, key=lambda s: hashlib.sha1(f"{seed}-{self.studies[s]['key']}".encode()).hexdigest())
            self._folds = (seed, {s: i % 2 for i, s in enumerate(order)})
        return self._folds[1].get(sid)

    def subset(self, f, seed=20261126):
        """a view of the database with only the studies of fold f"""
        v = copy.copy(self)
        v.by_study = {sid: rs for sid, rs in self.by_study.items() if self.fold(sid, seed) == f}
        return v

    # -------------------------------------------------------------- anchoring free text (hypothesis claims)
    def substrate_ids(self, phrase):
        """database substrates whose main phrase ends with the words of phrase (same rule as kg_anclar)"""
        phrase = re.sub(r"\([^)]*\)", " ", (phrase or "").lower()).strip()     # "waste activated sludge (WAS)"
        phrase = SUBSTRATE_ACRONYMS.get(phrase, phrase)
        nw = [sing(w) for w in re.split(r"[^a-z0-9/]+", phrase) if w]
        if not nw or " ".join(nw) in GENERIC_SUBSTRATE:
            return set()
        return {sid for sid, s in self.subs.items() if len(s["head"]) >= len(nw) and s["head"][-len(nw):] == nw
                and not (re.search(r"digestate|inocul", s["name"].lower()) and not re.search(r"digestate|inocul", phrase))}

    @staticmethod
    def normalize_phrase(name):
        """free-text wording -> the wording the variable rules know ("rate of methane production" -> "methane production
        rate", "hemicellulose content" -> "hemicellulose"); used for hypothesis claims only"""
        n = re.sub(r"\([^)]*\)", " ", (name or "").lower())
        n = re.sub(r"\b(relative|overall|initial|final|total|specific|apparent|cumulative)\s+", "", n)
        n = re.sub(r"\b(rate|rates) of (methane|biogas) production\b", r"\2 production rate", n)
        n = re.sub(r"\b(yield|yields) of (methane|biogas)( production)?\b", r"\2 yield", n)
        n = re.sub(r"\b(methane|biogas) yields\b", r"\1 yield", n)
        n = re.sub(r"\b(content|contents|concentration|concentrations|fraction|level|levels|percentage)\b$", "", n.strip())
        return re.sub(r"\s+", " ", n).strip()

    @staticmethod
    def anchor_phrase(name, kind):
        """anchors (same structure as anchor_map.json) for a phrase of a given kind:
        pretreatment | additive | temperature_regime | operating_variable | composition | inhibitor | outcome"""
        name = (name or "").lower().strip()
        an = {}
        if kind in ("pretreatment", "additive"):
            for fam, pat, _ in TREATMENT_FAMILIES:
                if re.search(pat, name):
                    an["treatment"] = [dict(target=fam, strength="exact")]; break
        if kind == "temperature_regime":
            for pat, val in TEMP_RULES:
                if re.search(pat, name):
                    an["temperature_regime"] = [dict(target=val, strength="exact")]; break
        if kind == "inhibitor":
            for fam, pat, _ in INHIBITOR_RULES:
                if re.search(pat, name):
                    an["primary_inhibitor"] = [dict(target=fam, strength="exact")]; break
        if kind in ("operating_variable", "composition", "outcome", "temperature_regime"):
            for pat, code in VAR_RULES:
                if re.search(pat, name):
                    core = core_name(name); m = re.search(pat, core)
                    exact = bool(m) and m.group(0).strip() == core and not re.search(RELATED_ONLY, name)
                    an["variable"] = [dict(target=code, strength="exact" if exact else "related")]; break
        return an

    # -------------------------------------------------------------- the test
    @staticmethod
    def var_of(an, name):
        v = an.get("variable", [])
        if not v:
            return None, 1
        flip = -1 if v[0]["strength"] == "related" and re.search(FLIP, name) else 1
        return v[0]["target"], flip

    def scope(self, src, src_an, tgt, code, evidence="", threshold_re=None):
        """None if the claim is in scope, else the reason it is not"""
        thr = threshold_re or THRESHOLD
        if re.search(thr, src) or re.search(thr, tgt) or re.search(EVIDENCE_NONMONOTONE, (evidence or "").lower()):
            return "threshold_or_optimum_claim"
        if "treatment" in src_an or "temperature_regime" in src_an:
            if code not in (TREATMENT_TARGETS if "treatment" in src_an else OUTCOME):
                return "target_not_an_outcome_of_the_source"
        elif "variable" in src_an:
            x, _ = self.var_of(src_an, src)
            if not ((x in DESIGN and code in OUTCOME) or (x, code) in CHEMISTRY):
                return "correlation_out_of_scope (state or design variable)"
        elif code not in OUTCOME:
            return "target_not_an_outcome_of_the_source"
        return None

    def votes(self, src, an, code, keep=None):
        """(test, [(study id, vote, detail)]) for source with anchors an against variable code.
        keep(record) -> bool restricts the records (e.g. to one substrate); None keeps all."""
        res = []
        by_study = {sid: [r for r in rs if keep is None or keep(r)] for sid, rs in self.by_study.items()}
        if "treatment" in an:
            fam = an["treatment"][0]["target"]
            dbpat = next(p for f, _, p in TREATMENT_FAMILIES if f == fam)
            for sid, rs in by_study.items():
                t = [r["vals"][code] for r in rs if code in r["vals"] and re.search(dbpat, r["text"])]
                ctl = [r["vals"][code] for r in rs if code in r["vals"] and not re.search(dbpat, r["text"])
                       and re.search(CONTROL, r["text"])]
                if t and ctl:
                    v, mt, mu = diff_vote(code, t, ctl)
                    res.append((sid, v, f"{fam}: {mt:.3g} (n={len(t)}) vs control {mu:.3g} (n={len(ctl)})"))
            return "treatment", res
        if "temperature_regime" in an:
            reg = an["temperature_regime"][0]["target"]; oth = TEMP_OTHER[reg]
            for sid, rs in by_study.items():
                t = [r["vals"][code] for r in rs if code in r["vals"] and r["temp"].startswith(reg)]
                u = [r["vals"][code] for r in rs if code in r["vals"] and r["temp"].startswith(oth)]
                if t and u:
                    v, mt, mu = diff_vote(code, t, u)
                    res.append((sid, v, f"{reg} {mt:.3g} (n={len(t)}) vs {oth} {mu:.3g} (n={len(u)})"))
            return "temperature_regime", res
        if "variable" in an:
            x, _ = self.var_of(an, src)
            if x == code:
                return "same_variable", []
            for sid, rs in by_study.items():
                pts = [(r["vals"][x], r["vals"][code]) for r in rs if x in r["vals"] and code in r["vals"]]
                if len(pts) >= 4 and len({p[0] for p in pts}) >= 3:
                    rho = spearman([p[0] for p in pts], [p[1] for p in pts])
                    if rho is not None:
                        res.append((sid, 1 if rho >= .3 else -1 if rho <= -.3 else 0, f"rho={rho:.2f} (n={len(pts)})"))
            return "correlation", res
        for kind in ("primary_inhibitor", "functional_state"):
            if kind in an:
                tgt = an[kind][0]["target"]
                if kind == "primary_inhibitor":
                    dbpat = next(p for f, _, p in INHIBITOR_RULES if f == tgt)
                    hit = lambda r: bool(re.search(dbpat, r["inhib"]))
                else:
                    hit = lambda r: r["state"] in tgt.split("/")
                for sid, rs in by_study.items():
                    t = [r["vals"][code] for r in rs if code in r["vals"] and hit(r)]
                    u = [r["vals"][code] for r in rs if code in r["vals"] and not hit(r)]
                    if t and u:
                        v, mt, mu = diff_vote(code, t, u)
                        res.append((sid, v, f"{tgt}: {mt:.3g} (n={len(t)}) vs others {mu:.3g} (n={len(u)})"))
                return kind, res
        return "untestable_source", []

    def check(self, src, src_an, rel_sign, tgt, tgt_an, evidence="", own=(), keep=None, threshold_re=None):
        """full check of one signed claim; returns dict with verdicts, or dict(skip=reason)"""
        code, tflip = self.var_of(tgt_an, tgt)
        if not code:
            return dict(skip="outcome_not_a_database_variable")
        reason = self.scope(src, src_an, tgt, code, evidence, threshold_re)
        if reason:
            return dict(skip=reason, variable=code)
        _, sflip = self.var_of(src_an, src) if "variable" in src_an else (None, 1)
        stated = rel_sign * tflip * sflip
        test, res = self.votes(src, src_an, code, keep)
        if test in ("untestable_source", "same_variable"):
            return dict(skip=test, variable=code)
        own = set(own)
        indep = [r for r in res if r[0] not in own]
        return dict(variable=code, stated=stated, test=test, n_studies=len(res), n_studies_independent=len(indep),
                    votes_for=sum(v == stated for _, v, _ in indep), votes_against=sum(v == -stated for _, v, _ in indep),
                    votes_none=sum(v == 0 for _, v, _ in indep),
                    verdict_independent=verdict([v for _, v, _ in indep], stated),
                    verdict_all=verdict([v for _, v, _ in res], stated),
                    details=" | ".join(f"{self.studies[s]['key']}: {'+' if v > 0 else '-' if v < 0 else '0'} {d}"
                                       for s, v, d in indep[:8]))
