#!/usr/bin/env python3
"""Blind human audit of the checker (protocol v2, section 7).

  muestra   draws the stratified sample of 180 checked claims from the v1 runs (seed 20261128): 60 supported,
            60 contradicted, 60 mixed or no effect, spread over configurations and questions, identical claims once.
            Writes three files in --out (default auditoria/):
              audit_rater1.csv, audit_rater2.csv   the same blind sheet for each author: question, hypothesis, claim,
                                                   the checker's test and variable, the study data it used (numbers
                                                   only: the checker's per-study signs and its verdict are removed),
                                                   the records of those studies in the database, and empty columns to
                                                   fill in;
              audit_key.csv                        configuration, run, verdict, level, votes: NOT for the raters.
  kappa     reads the two filled sheets (and, later, the consensus sheet) and writes Cohen's kappa per field and the
            agreement of the checker's verdict with the human reading of the data.

Fields to fill in (one word each, as listed):
  r_extraction_correct     yes / no          the claim says what the hypothesis says
  r_substrate_match        same / class / different   substrate of the claim vs the records used
  r_conditions_compatible  yes / no          conditions of the claim vs those of the records used
  r_control_appropriate    yes / no          the comparison (treated vs control, regime vs regime, correlation) fits
  r_direction              supports / contradicts / unclear   what the study data say about the claim's direction
  r_magnitude              inside / outside / na   the data vs the claim's magnitude (na: no magnitude, or not assessable)
  r_notes                  free text

Usage:
  python3 kg_auditoria.py muestra
  python3 kg_auditoria.py kappa --rater1 auditoria/audit_rater1.csv --rater2 auditoria/audit_rater2.csv
  python3 kg_auditoria.py kappa ... --consensus auditoria/audit_consensus.csv
"""
import argparse
import csv
import json
import random
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = {
    "r_extraction_correct": ("yes", "no"),
    "r_substrate_match": ("same", "class", "different"),
    "r_conditions_compatible": ("yes", "no"),
    "r_control_appropriate": ("yes", "no"),
    "r_direction": ("supports", "contradicts", "unclear"),
    "r_magnitude": ("inside", "outside", "na"),
}
STRATA = {"supported": ("supported",), "contradicted": ("contradicted",), "mixed_or_no_effect": ("mixed", "no_effect")}
SHEET_COLS = ["audit_id", "question", "hypothesis", "claim", "factor", "direction", "outcome", "substrate",
              "conditions", "magnitude", "test", "variable", "study_data", "study_records"] + list(FIELDS) + ["r_notes"]
KEY_COLS = ["audit_id", "stratum", "verdict", "qid", "config", "run", "h", "level", "n_studies", "votes_for",
            "votes_against", "details"]


def blind_details(details):
    """remove the checker's per-study sign (+ / - / 0) and keep the numbers: 'Key: + rho=0.40 (n=4)' -> 'Key: rho=0.40 (n=4)'"""
    return re.sub(r":\s[+\-0]\s", ": ", details or "")


def study_keys(details):
    return [p.split(": ", 1)[0].strip() for p in (details or "").split(" | ") if ": " in p]


def study_records(con, keys, cache={}):
    out = []
    for k in keys:
        if k not in cache:
            rows = con.execute(
                "select s.name, r.treatment_label, r.temperature_regime, st.doi from studies st "
                "join residue_records r on r.study_id = st.id left join substrates s on s.id = r.substrate_id "
                "where st.study_key = ?", (k,)).fetchall()
            subs = sorted({(r[0] or "?") for r in rows})[:4]
            labs = sorted({(r[1] or "") for r in rows if r[1]})[:4]
            temps = sorted({(r[2] or "") for r in rows if r[2]})
            doi = next((r[3] for r in rows if r[3]), "")
            cache[k] = (f"{k} [{doi or 'no DOI'}]: {len(rows)} records; substrates: {'; '.join(subs)}"
                        + (f"; treatments: {'; '.join(labs)}" if labs else "")
                        + (f"; temperature: {', '.join(temps)}" if temps else ""))
        out.append(cache[k])
    return " || ".join(out)


def muestra(a):
    out = Path(a.out); out.mkdir(exist_ok=True)
    for f in ("audit_rater1.csv", "audit_rater2.csv", "audit_key.csv"):
        if (out / f).exists() and not a.overwrite:
            sys.exit(f"{out / f} exists: the sample is drawn once (use --overwrite only if nobody has started rating)")
    claims = [r for f in a.claims for r in csv.DictReader(open(f, encoding="utf-8")) if r["status"] == "checked"]
    if a.configs:
        claims = [r for r in claims if r["config"] in a.configs]
    print(f"checked claims by configuration: {dict(sorted(Counter(r['config'] for r in claims).items()))}")
    hyps = {}
    for f in a.hypotheses:
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            hyps[(r["qid"], r["config"], str(r["run"]))] = r.get("hypotheses", [])
    questions = {q["id"]: q["question"] for q in csv.DictReader(open(a.questions, encoding="utf-8"))}
    con = sqlite3.connect(a.db)
    rng = random.Random(a.seed)

    sample = []
    for stratum, verdicts in STRATA.items():
        cands = [r for r in claims if r["verdict"] in verdicts]
        rng.shuffle(cands)
        seen, uniq = set(), []
        for r in cands:
            k = (r["factor"].lower().strip(), r["direction"].lower().strip(), r["outcome"].lower().strip(),
                 r["substrate"].lower().strip(), r["variable"], r["test"], r["details"])
            if k not in seen and r["details"].strip():
                seen.add(k); uniq.append(r)
        by_cfg = defaultdict(list)
        for r in uniq:
            by_cfg[r["config"]].append(r)
        cfgs = sorted(by_cfg); rng.shuffle(cfgs)
        n_cfg, n_q, chosen = Counter(), Counter(), []
        while len(chosen) < a.per_stratum and any(by_cfg.values()):
            cfg = min((c for c in cfgs if by_cfg[c]), key=lambda c: n_cfg[c])
            i = min(range(len(by_cfg[cfg])), key=lambda j: (n_q[by_cfg[cfg][j]["qid"]], j))
            r = by_cfg[cfg].pop(i)
            n_cfg[cfg] += 1; n_q[r["qid"]] += 1; chosen.append(dict(r, stratum=stratum))
        if len(chosen) < a.per_stratum:
            print(f"WARNING: only {len(chosen)} distinct claims for stratum {stratum}")
        print(f"{stratum:20s} {len(chosen):3d} claims (of {len(uniq)} distinct); by configuration {dict(sorted(n_cfg.items()))}; "
              f"questions {len(n_q)}")
        sample += chosen
    rng.shuffle(sample)

    sheet, key = [], []
    for i, r in enumerate(sample, 1):
        aid = f"A{i:03d}"
        hl = hyps.get((r["qid"], r["config"], str(r["run"])), [])
        try:
            h = hl[int(r["h"]) - 1]
            htext = h.get("hypothesis", "") if isinstance(h, dict) else str(h)
        except (ValueError, IndexError, TypeError):
            htext = ""
        claim = f"{r['factor']} {r['direction']} {r['outcome']}" + (f" (substrate: {r['substrate']})" if r["substrate"] else "")
        sheet.append(dict({c: "" for c in SHEET_COLS}, audit_id=aid, question=questions.get(r["qid"], r["qid"]),
                          hypothesis=htext, claim=claim, factor=r["factor"], direction=r["direction"],
                          outcome=r["outcome"], substrate=r["substrate"], conditions=r["conditions"],
                          magnitude=r["magnitude"], test=r["test"], variable=r["variable"],
                          study_data=blind_details(r["details"]),
                          study_records=study_records(con, study_keys(r["details"]))))
        key.append({c: (aid if c == "audit_id" else r.get(c, "")) for c in KEY_COLS})
    for f in ("audit_rater1.csv", "audit_rater2.csv"):
        with open(out / f, "w", newline="", encoding="utf-8-sig") as fh:     # utf-8-sig: opens cleanly in Excel
            w = csv.DictWriter(fh, fieldnames=SHEET_COLS); w.writeheader(); w.writerows(sheet)
    with open(out / "audit_key.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=KEY_COLS); w.writeheader(); w.writerows(key)
    leak = sum(1 for s in sheet if re.search(r":\s[+\-0]\s|supported|contradicted", s["study_data"]))
    print(f"\n{len(sheet)} claims; {len({s['question'] for s in sheet})} questions; "
          f"rows whose study data still show a sign or a verdict: {leak}")
    print(f"written: {out}/audit_rater1.csv, audit_rater2.csv (give one to each author) and audit_key.csv (keep it away "
          f"from the raters until both sheets are done)")


def read_sheet(path):
    rows = {r["audit_id"]: r for r in csv.DictReader(open(path, encoding="utf-8-sig"))}
    bad = []
    for aid, r in rows.items():
        for f, allowed in FIELDS.items():
            v = (r.get(f) or "").strip().lower()
            r[f] = v
            if v and v not in allowed:
                bad.append(f"{aid} {f}={v!r}")
    if bad:
        print(f"{path}: {len(bad)} values not in the allowed list (treated as missing): {bad[:10]}")
        for x in bad:
            aid, fv = x.split(" ", 1); rows[aid][fv.split("=")[0]] = ""
    return rows


def kappa(x, y):
    n = len(x)
    if n == 0:
        return None, None
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[c] * cy[c] for c in set(cx) | set(cy)) / n ** 2
    return (round((po - pe) / (1 - pe), 3) if pe < 1 else 1.0), round(po, 3)


def kappa_cmd(a):
    r1, r2 = read_sheet(a.rater1), read_sheet(a.rater2)
    key = {r["audit_id"]: r for r in csv.DictReader(open(a.key, encoding="utf-8-sig"))}
    res = {"fields": {}}
    print(f"{'field':26s} {'n':>4s} {'kappa':>7s} {'agree':>7s}")
    for f in FIELDS:
        ids = [i for i in r1 if i in r2 and r1[i][f] and r2[i][f]]
        k, po = kappa([r1[i][f] for i in ids], [r2[i][f] for i in ids])
        res["fields"][f] = dict(n=len(ids), kappa=k, agreement=po)
        print(f"{f:26s} {len(ids):4d} {str(k):>7s} {str(po):>7s}")

    def validity(sheet, label):
        out = {}
        for stratum in STRATA:
            ids = [i for i in sheet if key.get(i, {}).get("stratum") == stratum and sheet[i]["r_direction"]]
            d = Counter(sheet[i]["r_direction"] for i in ids)
            out[stratum] = dict(n=len(ids), **d)
        ok = {f: round(sum(sheet[i][f] in ("yes", "same") for i in sheet if sheet[i][f]) /
                       max(1, sum(1 for i in sheet if sheet[i][f])), 3)
              for f in ("r_extraction_correct", "r_substrate_match", "r_conditions_compatible", "r_control_appropriate")}
        sup, con = out["supported"], out["contradicted"]
        out["checker_agrees_with_reading"] = dict(
            supported=round(sup.get("supports", 0) / sup["n"], 3) if sup["n"] else None,
            contradicted=round(con.get("contradicts", 0) / con["n"], 3) if con["n"] else None)
        out["share_yes_or_same"] = ok
        print(f"\n{label}: human reading of the data by the checker's verdict: "
              + "; ".join(f"{s} {json.dumps({k: v for k, v in out[s].items()})}" for s in STRATA))
        print(f"  the checker's verdict matches the reading: {out['checker_agrees_with_reading']}")
        print(f"  share yes / same: {ok}")
        return out

    res["rater1"] = validity(r1, "rater 1")
    res["rater2"] = validity(r2, "rater 2")
    if a.consensus:
        res["consensus"] = validity(read_sheet(a.consensus), "consensus")
    Path(a.out).mkdir(exist_ok=True)
    (Path(a.out) / "audit_summary.json").write_text(json.dumps(res, indent=2))
    print(f"\nwritten: {a.out}/audit_summary.json")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("muestra")
    m.add_argument("--claims", nargs="+", default=["agentes_v4/claims.csv"])
    m.add_argument("--hypotheses", nargs="+", default=["agentes_v4/hypotheses.jsonl"])
    m.add_argument("--configs", nargs="+", help="configurations to sample from (default: all in the files)")
    m.add_argument("--questions", default="preguntas.csv")
    m.add_argument("--db", default="../agriwaste_derivadas_20260919.db")
    m.add_argument("--per-stratum", type=int, default=60)
    m.add_argument("--seed", type=int, default=20261128)
    m.add_argument("--out", default="auditoria")
    m.add_argument("--overwrite", action="store_true")
    k = sub.add_parser("kappa")
    k.add_argument("--rater1", default="auditoria/audit_rater1.csv")
    k.add_argument("--rater2", default="auditoria/audit_rater2.csv")
    k.add_argument("--consensus")
    k.add_argument("--key", default="auditoria/audit_key.csv")
    k.add_argument("--out", default="auditoria")
    a = ap.parse_args()
    muestra(a) if a.cmd == "muestra" else kappa_cmd(a)


if __name__ == "__main__":
    main()
