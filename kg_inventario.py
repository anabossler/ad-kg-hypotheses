#!/usr/bin/env python3
"""Inventory of the experimental comparisons the database can test, independent of any hypothesis (no model calls).

Counts, with the checker's own rules (kg_checker.CheckDB.votes), every within-study comparison the database holds:
  treatment     records of one treatment family vs control records of the same study (TREATMENT_FAMILIES, CONTROL)
  temperature   one temperature regime vs the other in the same study (TEMP_OTHER)
  correlation   design variable vs outcome inside one study, >= 4 records and >= 3 distinct design values
for every outcome variable (OUTCOME), pooled over the study's substrates (as the checker does at the "all" level) and
split by substrate class and by substrate (the "class" and "substrate" levels).

It prints and writes COUNTS only: no values, no directions, no magnitudes, so it can be run before a benchmark is
frozen without revealing results. Known studies and held-out studies are counted separately.

    python3 kg_inventario.py
Writes <out>/inventory.json.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import kg_checker as K


def comparisons(cdb, split):
    """split(record) -> group key (None = pooled). Returns a list of (type, label, outcome, study, group)."""
    out = []
    for sid, rs in cdb.by_study.items():
        groups = defaultdict(list)
        for r in rs:
            groups[split(r)].append(r)
        for g, gr in groups.items():
            codes = {c for r in gr for c in r["vals"]}
            for code in sorted(codes & K.OUTCOME):
                have = [r for r in gr if code in r["vals"]]
                ctl = [r for r in have if re.search(K.CONTROL, r["text"])]
                for fam, _, pat in K.TREATMENT_FAMILIES:
                    t = [r for r in have if re.search(pat, r["text"])]
                    c = [r for r in ctl if not re.search(pat, r["text"])]
                    if t and c:
                        out.append(("treatment", fam, code, sid, g))
                for reg in ("thermophilic", "psychrophilic"):
                    if any(r["temp"].startswith(reg) for r in have) and any(r["temp"].startswith("mesophilic") for r in have):
                        out.append(("temperature", f"{reg} vs mesophilic", code, sid, g))
                for x in sorted(K.DESIGN):
                    pts = [r["vals"][x] for r in have if x in r["vals"]]
                    if len(pts) >= 4 and len(set(pts)) >= 3:
                        out.append(("correlation", x, code, sid, g))
    return out


def summarise(rows):
    s = dict(comparisons=len(rows), studies=len({r[3] for r in rows}),
             by_type={t: dict(comparisons=sum(r[0] == t for r in rows), studies=len({r[3] for r in rows if r[0] == t}))
                      for t in ("treatment", "temperature", "correlation")},
             by_outcome=dict(Counter(r[2] for r in rows).most_common()),
             by_label=dict(Counter(f"{r[0]}: {r[1]}" for r in rows).most_common(25)))
    per_study = Counter(r[3] for r in rows)
    s["comparisons_per_study"] = dict(median=sorted(per_study.values())[len(per_study) // 2] if per_study else 0,
                                      max=max(per_study.values()) if per_study else 0)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="../agriwaste_derivadas_20260919.db")
    ap.add_argument("--heldout", default="heldout.txt")
    ap.add_argument("--out", default="exploratorio")
    a = ap.parse_args()
    res = {}
    for name, only in (("known", False), ("heldout", True)):
        cdb = K.CheckDB(a.db, a.heldout, verbose=False, only_heldout=only)
        levels = {"all (pooled substrates)": lambda r: None,
                  "class": lambda r: r["cls"],
                  "substrate": lambda r: r["sub"]}
        res[name] = dict(studies=len(cdb.by_study), records=sum(len(x) for x in cdb.by_study.values()))
        print(f"\n===== {name} studies: {res[name]['studies']} studies, {res[name]['records']} records")
        for lvl, f in levels.items():
            rows = comparisons(cdb, f)
            s = summarise(rows)
            res[name][lvl] = s
            print(f"\n  level {lvl}: {s['comparisons']} comparisons from {s['studies']} studies "
                  f"(median {s['comparisons_per_study']['median']} per study, max {s['comparisons_per_study']['max']})")
            for t, v in s["by_type"].items():
                print(f"    {t:12s} {v['comparisons']:5d} comparisons, {v['studies']:4d} studies")
            print("    by outcome: " + ", ".join(f"{k} {v}" for k, v in s["by_outcome"].items()))
            if lvl.startswith("all"):
                print("    most frequent: " + "; ".join(f"{k} {v}" for k, v in list(s["by_label"].items())[:15]))
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    json.dump(res, open(out / "inventory.json", "w", encoding="utf-8"), indent=1)
    print(f"\nwritten: {out}/inventory.json (counts only)")


if __name__ == "__main__":
    main()
