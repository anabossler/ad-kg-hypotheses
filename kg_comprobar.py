#!/usr/bin/env python3
"""Check signed graph relations against the verified database (the "checker", first version).

Takes every relation of the fused graph whose two ends are anchored (kg_anclar.py) and whose relation has a sign
(increases / improves = +, decreases / inhibits = -), turns it into a test on the database and gives a verdict:

  supported      >= 2/3 of the studies with a clear difference go in the stated direction
  contradicted   >= 2/3 go the other way
  mixed          neither
  no_effect      studies with data, but no clear difference in any of them
  no_data        no study in the database can test it

Tests (all within a study, never pooling different studies, because studies differ in method and substrate):
  treatment -> variable          records whose label/substrate name has the treatment vs the other records of the study
  temperature regime -> variable thermophilic vs mesophilic (psychrophilic vs mesophilic) records of the study
  variable -> variable           Spearman correlation over the records of the study that measured both (>= 4 records)
  inhibitor/state -> variable    records with that primary inhibitor / functional state vs the others of the study

Node names that invert the variable flip the sign ("ph drop", "volatile solid loss" as related anchors).
A clear difference: relative change > 5 % (pH: 0.1 units; temperature: 1 degree); correlation |rho| >= 0.3.

Circularity: a relation extracted from article A, checked with data from article A, is not independent.
Studies whose DOI is one of the relation's source articles are left out (the "independent" verdict) and the
verdict with them is kept as well. Article ids that are OpenAlex W-ids are mapped to DOIs with --openalex
(one request per id, cached in doc_doi_map.json); without it only DOI-named articles are matched.

Held-out studies (heldout.txt and year >= 2025) are never used.

Usage:
  python3 kg_comprobar.py --graph grafo_v1_fus --db ../agriwaste_derivadas_20260919.db --heldout heldout.txt --openalex
Outputs in <graph>/checks/: claims.csv, claims_review.csv (stratified sample to check by hand), stats.json
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kg_checker import CheckDB, SIGN, openalex_dois  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="grafo_v1_fus")
    ap.add_argument("--db", default="../agriwaste_derivadas_20260919.db")
    ap.add_argument("--heldout", default="heldout.txt")
    ap.add_argument("--heldout-year", type=int, default=2025)
    ap.add_argument("--openalex", action="store_true", help="map OpenAlex W-ids of the articles to DOIs")
    ap.add_argument("--mailto", default="")
    ap.add_argument("--review", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    g = Path(a.graph); out = g / "checks"; out.mkdir(exist_ok=True)

    # ------------------------------------------------------------ database
    cdb = CheckDB(a.db, a.heldout, a.heldout_year)
    studies, recs, doi_study, dup = cdb.studies, cdb.recs, cdb.doi_study, cdb.dup

    # ------------------------------------------------------------ graph, anchors, article -> DOI
    amap = json.load(open(g / "anchors" / "anchor_map.json"))["nodes"]
    edges = list(csv.DictReader(open(g / "edges.csv", encoding="utf-8")))
    docs = {d for e in edges for d in e["docs"].split(";") if d}
    doc_doi = {d: d.lower().replace("_", "/", 1) for d in docs if d.startswith("10.")}
    wids = sorted(d for d in docs if re.fullmatch(r"W\d+", d))
    if a.openalex and wids:
        print(f"mapping {len(wids)} OpenAlex ids to DOIs")
        doc_doi.update({w: d for w, d in openalex_dois(wids, Path("doc_doi_map.json"), a.mailto).items() if d})
    elif Path("doc_doi_map.json").exists():
        doc_doi.update({w: d for w, d in json.loads(Path("doc_doi_map.json").read_text()).items() if d})
    print(f"articles: {len(docs)}; with a DOI: {sum(d in doc_doi for d in docs)}; "
          f"also in the database (non-held-out): {sum(doc_doi.get(d) in doi_study for d in docs)}")

    # ------------------------------------------------------------ tests
    rows = []; skipped = Counter()
    for e in edges:
        rel = e["relation"]
        if rel not in SIGN or e["source"] not in amap or e["target"] not in amap:
            continue
        own = {doi_study[doc_doi[d]] for d in e["docs"].split(";") if doc_doi.get(d) in doi_study}
        r = cdb.check(e["source"], amap[e["source"]], SIGN[rel], e["target"], amap[e["target"]],
                      e["evidence_example"], own)
        if "skip" in r:
            if r["skip"] not in ("outcome_not_a_database_variable", "untestable_source", "same_variable"):
                skipped[r["skip"]] += 1
            continue
        rows.append(dict(
            source=e["source"], relation=rel, target=e["target"], n_docs=int(e["n_docs"]), variable=r["variable"],
            stated_sign="+" if r["stated"] > 0 else "-", test=r["test"], n_studies=r["n_studies"],
            n_studies_independent=r["n_studies_independent"], votes_for=r["votes_for"], votes_against=r["votes_against"],
            votes_none=r["votes_none"], verdict_independent=r["verdict_independent"], verdict_all=r["verdict_all"],
            own_studies_in_db=len(own), evidence=e["evidence_example"][:300], details=r["details"]))

    cols = list(rows[0]) if rows else []
    with open(out / "claims.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)

    # review sample: by verdict, so that every verdict gets checked
    rng = random.Random(a.seed)
    pools = defaultdict(list)
    for r in rows:
        pools[r["verdict_independent"]].append(r)
    per = {"supported": .3, "contradicted": .3, "mixed": .15, "no_effect": .15, "no_data": .1}
    sample = []
    for k, f in per.items():
        sample += rng.sample(pools.get(k, []), min(len(pools.get(k, [])), round(f * a.review)))
    with open(out / "claims_review.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["claim", "test", "variable", "verdict", "details", "evidence",
                    "test_appropriate (yes/no)", "verdict_right (yes/no)", "note"])
        for r in sample:
            w.writerow([f"{r['source']} --{r['relation']}--> {r['target']}", r["test"], r["variable"],
                        r["verdict_independent"], r["details"], r["evidence"], "", "", ""])

    vc = Counter(r["verdict_independent"] for r in rows)
    tested = [r for r in rows if r["verdict_independent"] not in ("no_data",)]
    decided = [r for r in rows if r["verdict_independent"] in ("supported", "contradicted")]
    stats = {
        "database": {"studies_used": len(studies), "records_used": len(recs)},
        "signed_edges_with_anchored_ends_and_test": len(rows),
        "verdicts_independent": dict(vc),
        "verdicts_with_own_studies": dict(Counter(r["verdict_all"] for r in rows)),
        "by_test": {t: dict(Counter(r["verdict_independent"] for r in rows if r["test"] == t))
                    for t in sorted({r["test"] for r in rows})},
        "supported_share_of_decided": round(sum(r["verdict_independent"] == "supported" for r in decided) / len(decided), 3) if decided else None,
        "tested_share": round(len(tested) / len(rows), 3) if rows else None,
        "edges_in_2plus_docs": dict(Counter(r["verdict_independent"] for r in rows if r["n_docs"] >= 2)),
        "edges_whose_source_article_is_in_db": sum(r["own_studies_in_db"] > 0 for r in rows),
        "verdict_changed_by_removing_own_studies": sum(r["verdict_all"] != r["verdict_independent"] for r in rows),
        "review_sample": len(sample),
        "skipped": dict(skipped),
        "duplicate_studies": {studies[s2]["key"]: studies[s1]["key"] for s2, s1 in dup.items()},
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"\nwritten: {out}/claims.csv, claims_review.csv, stats.json")


if __name__ == "__main__":
    main()
