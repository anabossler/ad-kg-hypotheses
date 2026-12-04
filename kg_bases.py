#!/usr/bin/env python3
"""Compare two (or more) versions of the experimental database: tables, row counts, studies and records, and the
overlap of studies between versions (by study key and by DOI). Read-only; prints counts and study keys, never
measured values.

    python3 kg_bases.py ../agriwaste_derivadas_20260919.db OTHER.db
Writes exploratorio/db_versions.json.
"""
import json
import sqlite3
import sys
from pathlib import Path


def norm_doi(d):
    d = (d or "").strip().lower()
    for p in ("https://doi.org/", "http://doi.org/", "doi:"):
        if d.startswith(p):
            d = d[len(p):]
    return d


def describe(path):
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    tables = [r[0] for r in con.execute("select name from sqlite_master where type='table' order by name")]
    info = dict(path=str(path), tables={})
    for t in tables:
        n = con.execute(f'select count(*) from "{t}"').fetchone()[0]
        cols = [r[1] for r in con.execute(f'pragma table_info("{t}")')]
        info["tables"][t] = dict(rows=n, columns=cols)
    keys, dois = set(), set()
    if "studies" in tables:
        cols = info["tables"]["studies"]["columns"]
        kc = next((c for c in ("study_key", "key", "name", "id") if c in cols), None)
        dc = "doi" if "doi" in cols else None
        for row in con.execute(f'select {kc or "rowid"}, {dc or "NULL"} from studies'):
            keys.add(str(row[0]))
            if row[1]:
                dois.add(norm_doi(row[1]))
    rec_t = next((t for t in ("residue_records", "records", "measurements") if t in tables), None)
    per_study = {}
    if rec_t and "studies" in tables and "study_id" in info["tables"][rec_t]["columns"]:
        scols = info["tables"]["studies"]["columns"]
        kc = next((c for c in ("study_key", "key", "name") if c in scols), "id")
        for k, n in con.execute(f'select s.{kc}, count(*) from "{rec_t}" r join studies s on s.id = r.study_id '
                                f'group by s.{kc}'):
            per_study[str(k)] = n
    info.update(study_keys=keys, dois=dois, records_table=rec_t, records_per_study=per_study,
                studies_with_records=len(per_study))
    return info


def main():
    paths = [Path(p) for p in sys.argv[1:]]
    if len(paths) < 1:
        sys.exit(__doc__)
    D = []
    for p in paths:
        if not p.exists():
            print(f"missing: {p}")
            continue
        d = describe(p)
        D.append(d)
        print(f"\n== {p}")
        for t, v in d["tables"].items():
            print(f"  {t:28s} {v['rows']:7d} rows   columns: {', '.join(v['columns'][:10])}"
                  f"{' ...' if len(v['columns']) > 10 else ''}")
        print(f"  studies {len(d['study_keys'])} (with DOI {len(d['dois'])}); records table {d['records_table']}; "
              f"studies with records {d['studies_with_records']}")
    out = dict(versions=[])
    for i in range(len(D)):
        for j in range(i + 1, len(D)):
            A, B = D[i], D[j]
            kA, kB = A["study_keys"], B["study_keys"]
            dA, dB = A["dois"], B["dois"]
            print(f"\n== {Path(A['path']).name} vs {Path(B['path']).name}")
            print(f"  study keys: shared {len(kA & kB)}, only first {len(kA - kB)}, only second {len(kB - kA)}")
            print(f"  DOIs:       shared {len(dA & dB)}, only first {len(dA - dB)}, only second {len(dB - dA)}")
            for name, s in (("only in first", sorted(kA - kB)), ("only in second", sorted(kB - kA))):
                if s:
                    print(f"  {name} (first 15): {', '.join(s[:15])}")
            shared = kA & kB
            diff = [(k, A["records_per_study"].get(k, 0), B["records_per_study"].get(k, 0)) for k in sorted(shared)
                    if A["records_per_study"].get(k, 0) != B["records_per_study"].get(k, 0)]
            print(f"  shared studies with a different number of records: {len(diff)}")
            for k, x, y in diff[:10]:
                print(f"    {k}: {x} vs {y}")
            out["versions"].append(dict(first=A["path"], second=B["path"], shared_keys=len(shared),
                                        only_first=len(kA - kB), only_second=len(kB - kA),
                                        shared_dois=len(dA & dB), shared_with_different_records=len(diff)))
    for d in D:
        out.setdefault("summaries", []).append(dict(path=d["path"], studies=len(d["study_keys"]),
                                                     studies_with_records=d["studies_with_records"],
                                                     tables={t: v["rows"] for t, v in d["tables"].items()}))
    Path("exploratorio").mkdir(exist_ok=True)
    json.dump(out, open("exploratorio/db_versions.json", "w", encoding="utf-8"), indent=1)
    print("\nwritten: exploratorio/db_versions.json")


if __name__ == "__main__":
    main()
