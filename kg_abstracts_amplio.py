#!/usr/bin/env python3
"""Abstracts for the second, broad knowledge graph (graph_agent_full), from OpenAlex.

GraphAgents pairs a domain graph (full texts) with a broad graph built from abstracts that brings knowledge from
neighbouring fields. Here the broad graph covers fields next to anaerobic digestion: anaerobic microbiology and
syntrophy, lignocellulose chemistry, thermochemical conversion and char, fermentation and process engineering, and
waste and wastewater treatment. The queries leave out works that name anaerobic digestion, so that the broad graph
adds knowledge instead of repeating the domain graph.

Left out before anything is extracted (protocol v2, section 2, and deviation 2):
  - works published in 2025 or later (the held-out period);
  - the DOIs in heldout.txt and corpus_exclude.txt;
  - every study of the verified database (by DOI and by normalized title), so that the broad graph cannot carry the
    results of a study the checker uses;
  - clinical and animal-model works (CLINICAL below: patients, human gut, mice, ...), which the queries brought in and
    which say nothing about engineered anaerobic systems; rumen works are kept (anaerobic microbiology). Each query is
    still filled up to --per-query with the next most cited works.

OpenAlex needs a free API key since February 2026 (openalex.org/settings/api); it is read from OPENALEX_API_KEY
and never printed.

Usage:
  python3 kg_abstracts_amplio.py --dry-run               # counts per query, nothing written
  python3 kg_abstracts_amplio.py --per-query 300          # about 4,500 abstracts -> abstracts_amplio.jsonl
Output lines: {"id", "doi", "title", "year", "abstract", "source", "query", "area"}, the format kg_construir.py reads
with --abstracts.
"""
import argparse
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

import requests

API = "https://api.openalex.org/works"
NOT_AD = ' NOT "anaerobic digestion" NOT "biogas"'
QUERIES = [
    ("microbiology", '"methanogenic archaea"'),
    ("microbiology", '"syntrophic" bacteria propionate'),
    ("microbiology", '"interspecies electron transfer"'),
    ("microbiology", '"cellulolytic bacteria" hydrolysis'),
    ("lignocellulose", '"lignin" removal pretreatment cellulose'),
    ("lignocellulose", '"white-rot fungi" lignin degradation'),
    ("lignocellulose", '"enzymatic hydrolysis" lignocellulosic biomass'),
    ("thermochemical", '"hydrothermal carbonization" biomass'),
    ("thermochemical", '"biochar" properties surface'),
    ("thermochemical", '"steam explosion" biomass'),
    ("process", '"dark fermentation" hydrogen'),
    ("process", '"volatile fatty acids" production fermentation'),
    ("process", '"ammonia" stripping recovery'),
    ("waste", '"waste activated sludge" disintegration'),
    ("waste", '"food waste" valorization fermentation'),
    ("waste", '"composting" lignocellulosic'),
]


CLINICAL = re.compile(r"\b(patients?|clinical|disease|human gut|intestin\w*|infant|obes\w*|oral cavity|pulmonary|lung|"
                      r"cancer|colitis|inflammat\w*|faecal microbiota|fecal microbiota|mice|mouse|rats?\b|dental|"
                      r"periodont\w*)\b", re.I)


def rebuild(inv):
    if not inv:
        return None
    pos = {}
    for word, idx in inv.items():
        for i in idx:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))


def norm_doi(d):
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", (d or "").strip().lower())


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def excluded(a):
    dois, titles = set(), set()
    for fn in a.exclude:
        if Path(fn).exists():
            dois |= {norm_doi(l.split("#")[0]) for l in open(fn) if l.split("#")[0].strip()}
    if a.db and Path(a.db).exists():
        con = sqlite3.connect(a.db)
        for doi, title in con.execute("select doi, title from studies"):
            if doi:
                dois.add(norm_doi(doi))
            if title and len(norm_title(title)) > 20:
                titles.add(norm_title(title))
    else:
        sys.exit(f"database not found: {a.db} (needed to leave out its studies)")
    return dois, titles


def get(s, params, key):
    """one OpenAlex request with retries; errors never show the key"""
    for attempt in range(6):
        try:
            r = s.get(API, params={**params, "api_key": key}, timeout=60)
        except requests.RequestException as e:
            time.sleep(2 ** attempt); last = type(e).__name__; continue
        if r.status_code == 200:
            return r.json()
        last = f"HTTP {r.status_code}"
        if r.status_code in (429, 500, 502, 503):
            time.sleep(2 ** attempt); continue
        break
    msg = r.text[:200].replace(key, "***") if key else r.text[:200]
    sys.exit(f"OpenAlex request failed ({last}): {msg}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="abstracts_amplio.jsonl")
    ap.add_argument("--per-query", type=int, default=300)
    ap.add_argument("--to-year", type=int, default=2024, help="last year kept (2025 onwards is held out)")
    ap.add_argument("--exclude", nargs="*", default=["heldout.txt", "corpus_exclude.txt"])
    ap.add_argument("--db", default="../agriwaste_derivadas_20260919.db")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    dois, titles = excluded(a)
    print(f"left out: {len(dois)} DOIs and {len(titles)} titles (exclusion lists and database studies), "
          f"and everything after {a.to_year}")
    out = Path(a.out)
    seen = set()
    if out.exists() and not a.dry_run:
        for line in out.open(encoding="utf-8"):
            try:
                seen.add(json.loads(line)["id"])
            except (ValueError, KeyError):
                pass
    key = os.getenv("OPENALEX_API_KEY", "").strip()
    if not key:
        sys.exit("no OPENALEX_API_KEY: get a free key at openalex.org/settings/api and enter it with read -s")
    s = requests.Session()
    mail = os.getenv("OPENALEX_MAILTO")
    dropped = {"excluded": 0, "short": 0, "clinical": 0}
    fh = None if a.dry_run else out.open("a", encoding="utf-8")
    total = len(seen)
    for area, q in QUERIES:
        params = {"search": q + NOT_AD,
                  "filter": f"type:article,has_abstract:true,to_publication_date:{a.to_year}-12-31",
                  "per-page": 200, "cursor": "*", "sort": "cited_by_count:desc",
                  "select": "id,doi,title,publication_year,abstract_inverted_index"}
        if mail:
            params["mailto"] = mail
        count = get(s, {**{k: v for k, v in params.items() if k != "cursor"}, "per-page": 1}, key)["meta"]["count"]
        print(f"[{area}] {q}: {count} works", flush=True)
        if a.dry_run or count == 0:
            continue
        kept = 0
        while kept < a.per_query:
            d = get(s, params, key)
            for w in d["results"]:
                wid = w["id"].rsplit("/", 1)[-1]
                if wid in seen:
                    continue
                doi = norm_doi(w.get("doi"))
                if doi in dois or norm_title(w.get("title")) in titles:
                    dropped["excluded"] += 1; continue
                ab = rebuild(w.get("abstract_inverted_index"))
                if not ab or len(ab) < 300:
                    dropped["short"] += 1; continue
                if CLINICAL.search((w.get("title") or "") + " " + ab):
                    dropped["clinical"] += 1; continue
                seen.add(wid); kept += 1; total += 1
                fh.write(json.dumps({"id": wid, "doi": doi, "title": w.get("title"), "year": w.get("publication_year"),
                                     "abstract": ab, "source": "openalex", "query": q, "area": area},
                                    ensure_ascii=False) + "\n")
                if kept >= a.per_query:
                    break
            nxt = d["meta"].get("next_cursor")
            if not nxt or not d["results"]:
                break
            params["cursor"] = nxt
            time.sleep(0.15)
        print(f"  kept {kept}; total {total}", flush=True)
    if fh:
        fh.close()
    print(f"done: {total} abstracts in {out}; dropped {dropped}")


if __name__ == "__main__":
    main()
