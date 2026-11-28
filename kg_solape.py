#!/usr/bin/env python3
"""Overlap between the graph corpus and the checker database (no model calls).

RQ1 tests claims against the known studies of the database. If a study is also one of the full texts the graph,
the retrieval index and the graph agent were built from, its results could have reached the generator through the
context, which would favour the context configurations. This script finds, for every known study of the database,
whether its article is in the corpus actually used (the documents returned by kg_construir.load_docs() with the
same --md-dir and --exclude options, so exactly the full texts the graph was built from), and writes two lists of study keys for kg_evidencia.py --only-studies:

  evidencia/studies_in_corpus.txt       known studies whose article is in the graph corpus
  evidencia/studies_not_in_corpus.txt   known studies the graph never saw (a second, larger held-out set for what the
                                        context can carry; the generator may still know them from pre-training)

Matching: DOI of the study = document key of kg_construir (its DOI with "/" -> "_") or a DOI on the first page of a
document keyed by an OpenAlex id; else the OpenAlex id in the study key; else the first 60 characters of the normalized title
on a first page.
"""
import argparse
import re
from pathlib import Path

from kg_checker import CheckDB

HOME = Path.home()
DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\"<>()\[\]]+", re.I)
WID_RE = re.compile(r"\b(w\d{6,})\b", re.I)


def norm_doi(d):
    return re.sub(r"^https?://(dx\.)?doi\.org/", "", (d or "").strip().lower()).replace("/", "_")


def norm_text(t):
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def graph_docs(a):
    """The documents kg_construir.py builds the graph from, with its own options and exclusion rules: its argument
    parser is run (and stopped right after parsing), then its load_docs() is called. Returns [(key, text), ...]
    for the full texts."""
    import argparse as ap_mod
    import sys
    import kg_construir as KC

    class Got(Exception):
        pass

    orig = ap_mod.ArgumentParser.parse_args, ap_mod.ArgumentParser.parse_known_args

    def grab(self, *x, **k):
        raise Got(orig[0](self, *x, **k))

    def grab_known(self, *x, **k):
        raise Got(orig[1](self, *x, **k)[0])

    argv = sys.argv
    sys.argv = ["kg_construir.py", "--md-dir", a.md_dir, "--exclude", *a.exclude, "--out", a.graph, "--dry-run"]
    ap_mod.ArgumentParser.parse_args, ap_mod.ArgumentParser.parse_known_args = grab, grab_known
    try:
        KC.main()
        sys.exit("kg_construir.main() did not parse its arguments: cannot read its options")
    except Got as g:
        ns = g.args[0]
    finally:
        ap_mod.ArgumentParser.parse_args, ap_mod.ArgumentParser.parse_known_args = orig
        sys.argv = argv
    raw = KC.load_docs(ns)

    items = list(raw.items()) if isinstance(raw, dict) else list(raw)
    out, kinds = [], {}
    for it in items:
        if isinstance(it, tuple) and len(it) == 2 and isinstance(it[1], dict):
            key, d = it
        elif isinstance(it, dict):
            key, d = None, it
        else:
            key, d = None, None
        if d is None:
            strs = [x for x in (it if isinstance(it, (tuple, list)) else [it]) if isinstance(x, str)]
            if not strs:
                sys.exit(f"load_docs() returned something I do not know how to read: {repr(it)[:300]}")
            out.append((strs[0], max(strs, key=len)))
            continue
        kind = d.get("kind") or d.get("type") or "fulltext"
        kinds[kind] = kinds.get(kind, 0) + 1
        if kind != "fulltext":
            continue
        key = d.get("key") or d.get("id") or d.get("doc") or key
        text = d.get("text") or d.get("body") or d.get("content") or d.get("md") or ""
        if not key:
            sys.exit(f"no key in a document of load_docs(): fields {sorted(d)}")
        out.append((key, text if isinstance(text, str) else " ".join(map(str, text))))
    if kinds:
        print("load_docs() kinds:", kinds)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md-dir", default=str(HOME / "schema-miner/anaerobic-digestion/papers-md"))
    ap.add_argument("--exclude", nargs="*", default=["heldout.txt", "corpus_exclude.txt"])
    ap.add_argument("--graph", default="grafo_v1", help="--out of kg_construir.py (only read, nothing is written)")
    ap.add_argument("--db", default="../agriwaste_derivadas_20260919.db")
    ap.add_argument("--heldout", default="heldout.txt")
    ap.add_argument("--units", default="evidencia/units_known.csv")
    ap.add_argument("--out", default="evidencia")
    a = ap.parse_args()

    docs = graph_docs(a)
    corpus = []
    for key, head in docs:
        key = str(key).strip().lower()
        hl = head[:6000]
        dois = [norm_doi(d.rstrip(".,;:")) for d in DOI_RE.findall(hl)]
        ids = {key, key.replace("/", "_")} | ({dois[0]} if dois and not key.startswith("10.") else set())
        corpus.append(dict(key=key, ids=ids, head=norm_text(hl)))
    print(f"documents of the graph corpus, from kg_construir.load_docs: {len(corpus)}"
          + ("" if len(corpus) == 134 else "  <-- NOT 134: look at the kinds above"))
    print("  example keys:", ", ".join(c["key"] for c in corpus[:5]))
    cid = set().union(*(c["ids"] for c in corpus)) if corpus else set()

    cdb = CheckDB(a.db, a.heldout, verbose=False)
    groups = {sid: [sid] + [s2 for s2, s1 in cdb.dup.items() if s1 == sid] for sid in cdb.by_study}
    how = {}
    for sid, members in groups.items():
        for m in members:
            st = cdb.studies[m]
            w = WID_RE.search(st["key"] or "")
            t = st["title"][:60]
            if st["doi"] and norm_doi(st["doi"]) in cid:
                how[sid] = "doi"
            elif w and w[1].lower() in cid:
                how[sid] = "openalex id"
            elif len(t) >= 30 and any(t in c["head"] for c in corpus):
                how[sid] = "title"
            if sid in how:
                break
    inside = sorted(cdb.studies[s]["key"] for s in groups if s in how)
    outside = sorted(cdb.studies[s]["key"] for s in groups if s not in how)
    recs = lambda keys: sum(len(cdb.by_study[s]) for s in groups if cdb.studies[s]["key"] in keys)
    print(f"known studies: {len(groups)} ({sum(len(r) for r in cdb.by_study.values())} records)")
    print(f"  in the graph corpus:     {len(inside):4d} studies, {recs(set(inside)):5d} records "
          f"(matched by doi {sum(1 for v in how.values() if v == 'doi')}, openalex id "
          f"{sum(1 for v in how.values() if v == 'openalex id')}, title {sum(1 for v in how.values() if v == 'title')})")
    print(f"  not in the graph corpus: {len(outside):4d} studies, {recs(set(outside)):5d} records")
    print("  examples not in the corpus:", ", ".join(outside[:8]))

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    (out / "studies_in_corpus.txt").write_text("\n".join(inside) + "\n", encoding="utf-8")
    (out / "studies_not_in_corpus.txt").write_text("\n".join(outside) + "\n", encoding="utf-8")

    if Path(a.units).exists():
        import csv
        us = {r["study"] for r in csv.DictReader(open(a.units, encoding="utf-8"))}
        print(f"studies that carry evidence units ({a.units}): {len(us)}; in the corpus {len(us & set(inside))}, "
              f"not in the corpus {len(us & set(outside))}, unmatched key {len(us - set(inside) - set(outside))}")
    print(f"written: {out / 'studies_in_corpus.txt'}, {out / 'studies_not_in_corpus.txt'}")


if __name__ == "__main__":
    main()
