"""Diagnose evidence matching on an existing graph run, from the cache only (no API calls).

  python3 kg_diagnostico.py --exclude heldout.txt --limit 5 --out prueba5

For every proposed edge: match level (exact / squashed / near / table_or_short / rejected) and,
for near and rejected ones, the share of evidence words found in order in the chunk and the
closest passage of the article.  Writes <out>/diagnostico.csv and prints a summary with examples.
"""
import csv, json, random, re, sys, unicodedata
from collections import Counter
from pathlib import Path

sys.argv, argv = sys.argv[:1], sys.argv[1:]
import kg_construir as k
sys.argv += argv


def raw_tokens(text):
    t = unicodedata.normalize("NFKC", text)
    return t, [(m.group().lower(), m.start(), m.end()) for m in re.finditer(r"[A-Za-z0-9]+", t)]


def best_window(ev, text):
    """Largest share of evidence words (3+ chars) found in order in a short window of the chunk."""
    ts = k.words3(ev)
    if not ts:
        return 0.0, ""
    t, toks = raw_tokens(text)
    width = int(len(ev.split()) * 1.5) + 5
    starts = set(ts[:3])
    best, span = 0, (0, 0)
    for i, (w, a, _) in enumerate(toks):
        if w not in starts:
            continue
        j0 = ts.index(w); found, pos, last = 1, i + 1, i
        for tt in ts[j0 + 1:]:
            for q in range(pos, min(i + width, len(toks))):
                if toks[q][0] == tt:
                    found, pos, last = found + 1, q + 1, q
                    break
        if found > best:
            best, span = found, (a, toks[last][2])
    snippet = t[span[0]:span[1]].replace("\n", " ")
    return best / len(ts), snippet[:400]


def main():
    ap = k.argparse.ArgumentParser()
    ap.add_argument("--md-dir", default=str(k.HOME / "schema-miner/anaerobic-digestion/papers-md"))
    ap.add_argument("--abstracts", nargs="*"); ap.add_argument("--wos", nargs="*")
    ap.add_argument("--max-abstracts", type=int, default=0); ap.add_argument("--exclude", nargs="*")
    ap.add_argument("--out", default=str(k.HOME / "ad_kg"))
    ap.add_argument("--model", default="google/gemini-2.5-flash")
    ap.add_argument("--chunk-chars", type=int, default=6000); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out).expanduser(); cache = out / "cache"
    docs = k.load_docs(a)
    if a.limit:
        docs = dict(list(docs.items())[:a.limit])
    rows = []
    for d in docs.values():
        for i, c in enumerate(k.chunks(d["text"], a.chunk_chars)):
            h = k.hashlib.sha1((a.model + k.PROMPT + c).encode()).hexdigest()[:16]
            p = cache / f"{h}.json"
            if not p.exists():
                continue
            res = json.loads(p.read_text())["result"]
            hay, hay_sq = k.norm_text(c), k.squash(c)
            for e in (res or {}).get("edges", []) if isinstance(res, dict) else []:
                ev = e.get("evidence") or ""
                if len(k.norm_text(ev)) < 15 or k.table_like(ev):
                    level = "table_or_short"
                else:
                    level = k.evidence_match(ev, hay, hay_sq) or "rejected"
                frac, snip = best_window(ev, c) if level in ("near", "rejected") else (1.0, "")
                rows.append({"doc": d["id"], "chunk": i, "level": level, "words_found": round(frac, 2),
                             "source": e.get("source"), "relation": e.get("relation"), "target": e.get("target"),
                             "evidence_model": ev, "closest_in_article": snip})
    with open(out / "diagnostico.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    print("levels:", dict(Counter(r["level"] for r in rows)))
    def buckets(lvl):
        b = Counter()
        for r in rows:
            if r["level"] == lvl:
                f = r["words_found"]
                b[">=0.9" if f >= .9 else "0.7-0.9" if f >= .7 else "0.5-0.7" if f >= .5 else "<0.5"] += 1
        return dict(b)
    print("near     - share of evidence words found in order:", buckets("near"))
    print("rejected - share of evidence words found in order:", buckets("rejected"))
    rng = random.Random(1)
    def show(title, pool, n):
        print(f"\n===== {title} ({len(pool)}; {min(n, len(pool))} at random)")
        for r in rng.sample(pool, min(n, len(pool))):
            print(f"- [{r['words_found']}] {r['source']} --{r['relation']}--> {r['target']}")
            print(f"    MODEL:   {r['evidence_model']}")
            print(f"    ARTICLE: {r['closest_in_article'] or '(nothing close)'}")
    show("NEAR", [r for r in rows if r["level"] == "near"], 6)
    show("REJECTED, 0.7-0.9 of words found", [r for r in rows if r["level"] == "rejected" and .7 <= r["words_found"] < .9], 5)
    show("REJECTED, under 0.5", [r for r in rows if r["level"] == "rejected" and r["words_found"] < .5], 4)
    print(f"\nall rows in {out / 'diagnostico.csv'}")


if __name__ == "__main__":
    main()
