"""Select the full texts that go into the graph (no API calls).

  python3 kg_corpus_select.py                      # writes corpus_exclude.txt and corpus_select.csv
  python3 kg_corpus_select.py --min-ad 1.0

Two rules, both reported per document in corpus_select.csv:
  duplicate  the same article stored twice (e.g. under its DOI and under its OpenAlex id W...):
             >= 80 % of its 6-word sequences are shared; the DOI-named copy is kept
  off_topic  fewer than --min-ad anaerobic-digestion terms per 1000 words
corpus_exclude.txt lists the documents left out, one per line with the reason after "#".
Delete a line to keep that document; then pass the file to kg_construir.py:
  python3 kg_construir.py --exclude heldout.txt corpus_exclude.txt ...
"""
import argparse, csv, re
from pathlib import Path

AD = re.compile(r"anaerobic(ally)?[\s-]+(co-?)?digest|biogas|digester|biochemical methane potential|\bBMPs?\b|"
                r"co-?digestion|methane (yield|potential)|biomethane", re.I)


def title_of(text, fallback):
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        if len(line) > 15:
            return line[:90]
    return fallback


def shingles(text, n=6):
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {hash(" ".join(w[i:i + n])) for i in range(max(len(w) - n + 1, 0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md-dir", default=str(Path.home() / "schema-miner/anaerobic-digestion/papers-md"))
    ap.add_argument("--min-ad", type=float, default=1.0, help="minimum anaerobic-digestion terms per 1000 words")
    ap.add_argument("--dup", type=float, default=0.8)
    a = ap.parse_args()
    docs = []
    for f in sorted(Path(a.md_dir).expanduser().glob("*.md")):
        text = f.read_text(encoding="utf-8", errors="ignore")
        body = re.split(r"\n#+\s*(references|bibliography)\b", text, flags=re.I)[0]
        n = max(len(re.findall(r"[A-Za-z]+", body)), 1)
        docs.append({"doc": f.stem, "title": title_of(text, f.stem), "words": n,
                     "ad_per_1000": round(1000 * len(AD.findall(body)) / n, 2), "sh": shingles(body)})
    # duplicates: DOI-named files first, so that they are the copies kept
    order = sorted(docs, key=lambda d: (d["doc"].startswith("W"), d["doc"]))
    kept, status = [], {}
    for d in order:
        dup = None
        for e in kept:
            small = min(len(d["sh"]), len(e["sh"])) or 1
            if len(d["sh"] & e["sh"]) / small >= a.dup:
                dup = e["doc"]; break
        if dup:
            status[d["doc"]] = ("duplicate", f"duplicate of {dup}")
        else:
            kept.append(d)
            status[d["doc"]] = ("off_topic", f"{d['ad_per_1000']} AD terms per 1000 words") \
                if d["ad_per_1000"] < a.min_ad else ("keep", "")
    with open("corpus_select.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["doc", "decision", "detail", "ad_per_1000", "words", "title"])
        for d in docs:
            w.writerow([d["doc"], *status[d["doc"]], d["ad_per_1000"], d["words"], d["title"]])
    with open("corpus_exclude.txt", "w", encoding="utf-8") as fh:
        fh.write(f"# documents left out of the graph (kg_corpus_select.py, min-ad {a.min_ad}); delete a line to keep it\n")
        for d in docs:
            dec, det = status[d["doc"]]
            if dec in ("duplicate", "off_topic"):
                fh.write(f"{d['doc']:40} # {dec}: {det} | {d['title'][:70]}\n")
    from collections import Counter
    c = Counter(v[0] for v in status.values())
    print(f"documents: {len(docs)}; kept: {c['keep']}; duplicates: {c['duplicate']}; off-topic: {c['off_topic']}")
    print("\n== duplicates")
    for d in docs:
        if status[d["doc"]][0] == "duplicate":
            print(f"  {d['doc']:38} {status[d['doc']][1]}")
    print(f"\n== off-topic (< {a.min_ad} AD terms per 1000 words); check that none should stay")
    for d in sorted(docs, key=lambda d: d["ad_per_1000"]):
        if status[d["doc"]][0] == "off_topic":
            print(f"  {d['ad_per_1000']:5.2f}  {d['doc'][:30]:30}  {d['title'][:75]}")
    print(f"\n== kept but borderline ({a.min_ad} to 3 terms per 1000 words)")
    for d in sorted(docs, key=lambda d: d["ad_per_1000"]):
        if status[d["doc"]][0] == "keep" and d["ad_per_1000"] < 3:
            print(f"  {d['ad_per_1000']:5.2f}  {d['doc'][:30]:30}  {d['title'][:75]}")
    print("\nwritten: corpus_exclude.txt, corpus_select.csv")


if __name__ == "__main__":
    main()
