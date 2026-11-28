"""Check the full-text corpus before building the graph (no API calls).

  python3 kg_corpus_check.py                    # papers-md of the project
  python3 kg_corpus_check.py --md-dir other/dir

Per document:
  ad_per_1000   mentions of anaerobic-digestion terms per 1000 words (topic relevance)
  glued_per_1000 words of 20+ letters per 1000 words (words stuck together by the PDF conversion)
  interleaved   share of lines that end without punctuation and continue in lower case on a
                line that does not follow grammatically (rough sign of mixed two-column text)
Writes corpus_check.csv and prints the distribution and the documents that look off-topic or damaged.
"""
import argparse, csv, re
from pathlib import Path

AD = re.compile(r"anaerobic(ally)?[\s-]+(co-?)?digest|biogas|digester|biochemical methane potential|\bBMPs?\b|"
                r"co-?digestion|methane (yield|potential)|biomethane", re.I)


def title_of(text, fallback):
    for line in text.splitlines():
        line = line.strip().lstrip("#").strip()
        if len(line) > 15:
            return line[:100]
    return fallback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--md-dir", default=str(Path.home() / "schema-miner/anaerobic-digestion/papers-md"))
    ap.add_argument("--out", default="corpus_check.csv")
    a = ap.parse_args()
    rows = []
    for f in sorted(Path(a.md_dir).expanduser().glob("*.md")):
        text = f.read_text(encoding="utf-8", errors="ignore")
        body = re.split(r"\n#+\s*(references|bibliography)\b", text, flags=re.I)[0]
        words = re.findall(r"[A-Za-z]+", body)
        n = max(len(words), 1)
        glued = sum(len(w) >= 20 for w in words)
        lines = [l.strip() for l in body.splitlines() if len(l.strip()) > 30]
        breaks = sum(1 for x, y in zip(lines, lines[1:]) if x[-1].isalpha() and y[:1].islower())
        rows.append({"doc": f.stem, "words": len(words),
                     "ad_per_1000": round(1000 * len(AD.findall(body)) / n, 2),
                     "glued_per_1000": round(1000 * glued / n, 2),
                     "line_breaks_mid_sentence": round(breaks / max(len(lines), 1), 2),
                     "title": title_of(text, f.stem)})
    with open(a.out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    def dist(key, cuts):
        out = []
        for lo, hi in zip(cuts, cuts[1:] + [float("inf")]):
            out.append(f"[{lo}, {hi if hi < float('inf') else '+'}): {sum(lo <= r[key] < hi for r in rows)}")
        return "; ".join(out)
    print(f"documents: {len(rows)}")
    print("anaerobic-digestion terms per 1000 words:", dist("ad_per_1000", [0, 1, 3, 6, 10]))
    print("glued words per 1000 words:            ", dist("glued_per_1000", [0, 1, 3, 10]))
    print("\n== lowest topic relevance (candidates to leave out of the graph)")
    for r in sorted(rows, key=lambda r: r["ad_per_1000"])[:30]:
        print(f"  {r['ad_per_1000']:5.2f}  {r['doc'][:38]:38}  {r['title'][:70]}")
    print("\n== most damaged text (words stuck together)")
    for r in sorted(rows, key=lambda r: -r["glued_per_1000"])[:15]:
        print(f"  {r['glued_per_1000']:5.2f}  {r['doc'][:38]:38}  {r['title'][:70]}")
    print(f"\nall documents in {a.out}")


if __name__ == "__main__":
    main()
