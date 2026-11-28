"""Calibrate the evidence check: how often does it accept a sentence in the WRONG chunk?

  python3 kg_calibrar.py --exclude heldout.txt --limit 5 --out prueba5      (cache only, no API calls)

For each proposed edge (table rows excluded) and each matching rule, the evidence is tested
  true : against the chunk it came from
  null : against another chunk of the SAME document (same vocabulary, different passage)
The null acceptance rate estimates how often the rule accepts evidence that is not in the passage
(a sentence repeated elsewhere in the article, e.g. abstract and conclusions, counts as null too, so the
estimate is conservative).  Rules are cumulative: exact -> squashed -> near -> one tolerant variant.
"""
import json, math, random, re, sys, unicodedata
from collections import Counter
from pathlib import Path

sys.argv, argv = sys.argv[:1], sys.argv[1:]
import kg_construir as k
sys.argv += argv


def words(s, minlen):
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"</?[a-z]+[^>]*>", "", s); s = re.sub(r"\\[a-z]+", "", s)
    return [t for t in re.split(r"[\W_]+", s) if len(t) >= minlen]


def tolerant(ev, hay_sq, minlen, slack, extra, frac, max_hits=300):
    ts = words(ev, minlen)
    if len(ts) < 4:
        return False
    nums = [re.sub(r"\D", "", n) for n in re.findall(r"\d+(?:[.,]\d+)?", unicodedata.normalize("NFKC", ev))]
    need = math.ceil(frac * len(ts)); span = int(len(k.squash(ev)) * slack) + extra
    for si in range(len(ts) - need + 1):
        start = 0
        for _ in range(max_hits):
            p = hay_sq.find(ts[si], start)
            if p < 0:
                break
            pos, found = p + len(ts[si]), 1
            for t in ts[si + 1:]:
                q = hay_sq.find(t, pos, p + span)
                if q >= 0:
                    found, pos = found + 1, q + len(t)
            if found >= need and all(n in hay_sq[max(0, p - 40):p + span] for n in nums):
                return True
            start = p + 1
    return False


RULES = {  # name: (minlen, slack, extra, frac)
    "near (current)":          (3, 1.3, 20, 0.90),
    "gapped (current)":        (3, 3.0, 60, 0.90),
    "gapped, words 4+":        (4, 3.0, 60, 0.90),
    "gapped, words 4+, 2x":    (4, 2.0, 40, 0.90),
    "gapped, words 5+":        (5, 3.0, 60, 0.90),
    "gapped, words 4+, 95%":   (4, 3.0, 60, 0.95),
}


def main():
    ap = k.argparse.ArgumentParser()
    ap.add_argument("--md-dir", default=str(k.HOME / "schema-miner/anaerobic-digestion/papers-md"))
    ap.add_argument("--abstracts", nargs="*"); ap.add_argument("--wos", nargs="*")
    ap.add_argument("--max-abstracts", type=int, default=0); ap.add_argument("--exclude", nargs="*")
    ap.add_argument("--out", default=str(k.HOME / "ad_kg"))
    ap.add_argument("--model", default="google/gemini-2.5-flash")
    ap.add_argument("--chunk-chars", type=int, default=6000); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    cache = Path(a.out).expanduser() / "cache"
    docs = k.load_docs(a)
    if a.limit:
        docs = dict(list(docs.items())[:a.limit])
    rng = random.Random(20261125)
    items = []   # (evidence, true chunk, null chunk)
    for d in docs.values():
        cs = k.chunks(d["text"], a.chunk_chars)
        for i, c in enumerate(cs):
            p = cache / (k.hashlib.sha1((a.model + k.PROMPT + c).encode()).hexdigest()[:16] + ".json")
            if not p.exists() or len(cs) < 2:
                continue
            res = json.loads(p.read_text())["result"]
            for e in (res or {}).get("edges", []) if isinstance(res, dict) else []:
                ev = e.get("evidence") or ""
                if len(k.norm_text(ev)) < 15 or k.table_like(ev):
                    continue
                j = rng.choice([x for x in range(len(cs)) if x < i or x > i])
                items.append((ev, c, cs[j]))
    if not items:
        sys.exit("no cached edges found for these documents")
    prep = [(ev, (k.norm_text(c), k.squash(c)), (k.norm_text(n), k.squash(n))) for ev, c, n in items]

    def strict(ev, h):
        if k.norm_text(ev) in h[0]:
            return "exact"
        if k.squash(ev) in h[1]:
            return "squashed"
        return None
    base_t = [strict(ev, t) for ev, t, _ in prep]
    base_n = [strict(ev, n) for ev, _, n in prep]
    N = len(prep)
    print(f"edges tested: {N} (each against its own chunk and against another chunk of the same article)\n")
    print(f"{'rule (cumulative after exact+squashed)':42} {'accepted in own chunk':>22} {'accepted in wrong chunk':>24}")
    t0 = sum(x is not None for x in base_t); n0 = sum(x is not None for x in base_n)
    print(f"{'exact + squashed only':42} {t0:>8} ({100*t0/N:5.1f} %) {n0:>11} ({100*n0/N:5.2f} %)")
    near = RULES["near (current)"]
    near_t = [bt is not None or tolerant(ev, t[1], *near) for (ev, t, _), bt in zip(prep, base_t)]
    near_n = [bn is not None or tolerant(ev, n[1], *near) for (ev, _, n), bn in zip(prep, base_n)]
    for name, r in RULES.items():
        if name.startswith("near"):
            tt, nn = near_t, near_n
        else:
            tt = [a_ or tolerant(ev, t[1], *r) for (ev, t, _), a_ in zip(prep, near_t)]
            nn = [b_ or tolerant(ev, n[1], *r) for (ev, _, n), b_ in zip(prep, near_n)]
            name = "near + " + name
        T, F = sum(tt), sum(nn)
        print(f"{name:42} {T:>8} ({100*T/N:5.1f} %) {F:>11} ({100*F/N:5.2f} %)")
    print("\nA usable rule accepts many edges in their own chunk and almost none (< 1 %) in the wrong chunk.")


if __name__ == "__main__":
    main()
