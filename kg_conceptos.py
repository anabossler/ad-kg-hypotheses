#!/usr/bin/env python3
"""Experiment III, step 3: concept extraction from the OpenAlex abstracts (PROTOCOL_v4).

Three modes, always in this order:
  --dry-run   no model calls: filters and deduplicates the corpus, assigns the temporal periods, draws the
              stratified pilot sample, looks up the model price on OpenRouter and projects the cost.
  --pilot     300 stratified abstracts, extracted twice (run 1 and run 2, temperature 0, separate caches) and
              checked automatically: JSON validity, concepts per abstract, categories, generic concepts,
              synonym duplication, traceability of every evidence span, reproducibility between runs, real tokens
              and cost, and the projected cost of the full corpus.
  --full      every filtered abstract (one run), with a spending limit (--max-usd); cached calls are free, so a
              stopped run resumes where it stopped.

Corpus rules (PROTOCOL_v4, section 2): English; abstract of at least 30 words; research document types only; duplicates merged by DOI, by
normalized title and by near-identical title (same first eight title words, word-set Jaccard >= 0.9, publication
years at most 2 apart);
the merged work keeps the earliest publication date and the list of merged ids and types; reviews are kept and
flagged (type "review" or a review-like title) for the sensitivity analysis.
Periods (section 3): history <= 2019; train 2020-2022; validation 2023-2024; test 2025 onwards (to Nov 2026).

Outputs in --out:
  corpus.jsonl            filtered corpus (id, doi, date, year, period, title, abstract, type, is_review, merged)
  corpus_summary.json     counts by period, type and filter step
  pilot_sample.txt        ids of the pilot sample (fixed by the seed)
  pilot_run1.jsonl, pilot_run2.jsonl, pilot_report.json
  concepts.jsonl          full extraction (--full)

Usage:
  python3 kg_conceptos.py --dry-run
  python3 kg_conceptos.py --pilot
  python3 kg_conceptos.py --full --max-usd 5
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

URL = "https://openrouter.ai/api/v1/chat/completions"
CATEGORIES = ["feedstock", "pretreatment", "chemical_composition", "operating_condition", "microorganism",
              "mechanism", "inhibition", "additive", "outcome", "technology", "other"]
GENERIC = {"anaerobic digestion", "digestion", "biogas", "methane", "biogas production", "methane production",
           "study", "process", "system", "performance", "result", "method", "analysis", "effect", "efficiency",
           "treatment", "technology", "production", "energy", "experiment", "research", "review", "model",
           "data", "application", "waste", "renewable energy"}
# research document types kept; everything else (errata, retractions, editorials, paratext, peer reviews, datasets,
# software, standards, registrations, reference entries, book reviews, letters, supplementary files) is left out
KEEP_TYPES = {"article", "review", "conference-paper", "conference-abstract", "dissertation", "book-chapter", "book",
              "report", "preprint", "other"}
MAX_CONCEPTS = 20
REVIEW_TITLE = re.compile(r"\b(review|overview|state of the art|state-of-the-art|perspective|perspectives|"
                          r"progress in|advances in|recent advances|critical assessment)\b", re.I)

PROMPT = """You extract the main scientific concepts from an abstract about anaerobic digestion.

Title: {title}
Abstract: {abstract}

Rules:
- 5 to 20 concepts; only concepts the text states, no inferences.
- name: the concept normalized: English, lowercase, singular, 1 to 5 words, specific (not "study", "results",
  "process", "system", "performance", "anaerobic digestion" alone); write acronyms in full when the text defines
  them (e.g. "volatile fatty acid", not "VFA").
- category: exactly one of {categories}.
- evidence: a verbatim span of at most 12 words copied from the title or abstract that contains the concept.
Return only JSON: {{"concepts": [{{"name": "...", "category": "...", "evidence": "..."}}, ...]}}"""


def norm_title(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (t or "").lower())).strip()


def norm_text(t):
    return re.sub(r"[^a-z0-9]+", "", (t or "").lower())


def norm_name(n):
    n = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 \-/]+", " ", (n or "").lower())).strip()
    words = [w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is", "as", "os", "ys")) else w for w in n.split()]
    return " ".join(words)


def period_of(year):
    if year is None:
        return None
    if year <= 2019:
        return "history"
    if year <= 2022:
        return "train"
    if year <= 2024:
        return "validation"
    return "test"


# ------------------------------------------------------------------ corpus
def build_corpus(path, min_words):
    steps = Counter()
    recs = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        steps["downloaded"] += 1
        if r.get("language") != "en":
            steps["not English"] += 1; continue
        if len((r.get("abstract") or "").split()) < min_words:
            steps[f"abstract < {min_words} words"] += 1; continue
        if not r.get("year"):
            steps["no year"] += 1; continue
        if (r.get("type") or "other") not in KEEP_TYPES:
            steps["type not research (" + (r.get("type") or "") + ")"] += 1; continue
        recs.append(r)
    # union-find over DOI, normalized title, and near-identical titles
    parent = list(range(len(recs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i

    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a
    by_doi, by_title, by_prefix = defaultdict(list), defaultdict(list), defaultdict(list)
    for i, r in enumerate(recs):
        t = norm_title(r.get("title"))
        if r.get("doi"):
            by_doi[r["doi"]].append(i)
        if len(t.split()) >= 4:
            by_title[t].append(i)
        if len(t.split()) >= 8:
            by_prefix[" ".join(t.split()[:8])].append(i)
    for groups in (by_doi, by_title):
        for ids in groups.values():
            for j in ids[1:]:
                union(ids[0], j)
    for ids in by_prefix.values():
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                ra, rb = recs[ids[a]], recs[ids[b]]
                ta, tb = set(norm_title(ra["title"]).split()), set(norm_title(rb["title"]).split())
                if abs(ra["year"] - rb["year"]) <= 2 and len(ta & tb) / len(ta | tb) >= 0.9:
                    union(ids[a], ids[b])
    groups = defaultdict(list)
    for i in range(len(recs)):
        groups[find(i)].append(i)
    out = []
    for ids in groups.values():
        members = sorted((recs[i] for i in ids), key=lambda r: (r.get("date") or f"{r['year']}-12-31", r["id"]))
        keep = dict(members[0])
        is_review = any(m.get("type") == "review" or REVIEW_TITLE.search(m.get("title") or "") for m in members)
        keep.update(period=period_of(keep["year"]), is_review=bool(is_review),
                    merged=[m["id"] for m in members[1:]], merged_types=sorted({m.get("type") or "" for m in members}))
        out.append(keep)
    steps["duplicates merged"] = len(recs) - len(out)
    out.sort(key=lambda r: (r.get("date") or "", r["id"]))
    return out, steps


def pilot_sample(corpus, n, seed):
    """stratified: n/4 per period; inside a period, proportional to document type (largest-remainder rounding)"""
    rng = random.Random(seed)
    per = n // 4
    sample = []
    for p in ("history", "train", "validation", "test"):
        rs = [r for r in corpus if r["period"] == p]
        if not rs:
            continue
        by_type = defaultdict(list)
        for r in rs:
            by_type[r.get("type") or "other"].append(r)
        k = min(per, len(rs))
        exact = {t: k * len(v) / len(rs) for t, v in by_type.items()}
        quota = {t: int(x) for t, x in exact.items()}
        for t in sorted(exact, key=lambda t: (exact[t] - quota[t], t), reverse=True)[:k - sum(quota.values())]:
            quota[t] += 1
        for t, v in sorted(by_type.items()):
            sample += rng.sample(sorted(v, key=lambda r: r["id"]), quota[t])
    return sample


# ------------------------------------------------------------------ model calls
class Client:
    def __init__(self, model, cache_dir, key):
        self.model, self.key = model, key
        self.cache = Path(cache_dir); self.cache.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.stats = Counter(); self.cost = 0.0

    def __call__(self, prompt, tag):
        h = hashlib.sha1(json.dumps([self.model, 0, prompt, tag]).encode()).hexdigest()
        f = self.cache / f"{h}.json"
        if f.exists():
            with self.lock:
                self.stats["cached"] += 1
            return json.loads(f.read_text())
        import requests
        body = {"model": self.model, "temperature": 0, "max_tokens": 2500, "usage": {"include": True},
                "response_format": {"type": "json_object"}, "messages": [{"role": "user", "content": prompt}]}
        for attempt in range(4):
            try:
                r = requests.post(URL, headers={"Authorization": f"Bearer {self.key}"}, json=body, timeout=120)
            except Exception:
                time.sleep(3 * (attempt + 1)); continue
            if r.status_code == 402:
                raise RuntimeError("402: OpenRouter credit exhausted")
            if r.status_code in (429, 500, 502, 503):
                time.sleep(3 * (attempt + 1)); continue
            r.raise_for_status()
            d = r.json()
            u = d.get("usage") or {}
            with self.lock:
                self.stats["api"] += 1
                self.stats["prompt_tokens"] += u.get("prompt_tokens", 0)
                self.stats["completion_tokens"] += u.get("completion_tokens", 0)
                self.cost += u.get("cost", 0) or 0
            content = re.sub(r"^```(json)?|```$", "", d["choices"][0]["message"]["content"].strip(), flags=re.M)
            try:
                out = json.loads(content)
                assert isinstance(out.get("concepts"), list)
            except (json.JSONDecodeError, AssertionError, AttributeError):
                with self.lock:
                    self.stats["invalid_json"] += 1
                continue
            out["_usage"] = {k: u.get(k) for k in ("prompt_tokens", "completion_tokens", "cost")}
            f.write_text(json.dumps(out))
            return out
        with self.lock:
            self.stats["failed"] += 1
        return None


def price(model):
    import requests
    try:
        for m in requests.get("https://openrouter.ai/api/v1/models", timeout=30).json()["data"]:
            if m["id"] == model:
                return float(m["pricing"]["prompt"]), float(m["pricing"]["completion"])
    except Exception as e:
        print(f"price lookup failed ({e.__class__.__name__})")
    return None


def api_key():
    k = os.environ.get("SAIA_API_KEY")
    if k:
        return k
    sys.exit("no SAIA_API_KEY: load the OpenRouter key with the read -s line first")


def clean(out, rec):
    """keeps valid concepts and marks traceability of each evidence span"""
    text = norm_text((rec.get("title") or "") + " " + rec["abstract"])
    res, seen = [], set()
    for c in (out or {}).get("concepts", []) if out else []:
        if not isinstance(c, dict):
            continue
        name = norm_name(c.get("name")); cat = (c.get("category") or "").strip().lower()
        ev = c.get("evidence") or ""
        if not name or name in seen:          # repeated name in the same abstract: first one kept
            continue
        seen.add(name)
        res.append(dict(name=name, category=cat if cat in CATEGORIES else "invalid:" + cat, evidence=ev,
                        traced=bool(ev) and norm_text(ev) in text, generic=name in GENERIC))
    return res[:MAX_CONCEPTS]                 # the prompt asks for at most 20; extra ones are dropped in order


def spelling_key(name):
    """names that differ only in spaces or hyphens (co-digestion, co digestion, codigestion) share this key"""
    return re.sub(r"[\s\-]+", "", name)


def extract(client, recs, tag, workers):
    results = {}
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(client, PROMPT.format(title=r.get("title") or "", abstract=r["abstract"],
                                                categories=", ".join(CATEGORIES)), tag): r for r in recs}
        for i, f in enumerate(as_completed(futs), 1):
            r = futs[f]
            results[r["id"]] = f.result()
            if i % 50 == 0:
                print(f"  {tag}: {i}/{len(recs)}; spent {client.cost:.3f} $", flush=True)
    return results


def report(recs, run1, run2, client, n_corpus):
    rows1 = {r["id"]: clean(run1.get(r["id"]), r) for r in recs}
    rows2 = {r["id"]: clean(run2.get(r["id"]), r) for r in recs} if run2 else {}
    allc = [c for cs in rows1.values() for c in cs]
    n = len(recs)
    per = [len(cs) for cs in rows1.values()]
    raw = [len((run1.get(r["id"]) or {}).get("concepts") or []) for r in recs]
    dup_within = sum(len(cs) - len({c["name"] for c in cs}) for cs in rows1.values())
    # synonym duplication across the sample: names that collapse when hyphens/spaces and plural are ignored
    variants = defaultdict(set)
    for c in allc:
        variants[spelling_key(c["name"])].add(c["name"])
    jac, cat_agree, shared = [], 0, 0
    for rid, cs in rows1.items():
        if rid in rows2:
            a, b = {c["name"] for c in cs}, {c["name"] for c in rows2[rid]}
            if a | b:
                jac.append(len(a & b) / len(a | b))
            cat2 = {c["name"]: c["category"] for c in rows2[rid]}
            for c in cs:
                if c["name"] in cat2:
                    shared += 1; cat_agree += c["category"] == cat2[c["name"]]
    ok = [rid for rid, o in run1.items() if o]
    usage = [run1[rid]["_usage"] for rid in ok if run1[rid].get("_usage")]
    cost_known = [u["cost"] for u in usage if u.get("cost")]
    cost_per = sum(cost_known) / len(cost_known) if cost_known else None
    srt = sorted(jac)
    rep = dict(
        abstracts=n, valid_json_share=round(len(ok) / n, 3) if n else None,
        invalid_json_retries=client.stats["invalid_json"], failed=client.stats["failed"],
        concepts_per_abstract=dict(mean=round(sum(per) / n, 1) if n else None,
                                   min=min(per) if per else None, max=max(per) if per else None,
                                   share_below_5=round(sum(p < 5 for p in per) / n, 3) if n else None,
                                   raw_share_above_20=round(sum(x > MAX_CONCEPTS for x in raw) / n, 3) if n else None),
        categories=dict(Counter(c["category"] for c in allc).most_common()),
        invalid_category_share=round(sum(c["category"].startswith("invalid") for c in allc) / max(1, len(allc)), 3),
        generic_share=round(sum(c["generic"] for c in allc) / max(1, len(allc)), 3),
        most_frequent=Counter(c["name"] for c in allc).most_common(25),
        duplicates_within_abstract=dup_within,
        synonym_variants=[sorted(v) for v in variants.values() if len(v) > 1][:30],
        traceable_share=round(sum(c["traced"] for c in allc) / max(1, len(allc)), 3),
        reproducibility=dict(mean_jaccard=round(sum(jac) / len(jac), 3) if jac else None,
                             median_jaccard=round(srt[len(srt) // 2], 3) if srt else None,
                             category_agreement_on_shared=round(cat_agree / shared, 3) if shared else None),
        tokens_per_abstract=dict(prompt=round(sum(u["prompt_tokens"] or 0 for u in usage) / max(1, len(usage))),
                                 completion=round(sum(u["completion_tokens"] or 0 for u in usage) / max(1, len(usage)))),
        cost_per_abstract=round(cost_per, 6) if cost_per else None,
        projected_full_cost=round(cost_per * n_corpus, 2) if cost_per else None,
        pilot_spent=round(client.cost, 4))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="openalex_ad.jsonl")
    ap.add_argument("--out", default="conceptos")
    ap.add_argument("--model", default="google/gemini-2.5-flash-lite")
    ap.add_argument("--min-words", type=int, default=30)
    ap.add_argument("--pilot-size", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261130)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-usd", type=float, default=0.0)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--full", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)

    corpus, steps = build_corpus(a.input, a.min_words)
    with open(out / "corpus.jsonl", "w", encoding="utf-8") as fh:
        for r in corpus:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    summ = dict(steps=dict(steps), kept=len(corpus),
                by_period=dict(Counter(r["period"] for r in corpus)),
                reviews_by_period=dict(Counter(r["period"] for r in corpus if r["is_review"])),
                by_type=dict(Counter(r.get("type") for r in corpus).most_common()))
    (out / "corpus_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))

    sample = pilot_sample(corpus, a.pilot_size, a.seed)
    (out / "pilot_sample.txt").write_text("\n".join(r["id"] for r in sample))
    print(f"pilot sample: {len(sample)} abstracts; {dict(Counter(r['period'] for r in sample))}; "
          f"types {dict(Counter(r.get('type') for r in sample).most_common())}")

    if a.dry_run:
        chars = sum(len(PROMPT) + len(r.get("title") or "") + len(r["abstract"]) for r in corpus) / len(corpus)
        p_in, p_out = chars / 4, 450          # completion tokens: rough guess, the pilot measures the real value
        pr = price(a.model)
        if pr:
            per = p_in * pr[0] + p_out * pr[1]
            print(f"\n{a.model}: {pr[0] * 1e6:.2f} $/M prompt tokens, {pr[1] * 1e6:.2f} $/M completion tokens")
            print(f"estimate per abstract ~{p_in:.0f} + ~{p_out} tokens = {per:.6f} $")
            print(f"pilot ({len(sample)} x 2 runs): ~{2 * len(sample) * per:.3f} $; "
                  f"full corpus ({len(corpus)}): ~{len(corpus) * per:.2f} $ (the pilot measures the real cost)")
        else:
            print(f"\nmodel {a.model} not found on OpenRouter or price unavailable")
        return

    client = Client(a.model, out / "cache", api_key())
    if a.pilot:
        run1 = extract(client, sample, "run1", a.workers)
        run2 = extract(client, sample, "run2", a.workers)
        for name, run in (("pilot_run1.jsonl", run1), ("pilot_run2.jsonl", run2)):
            with open(out / name, "w", encoding="utf-8") as fh:
                for r in sample:
                    fh.write(json.dumps(dict(id=r["id"], period=r["period"], concepts=clean(run.get(r["id"]), r)),
                                        ensure_ascii=False) + "\n")
        rep = report(sample, run1, run2, client, len(corpus))
        rep["calls"] = dict(client.stats)
        (out / "pilot_report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
        print(json.dumps({k: v for k, v in rep.items() if k not in ("most_frequent", "synonym_variants")}, indent=1))
        print("most frequent:", rep["most_frequent"][:15])
        print("synonym variants (examples):", rep["synonym_variants"][:10])
        print(f"written: {out}/pilot_report.json, pilot_run1.jsonl, pilot_run2.jsonl")
        return

    if a.max_usd <= 0:
        sys.exit("--full needs --max-usd (spending limit for this run)")
    done = 0
    with open(out / "concepts.jsonl", "w", encoding="utf-8") as fh:
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {}
            for r in corpus:
                futs[ex.submit(client, PROMPT.format(title=r.get("title") or "", abstract=r["abstract"],
                                                     categories=", ".join(CATEGORIES)), "run1")] = r
            for f in as_completed(futs):
                r = futs[f]
                try:
                    res = f.result()
                except RuntimeError as e:
                    print(f"stopped: {e}"); ex.shutdown(cancel_futures=True); break
                fh.write(json.dumps(dict(id=r["id"], year=r["year"], date=r.get("date"), period=r["period"],
                                         is_review=r["is_review"], concepts=clean(res, r)), ensure_ascii=False) + "\n")
                done += 1
                if done % 500 == 0:
                    print(f"  {done}/{len(corpus)}; spent {client.cost:.2f} $", flush=True)
                if client.cost > a.max_usd:
                    print(f"STOPPED: budget {a.max_usd} $ reached; finished calls are cached, re-run to continue")
                    ex.shutdown(cancel_futures=True); break
    print(f"extracted {done}/{len(corpus)}; calls {dict(client.stats)}; spent {client.cost:.3f} $")


if __name__ == "__main__":
    main()
