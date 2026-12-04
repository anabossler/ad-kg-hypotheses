#!/usr/bin/env python3
"""Exploratory, post hoc: hypotheses that anticipated the literature, in the style of Marwitz et al. (2026).

Uses only what kg_novedad.py already computed (no model calls):
  novedad/pairs.csv        one row per concept pair of a hypothesis; category known / open / new_concept / confirmed
                           (confirmed = absent from the literature up to 2024 and first seen in 2025-26), first_year,
                           adamic_adar, aa_percentile (how expected the pair was from the 2024 graph structure)
  novedad/hypotheses.csv   one row per hypothesis (text, judge novelty)
  conceptos/concepts.jsonl concepts of each publication, to find the 2025-26 works where a confirmed pair appears
  agentes_*/juez/scores.csv and agentes_*/claims.csv   judge means and data verdicts per hypothesis

A confirmed pair with a high Adamic-Adar percentile was expected from the graph structure alone (Experiment III
shows that after this adjustment the agents do not beat the base rate). The cards therefore rank first the
confirmed pairs that the structure did NOT make likely (Adamic-Adar in the lower --aa-max % of the hypotheses' own
open and confirmed pairs; the stored aa_percentile is against all unconnected pairs, where these all exceed 99): these are the anticipations
worth showing. They are examples with their denominators, not evidence that the system forecasts better.

    python3 kg_anticipadas.py
Writes novedad/anticipadas.md, novedad/anticipadas.csv and novedad/anticipadas_summary.json.
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

CRIT = ["plausibility", "novelty", "specificity", "relevance"]
VERDICTS = ["supported", "contradicted", "mixed", "no_effect"]


def key(s):
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def is_graph(config):
    return "graph" in config and "nograph" not in config


def load_synonyms(path):
    """variant<TAB>canonical per line, if the file has that shape; otherwise no mapping"""
    syn = {}
    p = Path(path)
    if not p.exists():
        return syn
    for line in open(p, encoding="utf-8"):
        parts = [x.strip() for x in line.rstrip("\n").split("\t")]
        if len(parts) >= 2 and parts[0] and parts[1]:
            syn[key(parts[0])] = key(parts[1])
    return syn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default="novedad/pairs.csv")
    ap.add_argument("--hyp", default="novedad/hypotheses.csv")
    ap.add_argument("--concepts", default="conceptos/concepts.jsonl")
    ap.add_argument("--corpus", default="conceptos/corpus.jsonl", help="for titles, if it has id and title")
    ap.add_argument("--synonyms", default="synonyms_v4.tsv")
    ap.add_argument("--scores", nargs="*", default=["agentes_v5/juez/scores.csv", "agentes_llama/juez/scores.csv"])
    ap.add_argument("--claims", nargs="*", default=["agentes_v5/claims.csv", "agentes_llama/claims.csv"])
    ap.add_argument("--aa-max", type=float, default=50.0, help="percentile of Adamic-Adar, among the "
                    "hypotheses' own open and confirmed pairs, at or below which a confirmed pair counts as unexpected")
    ap.add_argument("--from-year", type=int, default=2025)
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--per-question", type=int, default=2)
    ap.add_argument("--out", default="novedad")
    a = ap.parse_args()

    P = list(csv.DictReader(open(a.pairs, encoding="utf-8")))
    H = {r["id"]: r for r in csv.DictReader(open(a.hyp, encoding="utf-8"))}
    aa = [fnum(r["aa_percentile"]) for r in P if fnum(r["aa_percentile"]) is not None]
    scale = 100.0 if aa and max(aa) <= 1.0 else 1.0
    print(f"pairs {len(P)} ({dict(Counter(r['category'] for r in P))}); hypotheses {len(H)}; "
          f"aa_percentile scale x{scale:g}")
    # The stored percentile is relative to ALL unconnected pairs of the 2024 graph, where almost every pair has an
    # Adamic-Adar score near zero, so the hypotheses' pairs all sit above the 99th percentile. "Unexpected" is
    # therefore judged against the hypotheses' own not-yet-known pairs (open + confirmed), by their raw score.
    import bisect
    ref = sorted(fnum(r["adamic_adar"]) for r in P if r["category"] in ("open", "confirmed")
                 and fnum(r["adamic_adar"]) is not None)
    for r in P:
        v = fnum(r["adamic_adar"])
        r["aa_rel"] = "" if v is None or not ref else str(100.0 * bisect.bisect_right(ref, v) / len(ref))
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None     # noqa: E731
    mc = med([fnum(r["aa_percentile"]) * scale for r in P if r["category"] == "confirmed" and fnum(r["aa_percentile"]) is not None])
    mo = med([fnum(r["aa_percentile"]) * scale for r in P if r["category"] == "open" and fnum(r["aa_percentile"]) is not None])
    print(f"check: median AA percentile, confirmed {mc} vs open {mo} "
          f"({'higher = more expected, as assumed' if mc is not None and mo is not None and mc >= mo else 'CHECK: confirmed pairs are not more expected; the direction of aa_percentile may be reversed'})")

    # ---------------------------------------------------------------- rates by configuration (descriptive)
    by_cfg = defaultdict(Counter)
    for r in P:
        c = by_cfg[r["config"]]
        c[r["category"]] += 1
        p = fnum(r["aa_rel"])
        if r["category"] == "confirmed" and p is not None and p <= a.aa_max:
            c["confirmed_unexpected"] += 1
    print(f"\nper configuration: confirmed / (open + confirmed) pairs; unexpected = AA percentile <= {a.aa_max:g} "
          f"among the hypotheses' open and confirmed pairs")
    rates = {}
    for cfg in sorted(by_cfg):
        c = by_cfg[cfg]
        den = c["open"] + c["confirmed"]
        rates[cfg] = dict(open=c["open"], confirmed=c["confirmed"], confirmed_unexpected=c["confirmed_unexpected"],
                          rate=round(c["confirmed"] / den, 4) if den else None,
                          rate_unexpected=round(c["confirmed_unexpected"] / den, 4) if den else None)
        print(f"  {cfg:26s} {'graph' if is_graph(cfg) else '     '}  confirmed {c['confirmed']:4d}/{den:5d} "
              f"= {100 * (rates[cfg]['rate'] or 0):4.1f} %   unexpected {c['confirmed_unexpected']:4d} "
              f"= {100 * (rates[cfg]['rate_unexpected'] or 0):4.1f} %")

    # ---------------------------------------------------------------- 2025-26 works for each confirmed pair
    syn = load_synonyms(a.synonyms)
    canon = lambda s: syn.get(key(s), key(s))                        # noqa: E731
    need = {(canon(r["a"]), canon(r["b"])) for r in P if r["category"] == "confirmed"}
    inv, year_of = defaultdict(set), {}
    for line in open(a.concepts, encoding="utf-8"):
        d = json.loads(line)
        if (d.get("year") or 0) < a.from_year:
            continue
        year_of[d["id"]] = d.get("year")
        for c in d.get("concepts", []):
            inv[canon(c.get("name"))].add(d["id"])
    titles = {}
    if Path(a.corpus).exists():
        for line in open(a.corpus, encoding="utf-8"):
            d = json.loads(line)
            if d.get("id") in year_of and d.get("title"):
                titles[d["id"]] = d["title"]
    works = {pr: sorted(inv.get(pr[0], set()) & inv.get(pr[1], set())) for pr in need}
    found = sum(1 for v in works.values() if v)
    print(f"\n{len(year_of)} works from {a.from_year}; confirmed pairs traced to at least one work: {found}/{len(need)} "
          f"(synonyms loaded: {len(syn)})")

    # ---------------------------------------------------------------- judges and data verdicts per hypothesis
    J = defaultdict(lambda: defaultdict(list))
    for f in a.scores:
        if Path(f).exists():
            for r in csv.DictReader(open(f, encoding="utf-8")):
                for m in CRIT:
                    v = fnum(r.get(m))
                    if v is not None:
                        J[r["id"]][m].append(v)
    V = defaultdict(Counter)
    for f in a.claims:
        if Path(f).exists():
            for r in csv.DictReader(open(f, encoding="utf-8")):
                V[f"{r['qid']}-{r['config']}-r{r['run']}-h{r['h']}"][r.get("verdict") or r.get("status") or "?"] += 1

    # ---------------------------------------------------------------- cards
    conf = defaultdict(list)
    for r in P:
        if r["category"] == "confirmed":
            p = fnum(r["aa_rel"])
            p0 = fnum(r["aa_percentile"])
            conf[r["id"]].append(dict(a=r["a"], b=r["b"], first_year=r["first_year"],
                                      aa_pct=None if p is None else round(p, 1),
                                      aa_pct_graph=None if p0 is None else round(p0 * scale, 2),
                                      works=works.get((canon(r["a"]), canon(r["b"])), [])))
    cands = []
    for hid, pairs in conf.items():
        unexpected = [x for x in pairs if x["aa_pct"] is not None and x["aa_pct"] <= a.aa_max]
        h = H.get(hid, {})
        jm = {m: round(sum(v) / len(v), 2) for m, v in J[hid].items() if v}
        cands.append(dict(id=hid, qid=h.get("qid", hid.split("-")[0]), config=h.get("config", ""),
                          text=h.get("text", ""), pairs=sorted(pairs, key=lambda x: x["aa_pct"] if x["aa_pct"]
                                                                is not None else 999),
                          n_unexpected=len(unexpected),
                          min_aa=min((x["aa_pct"] for x in pairs if x["aa_pct"] is not None), default=999),
                          judges=jm, verdicts=dict(V.get(hid, {}))))
    cands.sort(key=lambda c: (-c["n_unexpected"], c["min_aa"], -(c["judges"].get("plausibility") or 0)))
    out_cards, per_q, seen = [], Counter(), set()
    for c in cands:
        if c["n_unexpected"] == 0 or per_q[c["qid"]] >= a.per_question:
            continue
        sig = frozenset((key(x["a"]), key(x["b"])) for x in c["pairs"] if x["aa_pct"] is not None
                        and x["aa_pct"] <= a.aa_max)
        if sig in seen:
            continue
        seen.add(sig)
        per_q[c["qid"]] += 1
        out_cards.append(c)
        if len(out_cards) >= a.n:
            break

    n_conf = len(conf)
    n_unexp = sum(1 for c in cands if c["n_unexpected"])
    g = lambda xs: sum(1 for c in xs if is_graph(c["config"]))     # noqa: E731
    print(f"\nfunnel: {len(H)} hypotheses -> {n_conf} with a confirmed pair -> {n_unexp} with an unexpected confirmed "
          f"pair (AA percentile <= {a.aa_max:g}) -> {len(out_cards)} cards (at most {a.per_question} per question)")
    print(f"  from graph configurations: {g([c for c in cands if c['n_unexpected']])}/{n_unexp} of the unexpected; "
          f"{g(out_cards)}/{len(out_cards)} of the cards")

    out = Path(a.out)
    L = ["# Hypotheses that anticipated the literature", "",
         f"Exploratory, post hoc. Funnel: {len(H)} hypotheses; {n_conf} contain a concept pair absent from the literature "
         f"up to 2024 that appeared in {a.from_year}-26; {n_unexp} contain such a pair that the 2024 graph structure did "
         f"not make likely (Adamic-Adar in the lower {a.aa_max:g} % of the hypotheses' not-yet-known pairs). Cards: at most {a.per_question} per question. "
         "These are examples with their denominators, not evidence of better forecasting: after adjusting for "
         "Adamic-Adar, the configurations did not differ from the base rate (Experiment III).", ""]
    for i, c in enumerate(out_cards, 1):
        L.append(f"## {i}. {c['id']} · {'graph' if is_graph(c['config']) else 'no graph'}")
        L.append(f"**Hypothesis.** {c['text']}")
        for x in c["pairs"][:4]:
            w = x["works"][:3]
            ws = "; ".join(f"{titles.get(k, k)} ({year_of.get(k)})" for k in w) if w else "work not traced"
            L.append(f"- *{x['a']}* + *{x['b']}*: first seen {x['first_year'] or '?'}, AA percentile among "
                     f"the hypotheses' pairs {x['aa_pct']} (in the whole graph {x['aa_pct_graph']}); {ws}")
        jm = c["judges"]
        L.append(f"*Judges:* " + ", ".join(f"{m} {jm[m]:.2f}" for m in CRIT if m in jm) +
                 f" · *Data:* " + (", ".join(f"{k} {v}" for k, v in c["verdicts"].items()) or "no claims"))
        L.append("")
    (out / "anticipadas.md").write_text("\n".join(L), encoding="utf-8")
    with open(out / "anticipadas.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "id", "qid", "config", "graph", "n_unexpected", "min_aa_pct", "pair_a", "pair_b",
                    "first_year", "aa_pct", "works_2025_26", "plausibility", "novelty", "verdicts", "text"])
        for i, c in enumerate(out_cards, 1):
            for x in c["pairs"]:
                w.writerow([i, c["id"], c["qid"], c["config"], int(is_graph(c["config"])), c["n_unexpected"],
                            c["min_aa"], x["a"], x["b"], x["first_year"], x["aa_pct"], " | ".join(x["works"][:5]),
                            c["judges"].get("plausibility", ""), c["judges"].get("novelty", ""),
                            json.dumps(c["verdicts"]), c["text"]])
    summary = dict(note="exploratory, post hoc; no model calls", aa_max=a.aa_max, from_year=a.from_year,
                   hypotheses=len(H), with_confirmed=n_conf, with_unexpected_confirmed=n_unexp,
                   cards=len(out_cards), cards_from_graph=g(out_cards), pairs_traced=found, pairs_confirmed=len(need),
                   per_config=rates)
    (out / "anticipadas_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"\nwritten: {out}/anticipadas.md, anticipadas.csv, anticipadas_summary.json")
    for i, c in enumerate(out_cards[:10], 1):
        x = c["pairs"][0]
        print(f"  {i:2d}. {c['id']:34s} {x['a']} + {x['b']} ({x['first_year']}, AA pct {x['aa_pct']}, "
              f"{len(x['works'])} works)")


if __name__ == "__main__":
    main()
