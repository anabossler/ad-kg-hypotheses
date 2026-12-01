#!/usr/bin/env python3
"""Experiment III, step 5: objective novelty of the Experiment II hypotheses (PROTOCOL_v4, section 7 and clarification 7).

Each hypothesis statement (the "hypothesis" field, not the rationale) goes through the same concept extraction as the
abstracts: same prompt, model, temperature and post-processing (evidence traced in the statement, valid category,
synonyms_v4.tsv, generic concepts dropped, spelling variants merged). Every pair of concepts of a hypothesis is then
classified against the literature (the 24,482 abstracts of Experiment III):
  known          both concepts appear in works up to 2024 and co-occur in at least one of them
  confirmed      both concepts appear up to 2024, never together up to 2024, together for the first time in 2025-2026
  open           both concepts appear up to 2024 and never co-occur up to November 2026
  new_concept    at least one concept never appears in works up to 2024 (reported apart, left out of the shares)
For pairs of nodes of the 2024 graph that are unconnected, the Adamic-Adar score and its percentile among a random
sample of unconnected pairs are reported (the link-prediction view of the same pair).

Per hypothesis: novel combination = at least one pair that is confirmed or open; confirmed = at least one confirmed
pair. Per configuration: shares with 95 % bootstrap intervals over questions; pre-specified paired contrasts (Holm
within each measure); Spearman correlation between the judges' novelty score and the objective measures.

Usage:
  python3 kg_novedad.py --dry-run
  python3 kg_novedad.py --run --max-usd 1
"""
import argparse
import csv
import json
import pickle
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kg_conceptos import CATEGORIES, PROMPT, Client, api_key, clean, price  # noqa: E402
from kg_enlaces import load_synonyms, load_works  # noqa: E402
from kg_conceptos import GENERIC, spelling_key  # noqa: E402

CONTRASTS = [("graph_agent_full", "agent_full_nograph"), ("llama_graph_agent_full", "llama_agent_full_nograph"),
             ("graph_agent", "agent_nograph"), ("graph", "llm"), ("graph_concrete", "llm_concrete"),
             ("rag", "llm"), ("dense_rag", "rag")]
CUTOFF_YEAR = {"llama": 2024}          # first post-cutoff year of the generator; Gemini (default) 2025


def load_hypotheses(paths):
    out = []
    for p in paths:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            for i, h in enumerate(r.get("hypotheses") or [], 1):
                text = (h.get("hypothesis") or "").strip() if isinstance(h, dict) else str(h).strip()
                if text:
                    out.append(dict(id=f"{r['qid']}-{r['config']}-r{r['run']}-h{i}", qid=r["qid"], config=r["config"],
                                    run=r["run"], h=i, text=text))
    return out


def load_judges(paths):
    nov = defaultdict(list)
    for p in paths:
        if not Path(p).exists():
            continue
        for r in csv.DictReader(open(p, encoding="utf-8")):
            try:
                nov[r["id"]].append(float(r["novelty"]))
            except (KeyError, ValueError):
                pass
    return {k: sum(v) / len(v) for k, v in nov.items()}


def concept_keys(cl, synonyms):
    keys = []
    for c in cl:
        if not c["traced"] or c["category"].startswith("invalid"):
            continue
        name = synonyms.get(c["name"], c["name"])
        if name in GENERIC or c["generic"]:
            continue
        k = spelling_key(name)
        if k and k not in keys:
            keys.append(k)
    return keys


def boot(qids, stat, n=2000, seed=5):
    rng = np.random.default_rng(seed)
    q = np.array(sorted(set(qids)))
    vals = []
    for _ in range(n):
        s = stat(rng.choice(q, len(q), replace=True))
        if s is not None:
            vals.append(s)
    return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)] if vals else None


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [None] * len(ps), 0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = round(run, 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hyp", nargs="+", default=["agentes_v5/hypotheses.jsonl", "agentes_llama/hypotheses.jsonl"])
    ap.add_argument("--judges", nargs="+", default=["agentes_v5/juez/scores.csv", "agentes_llama/juez/scores.csv"])
    ap.add_argument("--concepts", default="conceptos/concepts.jsonl")
    ap.add_argument("--graph", default="enlaces/graph_2024.pkl")
    ap.add_argument("--synonyms", default="synonyms_v4.tsv")
    ap.add_argument("--model", default="google/gemini-2.5-flash-lite")
    ap.add_argument("--out", default="novedad")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-usd", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=20261201)
    g_ = ap.add_mutually_exclusive_group(required=True)
    g_.add_argument("--dry-run", action="store_true")
    g_.add_argument("--run", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)

    hyps = load_hypotheses(a.hyp)
    print(f"{len(hyps)} hypotheses; per configuration: {dict(Counter(h['config'] for h in hyps))}")
    prompts = [PROMPT.format(title="", abstract=h["text"], categories=", ".join(CATEGORIES)) for h in hyps]

    # leakage check: did the broad-graph abstracts used by the graph configurations include works of 2025 or later?
    if Path("abstracts_amplio.jsonl").exists():
        doi_year = {}
        if Path("openalex_ad.jsonl").exists():
            for line in open("openalex_ad.jsonl", encoding="utf-8"):
                r = json.loads(line)
                if r.get("doi"):
                    doi_year[r["doi"].lower().replace("https://doi.org/", "")] = r.get("year")
        yrs = Counter()
        for line in open("abstracts_amplio.jsonl", encoding="utf-8"):
            r = json.loads(line)
            y = r.get("year") or r.get("publication_year")
            if not y and r.get("doi"):
                y = doi_year.get(str(r["doi"]).lower().replace("https://doi.org/", ""))
            yrs["2025+" if (y or 0) >= 2025 else ("unknown" if not y else "<=2024")] += 1
        print(f"leakage check, abstracts_amplio.jsonl (used by the graph configurations): {dict(yrs)}")

    if a.dry_run:
        chars = sum(len(p) for p in prompts) / max(1, len(prompts))
        pr = price(a.model)
        if pr:
            per = chars / 4 * pr[0] + 300 * pr[1]
            print(f"{a.model}: about {chars / 4:.0f} prompt + ~300 completion tokens per hypothesis; "
                  f"{len(hyps)} calls ~ {len(hyps) * per:.2f} $ (cached calls are free)")
        else:
            print("price lookup failed; the abstracts cost 0.0003 $ each, these prompts are shorter")
        return

    if a.max_usd <= 0:
        sys.exit("--run needs --max-usd")
    client = Client(a.model, out / "cache", api_key())
    synonyms = load_synonyms(a.synonyms)
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda p: client(p, "hyp"), prompts))
    print(f"extraction: calls {dict(client.stats)}; spent {client.cost:.3f} $")
    if client.cost > a.max_usd:
        print(f"warning: spent more than --max-usd ({a.max_usd} $)")
    for h, r in zip(hyps, res):
        cl = clean(r, dict(title="", abstract=h["text"]))
        h["concepts_raw"] = [c["name"] for c in cl]
        h["keys"] = concept_keys(cl, synonyms)
        h["extracted"] = r is not None
    with open(out / "hypothesis_concepts.jsonl", "w", encoding="utf-8") as fh:
        for h in hyps:
            fh.write(json.dumps({k: h[k] for k in ("id", "qid", "config", "run", "h", "text", "concepts_raw", "keys",
                                                   "extracted")}, ensure_ascii=False) + "\n")

    # literature index, same rules as kg_enlaces.py
    works, display, cats, _ = load_works(a.concepts, synonyms, False)
    first_concept = {}
    postings = defaultdict(list)
    for wi, (y, _, ks) in enumerate(works):
        for k in ks:
            postings[k].append(wi)
            first_concept[k] = min(first_concept.get(k, 9999), y)
    post = {k: set(v) for k, v in postings.items()}
    years = np.array([w[0] for w in works])

    def pair_first(a_, b_):
        s1, s2 = post.get(a_), post.get(b_)
        if not s1 or not s2:
            return None
        if len(s1) > len(s2):
            s1, s2 = s2, s1
        common = [i for i in s1 if i in s2]
        return int(years[common].min()) if common else None

    G = pickle.load(open(a.graph, "rb"))
    idx = {k: i for i, k in enumerate(G["nodes"])}
    A = G["A"].tocsr(); deg = np.asarray(A.sum(axis=1)).ravel()
    aa_w = np.where(deg >= 2, 1.0 / np.log(np.maximum(deg, 2)), 0.0)
    rng = np.random.default_rng(a.seed); n = A.shape[0]
    su, sv = rng.integers(0, n, 300000), rng.integers(0, n, 300000)
    keep = (su != sv) & (np.asarray(A[su, sv]).ravel() == 0)
    ref = np.sort(np.asarray(A[su[keep]].multiply(A[sv[keep]]) @ aa_w).ravel())

    pair_rows = []
    for h in hyps:
        h_pairs = Counter()
        for a_, b_ in combinations(sorted(h["keys"]), 2):
            fa, fb = first_concept.get(a_, 9999), first_concept.get(b_, 9999)
            fy = pair_first(a_, b_)
            if fa > 2024 or fb > 2024:
                cat = "new_concept"
            elif fy is not None and fy <= 2024:
                cat = "known"
            elif fy is not None:
                cat = "confirmed"
            else:
                cat = "open"
            aa = pct = None
            if cat != "known" and a_ in idx and b_ in idx:
                i, j = idx[a_], idx[b_]
                if A[i, j] == 0:
                    aa = float((A[i].multiply(A[j]) @ aa_w).sum())
                    pct = round(float(np.searchsorted(ref, aa, side="right") / len(ref)), 4)
            h_pairs[cat] += 1
            pair_rows.append(dict(id=h["id"], qid=h["qid"], config=h["config"], a=display.get(a_, a_),
                                  b=display.get(b_, b_), category=cat, first_year=fy, adamic_adar=aa,
                                  aa_percentile=pct))
        h["pairs"] = dict(h_pairs)
        ev = sum(h_pairs[c] for c in ("known", "confirmed", "open"))
        h["evaluable_pairs"] = ev
        h["novel_combination"] = int(h_pairs["confirmed"] + h_pairs["open"] > 0) if ev else None
        h["has_confirmed"] = int(h_pairs["confirmed"] > 0) if ev else None
        h["share_not_known"] = (h_pairs["confirmed"] + h_pairs["open"]) / ev if ev else None

    with open(out / "pairs.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(pair_rows[0])); wr.writeheader(); wr.writerows(pair_rows)
    judges = load_judges(a.judges)
    for h in hyps:
        h["judge_novelty"] = judges.get(h["id"])
    with open(out / "hypotheses.csv", "w", newline="", encoding="utf-8") as fh:
        cols = ["id", "qid", "config", "run", "h", "text", "evaluable_pairs", "novel_combination", "has_confirmed",
                "share_not_known", "judge_novelty"]
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); wr.writeheader(); wr.writerows(hyps)

    # ---- per configuration
    by_cfg = defaultdict(list)
    for h in hyps:
        by_cfg[h["config"]].append(h)
    pairs_by_cfg = defaultdict(list)
    for p in pair_rows:
        pairs_by_cfg[p["config"]].append(p)

    def cfg_stats(cfg, qsel=None):
        hs = [h for h in by_cfg[cfg] if h["evaluable_pairs"] and (qsel is None or h["qid"] in qsel)]
        ps = [p for p in pairs_by_cfg[cfg] if p["category"] != "new_concept" and (qsel is None or p["qid"] in qsel)]
        if not hs or not ps:
            return None
        return dict(novel=np.mean([h["novel_combination"] for h in hs]),
                    confirmed_h=np.mean([h["has_confirmed"] for h in hs]),
                    known=np.mean([p["category"] == "known" for p in ps]),
                    confirmed=np.mean([p["category"] == "confirmed" for p in ps]),
                    open=np.mean([p["category"] == "open" for p in ps]))

    def weighted_stat(cfg, qs, key):
        """recompute a share with questions resampled (with repetition)"""
        cnt = Counter(qs)
        hs = [h for h in by_cfg[cfg] if h["evaluable_pairs"] and h["qid"] in cnt]
        ps = [p for p in pairs_by_cfg[cfg] if p["category"] != "new_concept" and p["qid"] in cnt]
        if key in ("novel", "confirmed_h"):
            f = "novel_combination" if key == "novel" else "has_confirmed"
            w = [cnt[h["qid"]] for h in hs]; x = [h[f] for h in hs]
        else:
            w = [cnt[p["qid"]] for p in ps]; x = [p["category"] == key for p in ps]
        return float(np.average(x, weights=w)) if w and sum(w) else None

    summary = dict(hypotheses=len(hyps), extraction=dict(client.stats), spent_usd=round(client.cost, 4),
                   without_concepts=sum(not h["keys"] for h in hyps),
                   without_evaluable_pairs=sum(not h["evaluable_pairs"] for h in hyps), configs={}, contrasts={})
    print(f"\nhypotheses {len(hyps)}; without concepts {summary['without_concepts']}; "
          f"without an evaluable pair {summary['without_evaluable_pairs']}")
    print(f"\n{'config':26s} {'hyp':>5s} {'pairs':>6s}  {'novel comb.':>22s}  {'with confirmed':>22s}  "
          f"{'pairs known':>8s} {'confirmed':>9s} {'open':>6s} {'new conc.':>9s}  AA pct (median, non-known)")
    for cfg in sorted(by_cfg):
        s = cfg_stats(cfg)
        if not s:
            continue
        qs = [h["qid"] for h in by_cfg[cfg]]
        ci_n = boot(qs, lambda q: weighted_stat(cfg, q, "novel"))
        ci_c = boot(qs, lambda q: weighted_stat(cfg, q, "confirmed_h"))
        allp = pairs_by_cfg[cfg]
        newc = np.mean([p["category"] == "new_concept" for p in allp]) if allp else 0
        pcts = [p["aa_percentile"] for p in allp if p["aa_percentile"] is not None]
        summary["configs"][cfg] = dict(hypotheses=len(by_cfg[cfg]), pairs=len(allp), novel_combination=round(s["novel"], 3),
                                       novel_ci=ci_n, with_confirmed=round(s["confirmed_h"], 3), confirmed_ci=ci_c,
                                       pairs_known=round(s["known"], 3), pairs_confirmed=round(s["confirmed"], 4),
                                       pairs_open=round(s["open"], 3), pairs_new_concept=round(float(newc), 3),
                                       aa_percentile_median=round(float(np.median(pcts)), 3) if pcts else None)
        c = summary["configs"][cfg]
        print(f"{cfg:26s} {c['hypotheses']:5d} {c['pairs']:6d}  {c['novel_combination']:.3f} {str(ci_n):>15s}  "
              f"{c['with_confirmed']:.3f} {str(ci_c):>15s}  {c['pairs_known']:8.3f} {c['pairs_confirmed']:9.4f} "
              f"{c['pairs_open']:6.3f} {c['pairs_new_concept']:9.3f}  {c['aa_percentile_median']}")

    # post-cutoff confirmation by generator (Llama: first co-occurrence 2024 or later counts as after its cutoff)
    print("\nconfirmed after the generator's knowledge cutoff (pairs whose first co-occurrence is after the cutoff):")
    for cfg in sorted(by_cfg):
        cy = CUTOFF_YEAR["llama"] if cfg.startswith("llama") else 2025
        ps = [p for p in pairs_by_cfg[cfg] if p["category"] != "new_concept"]
        if ps:
            share = np.mean([p["first_year"] is not None and p["first_year"] >= cy for p in ps])
            summary["configs"][cfg]["pairs_first_after_cutoff"] = round(float(share), 4)
            print(f"  {cfg:26s} cutoff {cy}: {share:.4f}")

    # contrasts, paired over questions
    print("\npre-specified contrasts (difference A - B; 95 % CI and two-sided p by paired bootstrap over questions)")
    for key, label in (("novel", "hypotheses with a novel combination"), ("confirmed_h", "hypotheses with a confirmed pair")):
        rows = []
        for A_, B_ in CONTRASTS:
            if A_ not in by_cfg or B_ not in by_cfg:
                continue
            q = sorted({h["qid"] for h in by_cfg[A_]} & {h["qid"] for h in by_cfg[B_]})
            obs_a, obs_b = weighted_stat(A_, q, key), weighted_stat(B_, q, key)
            if obs_a is None or obs_b is None:
                continue
            rng2 = np.random.default_rng(a.seed); diffs = []
            for _ in range(2000):
                s = list(rng2.choice(q, len(q), replace=True))
                da, db = weighted_stat(A_, s, key), weighted_stat(B_, s, key)
                if da is not None and db is not None:
                    diffs.append(da - db)
            diffs = np.array(diffs); d = obs_a - obs_b
            p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
            rows.append([f"{A_} - {B_}", round(d, 3), [round(float(np.percentile(diffs, 2.5)), 3),
                                                        round(float(np.percentile(diffs, 97.5)), 3)], round(float(p), 4)])
        hp = holm([r[3] for r in rows])
        summary["contrasts"][key] = [dict(contrast=r[0], diff=r[1], ci95=r[2], p=r[3], holm=h_) for r, h_ in zip(rows, hp)]
        print(f"  {label}")
        for r, h_ in zip(rows, hp):
            print(f"    {r[0]:50s} {r[1]:+.3f}  {r[2]}  p={r[3]:.4f}  Holm={h_:.4f}")

    # judges' novelty vs objective novelty
    hs = [h for h in hyps if h["judge_novelty"] is not None and h["evaluable_pairs"]]
    if hs:
        res_j = {}
        for f in ("share_not_known", "novel_combination", "has_confirmed"):
            x = np.array([h["judge_novelty"] for h in hs]); y = np.array([h[f] for h in hs], dtype=float)
            rho = spearmanr(x, y).correlation
            qid = np.array([h["qid"] for h in hs])

            def rho_q(q, x=x, y=y, qid=qid):
                m = np.concatenate([np.where(qid == qq)[0] for qq in q])
                return spearmanr(x[m], y[m]).correlation if len(m) > 10 and len(set(y[m])) > 1 else None
            ci = boot(list(qid), rho_q, n=1000)
            res_j[f] = dict(spearman=round(float(rho), 3), ci95=ci, n=len(hs))
        summary["judge_novelty_vs_objective"] = res_j
        print("\njudges' novelty score vs objective novelty (Spearman, 95 % CI by bootstrap over questions):")
        for f, r in res_j.items():
            print(f"  {f:20s} {r['spearman']:+.3f}  {r['ci95']}  n={r['n']}")

    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"\nwritten: {out}/summary.json, hypotheses.csv, pairs.csv, hypothesis_concepts.jsonl")


if __name__ == "__main__":
    main()
