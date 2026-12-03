#!/usr/bin/env python3
"""Experiment I with an experimental knowledge graph (PROTOCOL_v6.md).

The experimental knowledge graph (EKG) is built from the curated measurements of the development studies only:
  nodes  study, record (one experiment), substrate, substrate class, treatment family
  edges  record -in-> study, record -uses-> substrate, substrate -is_a-> class, record -treated_with-> family,
         record -measured-> BMP (value, unit, conditions), family -changes_bmp_of-> substrate (treated vs control in the
         same study: control and treated BMP, relative change)
For a case, the graph is traversed from the case's substrate, class and treatment family (never from its measured BMP):
  1. records of the same substrate (same normalized name) in other studies
  2. treated-vs-control effects of the case's treatment family (same class first)
  3. records of the same class whose substrate shares the head word ("manure", "straw")
  4. other records of the same class, nearest in conditions and composition
until 6,000 characters (the excerpt budget of rag) or 20 records, at most 4 records per study (so that one study with
many records does not fill the context). Records of the case's own study are never used.

Configurations:
  ekg          Llama 3.3 70B, the prompt of llm/rag with the EKG evidence instead of literature excerpts (new calls)
  ekg_median   the median BMP of the records retrieved for the case, no language model (cost 0)
Compared with the finished runs of PROTOCOL_v5 (bmp_llm/predictions.csv) and the reference models
(bmp_bench/baselines/predictions.csv), on the same 46 test cases and 60 development cases.

Usage:
  python3 kg_bmp_ekg.py --dry-run            # builds the EKG, shows two contexts, estimates the cost
  python3 kg_bmp_ekg.py --run --max-usd 1
  python3 kg_bmp_ekg.py --analyze            # from the finished runs, no calls
"""
import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kg_bmp_llm import (CLASS_TEXT, LO, HI, PREDICT, PRICE, boot_idx, ci, core, describe, fmt, fnum, holm,  # noqa: E402
                        parse_bmp, select)

BUDGET_EKG, MAX_RECORDS, PER_STUDY = 6000, 20, 4
CTX_EKG = "\nMeasured results of other experiments, from a curated database of published studies (not this experiment):\n{items}\n"
USE_EKG = "Use the measured values where the experiments are comparable; do not cite references.\n"
NUMERIC = ["temperature_c", "isr", "vs_ts", "ts_pct", "cn_ratio", "bmp_theoretical_elemental", "C_pct_ts", "N_pct_ts",
           "lignin_pct_ts", "cellulose_pct_ts", "hemicellulose_pct_ts", "protein_pct_ts", "lipid_pct_ts",
           "carbohydrate_pct_ts"]
NO_FAMILY = {"", "unspecified", "none_or_control"}
PRIMARY = ("ekg", "rag")
SECONDARY = [("ekg", "llm"), ("ekg", "curated|median_class"), ("ekg", "curated|random_forest"), ("ekg", "ekg_median")]
SHOW = ["llm", "rag", "agent_full_nograph", "graph_agent_full", "ekg", "ekg_median",
        "curated|median_class", "curated|random_forest", "curated|xgboost", "curated|median_global"]


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"\([^)]*\)", " ", (s or "").lower())).strip()


def head(s):
    w = re.findall(r"[a-z]+", norm(s))
    return w[-1].rstrip("s") if w else ""


class EKG:
    def __init__(self, cases, pairs):
        self.recs = [c for c in cases if c["split"] == "dev"]
        self.pairs = [p for p in pairs if p["split"] == "dev"]
        self.byid = {c["case_id"]: c for c in cases}
        vals = {k: [fnum(c[k]) for c in self.recs if fnum(c[k]) is not None] for k in NUMERIC}
        self.sd = {k: (statistics.pstdev(v) or 1.0) for k, v in vals.items() if len(v) > 2}

    def edges(self):
        out = []
        for c in self.recs:
            r = f"record:{c['case_id']}"
            out += [(r, "in", f"study:{c['study_key']}", "", ""),
                    (r, "uses", f"substrate:{norm(c['substrate'])}", "", ""),
                    (f"substrate:{norm(c['substrate'])}", "is_a", f"class:{c['substrate_class']}", "", ""),
                    (r, "measured", "BMP", c["bmp"], "mL CH4/g VS")]
            if c["treatment_family"] not in NO_FAMILY:
                out.append((r, "treated_with", f"family:{c['treatment_family']}", "", ""))
            for k in NUMERIC:
                if fnum(c[k]) is not None:
                    out.append((r, "condition", k, c[k], ""))
        for p in self.pairs:
            out.append((f"family:{p['treatment_family']}", "changes_bmp_of", f"substrate:{norm(p['substrate'])}",
                        p["effect_rel"], f"study {p['study_key']}: {p['bmp_control']} -> {p['bmp_treated']}"))
        return out

    def dist(self, a, b):
        d = [((fnum(a[k]) - fnum(b[k])) / self.sd[k]) ** 2 for k in self.sd
             if fnum(a[k]) is not None and fnum(b[k]) is not None]
        x = sum(d) / len(d) if d else 2.0
        if a["temperature_regime"] and b["temperature_regime"] and a["temperature_regime"] != b["temperature_regime"]:
            x += 0.5
        return x

    @staticmethod
    def rec_line(r):
        parts = [f"{r['substrate']} ({CLASS_TEXT.get(r['substrate_class'], r['substrate_class'])})"]
        if r["treatment"].strip():
            parts.append(f"label: {r['treatment'].strip()[:60]}")
        if r["co_substrate"].strip():
            parts.append(f"co-substrate: {r['co_substrate'].strip()[:40]}")
        if r["reactor"]:
            parts.append(r["reactor"])
        t = fnum(r["temperature_c"])
        if r["temperature_regime"] or t is not None:
            parts.append(" ".join(x for x in (r["temperature_regime"], f"{fmt(t)} °C" if t is not None else "") if x))
        for k, name in (("isr", "ISR"), ("vs_ts", "VS/TS"), ("cn_ratio", "C/N")):
            if fnum(r[k]) is not None:
                parts.append(f"{name} {fmt(fnum(r[k]))}")
        comp = [f"{n} {fmt(fnum(r[k]))}" for k, n in (("lignin_pct_ts", "lignin"), ("cellulose_pct_ts", "cellulose"),
                                                      ("protein_pct_ts", "protein"), ("lipid_pct_ts", "lipid"),
                                                      ("carbohydrate_pct_ts", "carbohydrate")) if fnum(r[k]) is not None]
        if comp:
            parts.append("% TS: " + ", ".join(comp))
        return f"- [{r['study_key'].split('__')[0]}] " + "; ".join(parts) + f" -> measured BMP {fmt(float(r['bmp']))} mL CH4/g VS"

    @staticmethod
    def pair_line(p):
        return (f"- [{p['study_key'].split('__')[0]}] {p['treatment_family'].replace('_', ' ')} pretreatment of "
                f"{p['substrate']} ({p['treatment'][:40]}): BMP {fmt(float(p['bmp_control']))} untreated -> "
                f"{fmt(float(p['bmp_treated']))} treated ({float(p['effect_rel']) * 100:+.0f} %)")

    def retrieve(self, c):
        """the evidence lines and the records used, by graph traversal from the case's substrate, class and family"""
        own = c["study_key"]
        pool = [r for r in self.recs if r["study_key"] != own]
        n, cls, hd = norm(c["substrate"]), c["substrate_class"], head(c["substrate"])
        tier = {}
        for r in pool:
            if norm(r["substrate"]) == n:
                tier[r["case_id"]] = 1
            elif r["substrate_class"] == cls and hd and head(r["substrate"]) == hd:
                tier[r["case_id"]] = 3
            elif r["substrate_class"] == cls:
                tier[r["case_id"]] = 4
        ranked = sorted((r for r in pool if r["case_id"] in tier),
                        key=lambda r: (tier[r["case_id"]], self.dist(c, r), r["case_id"]))
        pairs = []
        if c["treatment_family"] not in NO_FAMILY:
            pairs = sorted((p for p in self.pairs if p["treatment_family"] == c["treatment_family"]
                            and p["study_key"] != own),
                           key=lambda p: (p["substrate_class"] != cls, p["pair_id"]))[:4]
        lines, used, size, per = [], [], 0, Counter()
        items = [("r", r) for r in ranked if tier[r["case_id"]] == 1] + [("p", p) for p in pairs] + \
                [("r", r) for r in ranked if tier[r["case_id"]] > 1]
        for kind, x in items:
            if kind == "r" and per[x["study_key"]] >= PER_STUDY:
                continue
            line = self.rec_line(x) if kind == "r" else self.pair_line(x)
            if size + len(line) + 1 > BUDGET_EKG or len(used) >= MAX_RECORDS:
                break
            lines.append(line); size += len(line) + 1
            if kind == "r":
                used.append(x); per[x["study_key"]] += 1
        return lines, used, dict(tier1=sum(tier[r["case_id"]] == 1 for r in used), pairs=len(pairs),
                                 tier3=sum(tier[r["case_id"]] == 3 for r in used),
                                 tier4=sum(tier[r["case_id"]] == 4 for r in used), chars=size)


def prompt_for(c, lines):
    return PREDICT.format(case=describe(c), context=CTX_EKG.format(items="\n".join(lines)), use_context=USE_EKG)


def analyze(cases, preds, n_boot, seed):
    studies = defaultdict(list)
    for i, c in enumerate(cases):
        studies[c["study_key"]].append(i)
    y = np.array([float(c["bmp"]) for c in cases])
    P = {m: np.array([preds[m][c["case_id"]] for c in cases]) for m in preds if all(c["case_id"] in preds[m] for c in cases)}
    allidx = np.arange(len(cases))
    boots = list(boot_idx(studies, n_boot, seed))
    metrics = {}
    for m, p in P.items():
        bs = [core(y, p, b) for b in boots]
        metrics[m] = dict(core(y, p, allidx), mae_ci95=ci([b["mae"] for b in bs]), r2_ci95=ci([b["r2"] for b in bs]))
        metrics[m] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in metrics[m].items()}

    def contrast(a, b):
        if a not in P or b not in P:
            return None
        ea, eb = np.abs(P[a] - y), np.abs(P[b] - y)
        d = float((ea - eb).mean())
        bs = [float((ea[i] - eb[i]).mean()) for i in boots]
        p = min(1.0, 2 * min(sum(x <= 0 for x in bs), sum(x >= 0 for x in bs)) / len(bs))
        return dict(diff_mae=round(d, 2), ci95=ci(bs), p=round(p, 4))
    prim = {f"{PRIMARY[0]} - {PRIMARY[1]}": contrast(*PRIMARY)}
    sec = {f"{a} - {b}": contrast(a, b) for a, b in SECONDARY}
    ks = [k for k, v in sec.items() if v]
    for k, h in zip(ks, holm([sec[k]["p"] for k in ks])):
        sec[k]["holm"] = round(h, 4)
    by_class = {}
    for cl in sorted({c["substrate_class"] for c in cases}):
        ii = np.array([i for i, c in enumerate(cases) if c["substrate_class"] == cl])
        by_class[cl] = dict(n=len(ii), **{m: round(float(np.abs(P[m][ii] - y[ii]).mean()), 1) for m in P})
    return dict(n_cases=len(cases), n_studies=len(studies), metrics=metrics, primary=prim, secondary=sec,
                by_class_mae=by_class)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", default="bmp_bench")
    ap.add_argument("--baselines", default="bmp_bench/baselines/predictions.csv")
    ap.add_argument("--previous", default="bmp_llm/predictions.csv", help="finished runs of PROTOCOL_v5")
    ap.add_argument("--model", default="meta-llama/llama-3.3-70b-instruct")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--dev-runs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--per-study", type=int, default=1)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="bmp_ekg")
    ap.add_argument("--max-usd", type=float, default=0.0)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--analyze", action="store_true")
    a = ap.parse_args()

    cases = list(csv.DictReader(open(Path(a.bench) / "cases.csv", encoding="utf-8")))
    pairs = list(csv.DictReader(open(Path(a.bench) / "pairs.csv", encoding="utf-8")))
    test, dev = select(cases, a.seed, a.per_study)
    todo = test + dev
    ekg = EKG(cases, pairs)
    out = Path(a.out); out.mkdir(exist_ok=True)
    E = ekg.edges()
    with open(out / "ekg_edges.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["source", "relation", "target", "value", "note"]); w.writerows(E)
    nodes = {x for e in E for x in (e[0], e[2]) if ":" in x}
    kinds = Counter(x.split(":")[0] for x in nodes)
    print(f"EKG from {len(ekg.recs)} development records ({len({r['study_key'] for r in ekg.recs})} studies) and "
          f"{len(ekg.pairs)} treated-control pairs: {len(nodes)} nodes {dict(kinds)}, {len(E)} edges "
          f"({dict(Counter(e[1] for e in E))}); written {out}/ekg_edges.csv")
    print(f"cases: {len(test)} test ({len({c['study_key'] for c in test})} studies) + {len(dev)} dev sample")

    ctx = {c["case_id"]: ekg.retrieve(c) for c in todo}
    leak = sum(any(r["study_key"] == c["study_key"] for r in ctx[c["case_id"]][1]) for c in todo)
    test_in_graph = sum(1 for r in ekg.recs if r["split"] != "dev")
    print(f"checks: records of the case's own study in its context {leak}; test records in the graph {test_in_graph}")
    st = {k: [ctx[c['case_id']][2][k] for c in test] for k in ("tier1", "pairs", "tier3", "tier4", "chars")}
    print("test cases, per case (median [min-max]): " + "; ".join(
        f"{k} {statistics.median(v):g} [{min(v)}-{max(v)}]" for k, v in st.items()))
    print(f"test cases with records of the same substrate: {sum(1 for v in st['tier1'] if v)} / {len(test)}")

    # ekg_median: no language model
    preds = defaultdict(dict)
    dev_median = statistics.median(float(c["bmp"]) for c in cases if c["split"] == "dev")
    for c in todo:
        used = ctx[c["case_id"]][1]
        preds["ekg_median"][c["case_id"]] = statistics.median(float(r["bmp"]) for r in used) if used else dev_median

    if a.dry_run:
        for c in (test[0], test[len(test) // 2]):
            print(f"\n== example prompt, case {c['case_id']} ({c['study_key']}), measured BMP hidden "
                  f"({len(prompt_for(c, ctx[c['case_id']][0]))} characters)\n" + prompt_for(c, ctx[c["case_id"]][0]))
        n = len(test) * a.runs + len(dev) * a.dev_runs
        chars = statistics.mean(len(prompt_for(c, ctx[c["case_id"]][0])) for c in todo)
        pin, pout = PRICE.get(a.model, (0.59, 0.79))
        usd = n * (chars / 4 * pin + 150 * pout) / 1e6
        print(f"\ncost: {n} calls, ~{chars:,.0f} prompt characters each, ~{usd:.2f} $ "
              f"(list price {pin}/{pout} $ per million tokens); suggested --max-usd {max(1, math.ceil(2 * usd))}")
        if not Path(a.previous).exists():
            print(f"WARNING: {a.previous} not found: the comparison with the PROTOCOL_v5 runs needs it")
        return

    from kg_agentes import LLM
    import kg_construir as K
    llm = LLM(a.model, out / "cache", K.api_key() if a.run else None)
    spent = lambda: llm.usage["cost"] if llm.usage.get("cost") else \
        (llm.usage["prompt_tokens"] * PRICE.get(a.model, (0.59, 0.79))[0] +
         llm.usage["completion_tokens"] * PRICE.get(a.model, (0.59, 0.79))[1]) / 1e6

    def task(c, run):
        p = prompt_for(c, ctx[c["case_id"]][0])
        tag = f"bmp-ekg-{c['case_id']}-run{run}"
        if not llm.path(p, a.temperature, tag).exists():
            if a.analyze:
                return dict(case_id=c["case_id"], run=run, bmp=None)
            if a.max_usd and spent() >= a.max_usd:
                raise RuntimeError(f"budget of {a.max_usd} $ reached")
        o = llm(p, a.temperature, tag)
        return dict(case_id=c["case_id"], run=run, bmp=parse_bmp(o), raw=o)

    jobs = [(c, r) for c in todo for r in range(1, (a.runs if c["split"] == "test_temporal" else a.dev_runs) + 1)]
    recs, stop = [], None
    with ThreadPoolExecutor(a.workers) as exe:
        futs = {exe.submit(task, *j): j for j in jobs}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                recs.append(f.result())
            except Exception as e:
                resp = getattr(e, "response", None)
                stop = f"HTTP {resp.status_code}: {resp.text[:300]}" if resp is not None else str(e)
                for x in futs:
                    x.cancel()
                break
            if i % 50 == 0:
                print(f"  {i}/{len(jobs)}; calls {dict(llm.calls)}; spent {spent():.3f} $", flush=True)
    if a.run:
        print(f"calls {dict(llm.calls)}; spent in this session {spent():.3f} $")
    if stop:
        print(f"STOPPED: {stop}. Finished calls are cached: re-run the same command to continue.")
        return
    runs = defaultdict(list)
    for r in recs:
        if r["bmp"] is not None:
            runs[r["case_id"]].append(r["bmp"])
    missing = 0
    for c in todo:
        if runs.get(c["case_id"]):
            preds["ekg"][c["case_id"]] = float(statistics.median(runs[c["case_id"]]))
        else:
            preds["ekg"][c["case_id"]] = dev_median; missing += 1
    if a.run:
        with open(out / "predictions_runs.jsonl", "w", encoding="utf-8") as fh:
            for r in sorted(recs, key=lambda r: (r["case_id"], r["run"])):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    if Path(a.previous).exists():
        for r in csv.DictReader(open(a.previous, encoding="utf-8")):
            for m in ("llm", "rag", "agent_full_nograph", "graph_agent_full"):
                if r.get(m):
                    preds[m][r["case_id"]] = float(r[m])
    for r in csv.DictReader(open(a.baselines, encoding="utf-8")):
        for k, v in r.items():
            if "|" in k and v != "":
                preds[k][r["case_id"]] = float(v)
    with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["case_id", "study_key", "split", "substrate_class", "bmp", "ekg", "ekg_median", "ekg_runs",
                    "records_same_substrate", "effect_pairs"])
        for c in todo:
            k = c["case_id"]
            w.writerow([k, c["study_key"], c["split"], c["substrate_class"], c["bmp"], round(preds["ekg"][k], 1),
                        round(preds["ekg_median"][k], 1), ";".join(str(round(x, 1)) for x in runs.get(k, [])),
                        ctx[k][2]["tier1"], ctx[k][2]["pairs"]])
    keep = {m: preds[m] for m in SHOW if m in preds}
    summary = dict(model=a.model, temperature=a.temperature, runs=a.runs, missing_cases=missing,
                   calls=dict(llm.calls), spent_usd_this_session=round(spent(), 3),
                   test=analyze(test, keep, a.boot, a.seed), dev_sample_exploratory=analyze(dev, keep, a.boot, a.seed))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    for part in ("test", "dev_sample_exploratory"):
        s = summary[part]
        print(f"\n== {part}: {s['n_cases']} cases, {s['n_studies']} studies")
        print(f"{'model':26s} {'MAE':>7s} {'95% CI':>18s} {'RMSE':>7s} {'R2':>6s}")
        for m, r in sorted(s["metrics"].items(), key=lambda x: x[1]["mae"]):
            print(f"{m:26s} {r['mae']:7.1f} {str(r['mae_ci95']):>18s} {r['rmse']:7.1f} {r['r2']:6.2f}")
        print("contrasts of the absolute error, A - B (negative = A better; bootstrap over studies)")
        for k, v in list(s["primary"].items()) + list(s["secondary"].items()):
            if v:
                tag = "exploratory" if part != "test" else ("PRIMARY  " if k in s["primary"] else "secondary")
                print(f"  {tag} {k:34s} {v['diff_mae']:+7.1f} {str(v['ci95']):>18s} p={v['p']:.4f}"
                      + (f" Holm={v['holm']:.4f}" if "holm" in v else ""))
        print("MAE by substrate class (exploratory): " + "; ".join(
            f"{cl} (n={v['n']}): ekg {v.get('ekg', '-')}, class median {v.get('curated|median_class', '-')}, "
            f"llm {v.get('llm', '-')}" for cl, v in s["by_class_mae"].items()))
    print(f"\nmissing cases (no valid run; dev median used): {missing}")
    print(f"written: {out}/predictions.csv, predictions_runs.jsonl, summary.json, ekg_edges.csv")


if __name__ == "__main__":
    main()
