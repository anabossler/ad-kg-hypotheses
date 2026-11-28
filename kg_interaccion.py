#!/usr/bin/env python3
"""Exploratory, post hoc (not in PROTOCOL_v2): does the full architecture change the judges' penalty for the graph?

    interaction = (graph_agent_full - agent_full_nograph) - (graph_agent - agent_nograph)

Same aggregation as kg_juez.py: per hypothesis the mean of the judges (only hypotheses scored by every judge), then
the mean per question and configuration, then paired differences per question. 95 % percentile interval from a
bootstrap over the questions (10,000 resamples, seed 20261128) and a two-sided bootstrap p. No model calls.

    python3 kg_interaccion.py                     # agentes_v5/juez/scores.csv
Writes agentes_v5/juez/interaction.json.
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

CRITERIA = ["specificity", "plausibility", "novelty"]
TERMS = {"graph_full": ("graph_agent_full", "agent_full_nograph"), "graph_v1": ("graph_agent", "agent_nograph"),
         "pipeline_nograph": ("agent_full_nograph", "agent_nograph"), "pipeline_graph": ("graph_agent_full", "graph_agent"),
         "dense": ("dense_rag", "rag")}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default="agentes_v5/juez/scores.csv")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261128)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.scores, encoding="utf-8")))
    judges = sorted({r["judge"] for r in rows})
    items = defaultdict(dict)
    meta = {}
    for r in rows:
        items[r["id"]][r["judge"]] = r
        meta[r["id"]] = (r["qid"], r["config"])
    qm = defaultdict(lambda: defaultdict(list))                 # (config, crit) -> qid -> [item means]
    dropped = 0
    for iid, by_j in items.items():
        if len(by_j) < len(judges):
            dropped += 1
            continue
        q, c = meta[iid]
        for m in CRITERIA:
            vals = [float(by_j[j][m]) for j in judges if by_j[j].get(m, "") != ""]
            if vals:
                qm[(c, m)][q].append(sum(vals) / len(vals))
    Q = {k: {q: sum(v) / len(v) for q, v in d.items()} for k, d in qm.items()}
    print(f"judges {judges}; hypotheses not scored by every judge (left out): {dropped}")
    rng = random.Random(a.seed)
    out = dict(note="exploratory, post hoc; not part of PROTOCOL_v2", judges=judges, boot=a.boot, seed=a.seed,
               left_out=dropped, results={})

    def summarise(per_q):
        qs = sorted(per_q)
        d = [per_q[q] for q in qs]
        est = sum(d) / len(d)
        bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(a.boot))
        lo, hi = bs[int(0.025 * (a.boot - 1))], bs[int(0.975 * (a.boot - 1))]
        p = min(1.0, 2 * min(sum(x <= 0 for x in bs), sum(x >= 0 for x in bs)) / a.boot)
        return dict(diff=round(est, 3), ci95=[round(lo, 3), round(hi, 3)], p=round(p, 4), questions=len(qs))

    for m in CRITERIA:
        res = {}
        diffs = {}
        for name, (x, y) in TERMS.items():
            qx, qy = Q.get((x, m), {}), Q.get((y, m), {})
            qs = set(qx) & set(qy)
            diffs[name] = {q: qx[q] - qy[q] for q in qs}
            res[f"{x} - {y}"] = summarise(diffs[name])
        qs = set(diffs["graph_full"]) & set(diffs["graph_v1"])
        res["interaction: (graph_agent_full - agent_full_nograph) - (graph_agent - agent_nograph)"] = \
            summarise({q: diffs["graph_full"][q] - diffs["graph_v1"][q] for q in qs})
        out["results"][m] = res
        print(f"\n{m}")
        for k, v in res.items():
            print(f"  {k:88s} {v['diff']:+.3f}  [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  p={v['p']:.4f}  q={v['questions']}")
    p = Path(a.scores).parent / "interaction.json"
    json.dump(out, open(p, "w", encoding="utf-8"), indent=1)
    print(f"\nwritten: {p}")


if __name__ == "__main__":
    main()
