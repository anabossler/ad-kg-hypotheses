#!/usr/bin/env python3
"""Human audit 1 (AUDIT_v1.md): claim extraction and database checker of Experiment II, blind to verdict and configuration.

Sample (fixed before the sheet is generated; regenerated identically by --score, so no answer key is ever written):
  pool   = claims with status "checked" and a decided verdict (supported, contradicted, mixed, no_effect) in
           agentes_v5/claims.csv and agentes_llama/claims.csv, except the claims of the hypotheses already read in the
           case studies (Q10 r1, Q06 r2, Q15 r1 of graph_agent_full and agent_full_nograph);
  strata = verdict: supported 35, contradicted 25, mixed 25, no_effect 15 (all of a stratum if it has fewer);
  within a stratum the claims with the lowest sha1("20261201-audit:" + claim key); sheet order shuffled with the seed.
What the auditor sees per claim: the hypothesis text, the extracted claim, which records the checker used (substrate,
class or all substrates) and the evidence per study with the checker's own +/-/0 mark removed. Never the verdict, the
configuration, the question id or the run.
Three answers: Q1 is the claim a faithful reading of the hypothesis (si / parcial / no); Q2 are the data used pertinent to
the claim (si / parcial / no); Q3 the auditor's verdict from the evidence (respaldada / contradicha / mixta / sin_efecto /
no_se_puede).

Usage:
  python3 kg_auditoria.py --dry-run     # pool and strata sizes only; nothing of the claims is shown
  python3 kg_auditoria.py --make        # writes auditoria/hoja_auditoria.xlsx (and .csv)
  python3 kg_auditoria.py --score       # reads the filled sheet, writes auditoria/resultados.json and prints agreement
"""
import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

SEED = "20261201-audit:"
STRATA = {"supported": 35, "contradicted": 25, "mixed": 25, "no_effect": 15}
SEEN = {("Q10", 1), ("Q06", 2), ("Q15", 1)}           # (question, run) read in the case studies
SEEN_CFG = {"graph_agent_full", "agent_full_nograph"}
LEVEL_TEXT = lambda l: ("registros del mismo sustrato" if l == "substrate" else
                        f"registros de la clase {l.split(':', 1)[1]}" if l.startswith("class:") else
                        "registros de todos los sustratos" if l == "all" else l)
Q3_MAP = {"respaldada": "supported", "contradicha": "contradicted", "mixta": "mixed", "sin_efecto": "no_effect",
          "no_se_puede": "cannot_tell"}
COLS = ["audit_id", "hipotesis", "afirmacion_extraida", "datos_usados", "tipo_de_prueba", "evidencia_por_estudio",
        "Q1_extraccion_fiel", "Q2_datos_pertinentes", "Q3_tu_veredicto", "comentario"]
INSTRUCTIONS = [
    "Auditoría 1 (AUDIT_v1.md). Rellena solo las columnas Q1, Q2, Q3 y comentario. No abras claims.csv ni otros resultados mientras auditas.",
    "Cada fila es una afirmación extraída automáticamente de una hipótesis y comprobada contra la base curada.",
    "Q1 extracción fiel: ¿la afirmación (factor, dirección, resultado, sustrato) dice lo que dice la hipótesis? si / parcial / no.",
    "Q2 datos pertinentes: ¿los registros usados (columna datos_usados) sirven para juzgar ESTA afirmación, con su sustrato y condiciones? si / parcial / no.",
    "Q3 tu veredicto, solo con la evidencia mostrada: respaldada (los estudios van mayoritariamente en la dirección de la afirmación), "
    "contradicha (mayoritariamente en contra), mixta (estudios en ambos sentidos sin mayoría clara), sin_efecto (diferencias despreciables, "
    "del orden de ±5 % o correlaciones cercanas a 0), no_se_puede (la evidencia no permite decidir).",
    "En las pruebas de tratamiento cada estudio compara tratado frente a control (valores medios y n). En las de correlación, rho es la "
    "correlación de Spearman dentro del estudio (n registros). Cuenta cada estudio una vez.",
    "Juzga la afirmación tal como está extraída para Q2 y Q3, aunque en Q1 hayas dicho que no es fiel.",
]


def key(c):
    return "|".join(str(c.get(k, "")) for k in ("config", "qid", "run", "h", "factor", "direction", "outcome", "substrate"))


def blind(details):
    s = re.sub(r"(:\s)[+\-0]\s", r"\1", details or "")
    return "\n".join(x.strip() for x in s.split("|") if x.strip())


def load(a):
    hyps = {}
    for d in a.dirs:
        p = Path(d) / "hypotheses.jsonl"
        if p.exists():
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                hyps[(r["qid"], r["config"], int(r["run"]))] = r.get("hypotheses") or []
    claims = []
    for d in a.dirs:
        p = Path(d) / "claims.csv"
        if p.exists():
            claims += list(csv.DictReader(open(p, encoding="utf-8")))
    seen_keys, pool = set(), []
    for c in claims:
        if c["status"] != "checked" or c["verdict"] not in STRATA:
            continue
        if c["config"] in SEEN_CFG and (c["qid"], int(c["run"])) in SEEN:
            continue
        k = key(c)
        if k in seen_keys:                         # the same claim can appear in both files
            continue
        seen_keys.add(k); pool.append(c)
    return hyps, pool


def sample(pool):
    by = defaultdict(list)
    for c in pool:
        by[c["verdict"]].append(c)
    out = []
    for v, n in STRATA.items():
        out += sorted(by[v], key=lambda c: hashlib.sha1((SEED + key(c)).encode()).hexdigest())[:n]
    random.Random(SEED).shuffle(out)
    for i, c in enumerate(out, 1):
        c["audit_id"] = f"A{i:03d}"
    return out, {v: len(by[v]) for v in STRATA}


def row(c, hyps):
    hs = hyps.get((c["qid"], c["config"], int(c["run"])), [])
    try:
        h = hs[int(float(c["h"])) - 1]
        text = (h.get("hypothesis", "") + ("\nRazonamiento: " + h["rationale"] if h.get("rationale") else "")) \
            if isinstance(h, dict) else str(h)
    except (ValueError, IndexError):
        text = "(texto no encontrado)"
    extra = "; ".join(f"{k}: {c[k]}" for k in ("substrate", "magnitude", "conditions") if c.get(k))
    claim = f"{c['factor']} {c['direction']} {c['outcome']}" + (f"  [{extra}]" if extra else "")
    test = {"treatment": "tratamiento frente a control", "correlation": "correlación dentro de cada estudio"}.get(
        c.get("test", ""), c.get("test", ""))
    return dict(audit_id=c["audit_id"], hipotesis=text, afirmacion_extraida=claim, datos_usados=LEVEL_TEXT(c["level"]),
                tipo_de_prueba=test, evidencia_por_estudio=blind(c["details"]), Q1_extraccion_fiel="",
                Q2_datos_pertinentes="", Q3_tu_veredicto="", comentario="")


def write_sheet(rows, out):
    with open(out / "hoja_auditoria.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS); w.writeheader(); w.writerows(rows)
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.worksheet.datavalidation import DataValidation
    except ImportError:
        print("openpyxl not installed: only the CSV was written"); return
    wb = Workbook(); ws = wb.active; ws.title = "auditoria"
    ws.append(COLS)
    for r in rows:
        ws.append([r[c] for c in COLS])
    widths = [9, 60, 40, 22, 20, 60, 14, 14, 16, 30]
    for i, wdt in enumerate(widths):
        ws.column_dimensions[chr(65 + i)].width = wdt
    for row_ in ws.iter_rows():
        for cell in row_:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in ws[1]:
        cell.font = Font(bold=True)
    fill = PatternFill("solid", fgColor="FFF4CC")
    for col in "GHIJ":
        for r in range(2, len(rows) + 2):
            ws[f"{col}{r}"].fill = fill
    for col, opts in (("G", "si,parcial,no"), ("H", "si,parcial,no"),
                      ("I", "respaldada,contradicha,mixta,sin_efecto,no_se_puede")):
        dv = DataValidation(type="list", formula1=f'"{opts}"', allow_blank=True)
        ws.add_data_validation(dv); dv.add(f"{col}2:{col}{len(rows) + 1}")
    ws.freeze_panes = "B2"
    ins = wb.create_sheet("instrucciones", 0)
    for t in INSTRUCTIONS:
        ins.append([t])
    ins.column_dimensions["A"].width = 140
    for row_ in ins.iter_rows():
        row_[0].alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(out / "hoja_auditoria.xlsx")


def read_answers(out):
    x = out / "hoja_auditoria.xlsx"
    if x.exists():
        from openpyxl import load_workbook
        ws = load_workbook(x, read_only=True)["auditoria"]
        it = ws.iter_rows(values_only=True); head = list(next(it))
        return {r[0]: dict(zip(head, r)) for r in it if r and r[0]}
    return {r["audit_id"]: r for r in csv.DictReader(open(out / "hoja_auditoria.csv", encoding="utf-8"))}


def kappa(pairs, cats):
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    pa, pb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(pa[c] * pb[c] for c in cats) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else None


def boot(items, f, n=2000, seed=20261201):
    rng = random.Random(seed); vals = []
    for _ in range(n):
        s = [rng.choice(items) for _ in items]
        v = f(s)
        if v is not None:
            vals.append(v)
    vals.sort()
    return [round(vals[int(0.025 * (len(vals) - 1))], 3), round(vals[int(0.975 * (len(vals) - 1))], 3)] if vals else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="+", default=["agentes_v5", "agentes_llama"])
    ap.add_argument("--out", default="auditoria")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--make", action="store_true")
    g.add_argument("--score", action="store_true")
    a = ap.parse_args()
    hyps, pool = load(a)
    smp, sizes = sample(pool)
    print(f"pool: {len(pool)} checked claims with a decided verdict; per verdict {sizes}; "
          f"sample {len(smp)} ({dict(Counter(c['verdict'] for c in smp))})")
    if a.dry_run:
        return
    out = Path(a.out); out.mkdir(exist_ok=True)
    if a.make:
        if (out / "hoja_auditoria.xlsx").exists() or (out / "hoja_auditoria.csv").exists():
            print(f"{out}/hoja_auditoria.* already exists: not overwritten (it may hold your answers)"); return
        rows = [row(c, hyps) for c in smp]
        write_sheet(rows, out)
        print(f"written: {out}/hoja_auditoria.xlsx (and .csv); {len(rows)} rows. Fill Q1, Q2, Q3; then --score")
        return

    ans = read_answers(out)
    norm = lambda v: str(v or "").strip().lower().replace(" ", "_")
    recs = []
    for c in smp:
        r = ans.get(c["audit_id"], {})
        q1, q2, q3 = norm(r.get("Q1_extraccion_fiel")), norm(r.get("Q2_datos_pertinentes")), norm(r.get("Q3_tu_veredicto"))
        recs.append(dict(id=c["audit_id"], config=c["config"], level=c["level"], checker=c["verdict"], q1=q1, q2=q2,
                         q3=Q3_MAP.get(q3, q3), graph="graph" in c["config"]))
    done = [r for r in recs if r["q3"] in Q3_MAP.values() and r["q1"] in ("si", "parcial", "no")]
    print(f"answered: {len(done)}/{len(recs)}")
    if not done:
        return
    weight = {v: sizes[v] / max(1, sum(1 for r in done if r["checker"] == v)) for v in STRATA}
    decided = [r for r in done if r["q3"] != "cannot_tell"]
    agree = lambda s: sum(r["q3"] == r["checker"] for r in s) / len(s) if s else None
    wagree = lambda s: (sum(weight[r["checker"]] * (r["q3"] == r["checker"]) for r in s) /
                        sum(weight[r["checker"]] for r in s)) if s else None
    cats = list(STRATA)
    res = dict(
        n_answered=len(done), n_decided_by_auditor=len(decided),
        cannot_tell=sum(r["q3"] == "cannot_tell" for r in done),
        verdict_agreement=round(agree(decided), 3), verdict_agreement_ci95=boot(decided, agree),
        verdict_agreement_population_weighted=round(wagree(decided), 3),
        cohen_kappa=round(kappa([(r["checker"], r["q3"]) for r in decided], cats), 3),
        cohen_kappa_ci95=boot(decided, lambda s: kappa([(r["checker"], r["q3"]) for r in s], cats)),
        confusion={f"checker {v}": dict(Counter(r["q3"] for r in done if r["checker"] == v)) for v in STRATA},
        precision_by_checker_verdict={v: (round(agree([r for r in decided if r["checker"] == v]), 3)
                                          if any(r["checker"] == v for r in decided) else None) for v in STRATA},
        extraction_faithful=dict(Counter(r["q1"] for r in done)),
        extraction_faithful_share=round(sum(r["q1"] == "si" for r in done) / len(done), 3),
        extraction_faithful_ci95=boot(done, lambda s: sum(r["q1"] == "si" for r in s) / len(s)),
        data_pertinent=dict(Counter(r["q2"] for r in done)),
        data_pertinent_by_level={lv: dict(Counter(r["q2"] for r in done if (r["level"].split(":")[0]) == lv))
                                 for lv in ("substrate", "class", "all")},
        agreement_when_faithful_and_pertinent=round(agree([r for r in decided if r["q1"] == "si" and r["q2"] == "si"])
                                                    or 0, 3),
        exploratory_by_arm={arm: dict(n=len(s), faithful=round(sum(r["q1"] == "si" for r in s) / len(s), 3) if s else None,
                                      agreement=round(agree([r for r in s if r["q3"] != "cannot_tell"]) or 0, 3))
                            for arm, s in (("with graph", [r for r in done if r["graph"]]),
                                           ("without graph", [r for r in done if not r["graph"]]))})
    (out / "resultados.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    with open(out / "respuestas_con_clave.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0])); w.writeheader(); w.writerows(recs)
    print(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"written: {out}/resultados.json, respuestas_con_clave.csv")


if __name__ == "__main__":
    main()
