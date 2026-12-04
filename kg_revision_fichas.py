#!/usr/bin/env python3
"""Review sheet for the 40 short-listed ideas (two lists of 20 from kg_ideas.py): full card text, the preliminary
literature category (Marwitz et al.: A1 already published, A2 obvious or textbook, C open, D uncertain) with the
evidence found by a quick search, and duplicates within and between the lists. Empty columns are left for the
final decision. No model calls.

    python3 kg_revision_fichas.py
Reads ideas/existentes.md and ideas/existentes_novedad.md; writes ideas/revision_fichas.csv.
"""
import csv
import re
from pathlib import Path

# preliminary category, evidence and a keyword that must appear in the card (guards against a different list)
PRE = {
    "media": {
        1: ("A1", "fungal", "https://link.springer.com/article/10.1007/s12010-014-1185-7", ""),
        2: ("C", "bioaugmentation", "https://www.research.unipd.it/retrieve/a49ad2a7-099e-4f7c-b9ec-bff7c717fda1/2024_Agostini-Bucci_RenEnergies.pdf ; https://doaj.org/article/fba40632d4e54c6093f70d85389e2a8c", "closest work: bioaugmentation under ammonia stress; co-digestion shortening the lag"),
        3: ("A1", "alkaline", "https://agris.fao.org/search/en/records/65de4a5a7c7033e84bea7bdf", "likely relative vs absolute content in the database"),
        4: ("A1", "temperature", "https://projects.sare.org/?p=481012", ""),
        5: ("A2", "temperature", "https://link.springer.com/article/10.1007/s10529-017-2418-y", ""),
        6: ("A2", "fungal", "https://mdpi.com/2673-3994/3/4/43 ; https://www.mdpi.com/2311-5637/12/5/217", "variant of a known method; mixed results for methane"),
        7: ("A1", "ammonia", "https://bohrium.dp.tech/paper/arxiv/604b47fe6f90b7f6ca1a9a36", ""),
        8: ("A1", "bioaugmentation", "https://katalog.lib.cas.cz/KNAV/EdsRecord/edsair,edsair.doi.dedup.....7446cb4fbf923fbbd56591307f2fdf4b", ""),
        9: ("A1", "biochar", "https://www.mdpi.com/2311-5637/9/10/884/xml", ""),
        10: ("A1", "thermophilic", "https://link.springer.com/content/pdf/10.1007/s12649-021-01450-w.pdf", "literature disagrees on the direction (candidate D)"),
        11: ("A1", "thermophilic", "", "same idea as 10"),
        12: ("A1", "alkaline", "https://ejournal.undip.ac.id/index.php/ilmulingkungan/article/view/27850/0", ""),
        13: ("A2", "inoculum", "https://eprints.soton.ac.uk/39501", ""),
        14: ("A2", "hydraulic", "https://mdpi-res.com/d_attachment/processes/processes-07-00600/article_deploy/processes-07-00600.pdf", ""),
        15: ("A2", "organic loading", "https://agris.fao.org/search/en/providers/122535/records/65df1c984c5aef494fdfd762", ""),
        16: ("A2", "organic loading", "https://pmc.ncbi.nlm.nih.gov/articles/PMC7369326", ""),
        17: ("A1", "co-digestion", "https://experts.umn.edu/en/publications/evaluation-of-anaerobic-co-digestion-of-dairy-manure-with-food-wa/", ""),
        18: ("A1", "co-digestion", "", "same idea as 17"),
        19: ("A2", "alkaline", "", "same idea as 3"),
        20: ("A2", "hydraulic", "https://pubmed.ncbi.nlm.nih.gov/28595913", ""),
    },
    "novedad": {
        1: ("A1", "biochar", "https://ideas.repec.org/a/eee/energy/v278y2023ipas0360544223012136.html", ""),
        2: ("C", "bioaugmentation", "", "same idea as media 2"),
        3: ("A1", "biochar", "https://www.osti.gov/pages/biblio/1768749-role-redox-active-biochar-distinctive-electrochemical-properties-promote-methane-production-anaerobic-digestion-waste-activated-sludge", ""),
        4: ("A1", "biochar", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9077033/table/Tab7", ""),
        5: ("A1", "biochar", "https://www.mdpi.com/2079-9276/12/10/123", ""),
        6: ("A1", "biochar", "https://pure.au.dk/ws/files/279513429/1_s2.0_S0960852421006696_main.pdf", ""),
        7: ("A1", "thermophilic", "", "same idea as media 10; literature disagrees (candidate D)"),
        8: ("A1", "biochar", "https://www.mdpi.com/2071-1050/18/10/4723/htm", ""),
        9: ("A1", "bioaugmentation", "https://pure.au.dk/ws/files/279513429/1_s2.0_S0960852421006696_main.pdf", ""),
        10: ("A1", "biochar", "https://pmc.ncbi.nlm.nih.gov/articles/PMC9077033/table/Tab7", "Sunyoto et al. 2016"),
        11: ("A1", "inoculum", "https://pmc.ncbi.nlm.nih.gov/articles/PMC6025826", ""),
        12: ("A1", "sludge", "https://pubmed.ncbi.nlm.nih.gov/29988471/", ""),
        13: ("A1", "lipid", "https://ideas.repec.org/a/eee/renene/v201y2022ip2p1-10.html ; https://agris.fao.org/search/en/records/65df995b0f3e94b9e5da5172", "literature points to antagonism, not synergy"),
        14: ("A1", "voltage", "https://www.mdpi.com/1996-1073/14/1/119/html", "closely related method (pulsed electric field)"),
        15: ("A1", "voltage", "https://pesquisa.bvsalud.org/ses/resource/pt/mdl-27710910", ""),
        16: ("A1", "acid", "https://ideas.repec.org/a/eee/energy/v283y2023ics0360544223024775.html", ""),
        17: ("A1", "thermophilic", "", "same idea as novedad 7"),
        18: ("A2", "thermophilic", "", "classic textbook discussion"),
        19: ("A1", "alkaline", "", "same idea as media 3"),
        20: ("A1", "alkaline", "", "same idea as media 3"),
    },
}
FIELDS = {"*Question:*": "question", "**Hypothesis.**": "hypothesis", "**Claim.**": "claim",
          "**Why it could hold.**": "mechanism", "**Why it is worth testing.**": "why",
          "*Judges (mean of 3):*": "judges", "*Evidence in the database:*": "db_evidence"}


def cards(path):
    out, cur = [], None
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        m = re.match(r"## (\d+)\. (\S+) · (\S+) · score (\S+)", line)
        if m:
            cur = dict(n=int(m[1]), qid=m[2], kind=m[3], score=m[4])
            out.append(cur)
            continue
        if cur is None:
            continue
        for tag, f in FIELDS.items():
            if line.startswith(tag):
                cur[f] = line[len(tag):].strip()
    return out


def claim_key(c):
    s = (c.get("claim") or "").lower()
    head = s.split(";")[0]
    sub = re.search(r"substrate: ([^;]+)", s)
    return re.sub(r"[^a-z0-9→]+", " ", head + " | " + (sub[1] if sub else "")).strip()


def main():
    rows, seen = [], {}
    for lst, f in (("media", "ideas/existentes.md"), ("novedad", "ideas/existentes_novedad.md")):
        if not Path(f).exists():
            print(f"missing {f}: run kg_ideas.py existentes (and --rank novelty) first")
            continue
        C = cards(f)
        print(f"{f}: {len(C)} cards")
        for c in C:
            cat, kw, ev, note = PRE[lst].get(c["n"], ("", "", "", ""))
            text = " ".join(str(c.get(k, "")) for k in ("claim", "hypothesis")).lower()
            match = (kw in text) if kw else True
            k = claim_key(c)
            dup = seen.get(k, "")
            seen.setdefault(k, f"{lst} {c['n']}")
            rows.append(dict(list=lst, n=c["n"], qid=c["qid"], type=c["kind"], judges=c.get("judges", ""),
                             preliminary_category=cat if match else "", evidence=ev if match else "",
                             note=note if match else "CHECK: this card is not the one classified (list changed)",
                             exact_duplicate_of=dup, question=c.get("question", ""), hypothesis=c.get("hypothesis", ""),
                             claim=c.get("claim", ""), mechanism=c.get("mechanism", ""), why=c.get("why", ""),
                             db_evidence=c.get("db_evidence", ""), final_category="", final_evidence="", reviewer="",
                             comments=""))
    if not rows:
        return
    mism = sum(1 for r in rows if r["note"].startswith("CHECK"))
    out = Path("ideas/revision_fichas.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    cats = Counter(r["preliminary_category"] for r in rows if not r["exact_duplicate_of"])
    print(f"{len(rows)} cards; exact duplicates {sum(1 for r in rows if r['exact_duplicate_of'])}; "
          f"cards that do not match the classified list: {mism}")
    print(f"preliminary categories (without exact duplicates): {dict(cats)}")
    print(f"written: {out}  (fill final_category, final_evidence, reviewer, comments)")


if __name__ == "__main__":
    main()
