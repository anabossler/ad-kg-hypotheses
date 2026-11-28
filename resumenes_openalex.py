import argparse, json, os, sys, time
from pathlib import Path
import requests

QUERIES = [
    '"anaerobic digestion"', '"biochemical methane potential"', '"anaerobic co-digestion"',
    '"biogas production" substrate', '"methane yield" "volatile solids"',
    '"anaerobic digester" inhibition', '"pretreatment" "anaerobic digestion"',
]
API = "https://api.openalex.org/works"

def rebuild(inv):
    if not inv:
        return None
    pos = {}
    for word, idx in inv.items():
        for i in idx:
            pos[i] = word
    return " ".join(pos[i] for i in sorted(pos))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path.home() / "schema-miner/anaerobic-digestion/kg/abstracts_openalex.jsonl"))
    ap.add_argument("--max", type=int, default=20000)
    ap.add_argument("--from-year", type=int, default=1990)
    ap.add_argument("--to-year", type=int, default=2024, help="last year kept (held-out years excluded)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).expanduser(); out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if out.exists():
        for line in out.open():
            try: seen.add(json.loads(line)["id"])
            except (ValueError, KeyError): pass
    mail = os.getenv("OPENALEX_MAILTO")
    s = requests.Session(); kept = len(seen)
    with out.open("a", encoding="utf-8") as fh:
        for q in QUERIES:
            params = {"search": q,
                      "filter": f"type:article,has_abstract:true,from_publication_date:{a.from_year}-01-01,to_publication_date:{a.to_year}-12-31",
                      "per-page": 200, "cursor": "*", "select": "id,doi,title,publication_year,abstract_inverted_index"}
            if mail: params["mailto"] = mail
            r = s.get(API, params={**params, "per-page": 1}, timeout=60); r.raise_for_status()
            print(f"{q}: {r.json()['meta']['count']} works")
            if a.dry_run: continue
            while kept < a.max:
                r = s.get(API, params=params, timeout=60)
                if r.status_code == 429: time.sleep(5); continue
                r.raise_for_status(); d = r.json()
                for w in d["results"]:
                    if w["id"] in seen: continue
                    ab = rebuild(w.get("abstract_inverted_index"))
                    if not ab or len(ab) < 200: continue
                    seen.add(w["id"]); kept += 1
                    fh.write(json.dumps({"id": w["id"].rsplit("/", 1)[-1], "doi": (w.get("doi") or "").replace("https://doi.org/", ""),
                                         "title": w.get("title"), "year": w.get("publication_year"), "abstract": ab,
                                         "source": "openalex", "query": q}, ensure_ascii=False) + "\n")
                    if kept >= a.max: break
                nxt = d["meta"].get("next_cursor")
                if not nxt or not d["results"]: break
                params["cursor"] = nxt; time.sleep(0.15)
            print(f"  kept so far: {kept}")
    print(f"done: {kept} abstracts in {out}")

if __name__ == "__main__":
    sys.exit(main())
