import json, time, urllib.request, urllib.parse

IN_JSON = r".\manuscript\verified_v3_nature_references.json"
OUT_POOL = r".\manuscript\verified_v31_ref_pool.json"

with open(IN_JSON, encoding="utf-8") as f:
    pool = {r["key"]: r for r in json.load(f)}

# Remove misattributed Aggarwal 2024 kidney ref & dropped PBMC Parse-10M ref
for drop_k in ("aggarwal_2024", "parse10m_2025"):
    pool.pop(drop_k, None)

EXTRA_DOIS = [
    ("proseg_2025", "10.1038/s41592-025-02697-0"),
    ("resolvi_2026", "10.1038/s41592-026-03212-9"),
    ("ovrlpy_2026", "10.1038/s41587-026-03004-8"),
    ("mitchel_2026", "10.1038/s41588-025-02497-4"),
    ("youssef_2024", "10.1038/s43018-024-00839-5"),
    ("lahm_2007_hdac", "10.1073/pnas.0706487104"),
    ("bradner_2010_hdac", "10.1038/nchembio.313"),
    ("panther_ipf_2012", "10.1056/nejmoa1113354"),
]

def fmt_author(name):
    parts = name.strip().split()
    if len(parts) < 2: return name
    return f"{parts[-1]}, {''.join(p[0].upper() + '.' for p in parts[:-1] if p)}"

for key, doi in EXTRA_DOIS:
    for src in ("crossref", "openalex"):
        try:
            if src == "crossref":
                req = urllib.request.Request(f"https://api.crossref.org/works/{urllib.parse.quote(doi)}", headers={"User-Agent": "SciAudit/1.0 (mailto:research@example.org)"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    m = json.loads(r.read().decode("utf-8"))["message"]
                auths = [f"{a.get('given','')} {a.get('family','')}".strip() for a in m.get("author", []) if a.get("family")]
                if not auths and m.get("author"):
                    auths = [a.get("name", "Consortium") for a in m["author"] if a.get("name")]
                jr = (m.get("container-title") or [""])[0]
                vol, pg = m.get("volume") or "", m.get("page") or m.get("article-number") or ""
                dp = (m.get("published-print") or m.get("published-online") or m.get("issued") or {}).get("date-parts", [[0]])[0]
                yr = int(dp[0]) if dp else 0
                tit = ((m.get("title") or [""])[0]).strip().rstrip(".")
            else:
                req = urllib.request.Request(f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(doi)}?mailto=research@example.org", headers={"User-Agent": "SciAudit/1.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    w = json.loads(r.read().decode("utf-8"))
                auths = [a["author"]["display_name"] for a in w.get("authorships", []) if a.get("author", {}).get("display_name")]
                jr = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
                bib = w.get("biblio") or {}
                vol = bib.get("volume") or ""
                fp, lp = bib.get("first_page") or "", bib.get("last_page") or ""
                pg = f"{fp}-{lp}" if (fp and lp and fp != lp) else (fp or "")
                yr = int(w.get("publication_year") or 0)
                tit = (w.get("title") or "").strip().rstrip(".")
            if not tit or not auths: continue
            names = [fmt_author(a) for a in auths]
            astr = f"{names[0]} et al." if len(names) > 5 else (", ".join(names[:-1]) + " & " + names[-1] if len(names) > 1 else names[0])
            if key == "panther_ipf_2012": astr = "Idiopathic Pulmonary Fibrosis Clinical Research Network"
            pool[key] = {
                "key": key, "title": tit.replace("\u2010", "-").replace("\u2013", "-").replace("\u2014", "-"),
                "authors": astr, "all_authors": auths, "first_author": auths[0], "journal": jr,
                "volume": str(vol), "pages": str(pg), "year": yr, "doi": f"https://doi.org/{doi.lower()}"
            }
            print(f"OK {key:18s}: {astr} ({yr}) {jr} | {tit[:55]}")
            break
        except Exception:
            continue
    time.sleep(0.12)

with open(OUT_POOL, "w", encoding="utf-8") as f:
    json.dump(pool, f, indent=2, ensure_ascii=False)
print(f"Total v3.1 verified pool size: {len(pool)} -> {OUT_POOL}")
