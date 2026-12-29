import json, os, time, urllib.request, urllib.parse

IN_JSON = r".\manuscript\verified_50_nature_references.json"
OUT_JSON = r".\manuscript\verified_60_nature_references.json"
OUT_MD = r".\manuscript\verified_60_nature_references.md"
OUT_BIB = r".\manuscript\verified_60_nature_references.bib"

with open(IN_JSON, "r", encoding="utf-8") as f:
    base_refs = json.load(f)

# Key 2023-2026 Near-Miss + Omitted Primary GEO + Anti-avb6 Clinical Trial citations verified strictly via OpenAlex/CrossRef DOI!
NEW_DOIS = [
    ("hamdan_2026", "10.1016/j.jcmgh.2026.101774"),          # Primary paper for GSE282442 Colon IBD organoid ATAC!
    ("reck_2025", "10.1038/s41467-025-59997-4"),             # Human CKD AP-1/HNF4A multiome + AP-1 inhibition!
    ("nagaraja_2026", "10.1038/s41586-026-10258-4"),         # Nature 2026 AP-1 epigenetic memory of colitis -> cancer!
    ("cardoso_2026", "10.1038/s41586-026-10399-6"),          # Nature 2026 fibrotic niche & lung tumor initiation!
    ("cowley_2026", "10.1126/science.adz6830"),              # Science 2026 epidermal AP-1 inflammatory memory!
    ("aggarwal_2024", "10.1126/science.add6371"),            # Science 2024 alveolar epithelial injury / niche!
    ("gavish_2023", "10.1038/s41586-023-06130-4"),           # Nature 2023 3CA pan-cancer meta-programs!
    ("raghu_2022_bg00011", "10.1164/rccm.202108-1961OC"),    # AJRCCM 2022 BG00011 anti-avb6 clinical trial safety!
    ("lancaster_2024_bexo", "10.1164/rccm.202401-0059OC"),   # AJRCCM 2024 INTEGRIS-IPF bexotegrast trial!
    ("muto_2024", "10.1126/sciadv.ado2849"),                 # Sci Adv 2024 renal failed-repair chromatin!
]

def fmt_author(name):
    parts = name.strip().split()
    if len(parts) < 2: return name
    return f"{parts[-1]}, {''.join(p[0].upper() + '.' for p in parts[:-1] if p)}"

def fetch_by_doi(key, doi):
    # Try OpenAlex first, fallback to CrossRef if very recent 2026 paper
    for src_name in ("openalex", "crossref"):
        try:
            if src_name == "openalex":
                url = f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(doi)}?mailto=research@example.org"
                req = urllib.request.Request(url, headers={"User-Agent": "ScientificManuscriptAudit/1.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    w = json.loads(r.read().decode("utf-8"))
                auths = [a["author"]["display_name"] for a in w.get("authorships", []) if a.get("author", {}).get("display_name")]
                src = (w.get("primary_location") or {}).get("source") or {}
                journal = src.get("display_name") or ""
                bib = w.get("biblio") or {}
                vol, fp, lp = bib.get("volume") or "", bib.get("first_page") or "", bib.get("last_page") or ""
                pages = f"{fp}-{lp}" if (fp and lp and fp != lp) else (fp or "")
                yr = w.get("publication_year") or 0
                title = (w.get("title") or "").strip().rstrip(".")
            else:
                url = f"https://api.crossref.org/works/{urllib.parse.quote(doi)}"
                req = urllib.request.Request(url, headers={"User-Agent": "ScientificManuscriptAudit/1.0 (mailto:research@example.org)"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    m = json.loads(r.read().decode("utf-8"))["message"]
                auths = [f"{a.get('given','')} {a.get('family','')}".strip() for a in m.get("author", [])]
                journal = (m.get("container-title") or [""])[0]
                vol = m.get("volume") or ""
                pages = m.get("page") or m.get("article-number") or ""
                dp = (m.get("published-print") or m.get("published-online") or m.get("issued") or {}).get("date-parts", [[0]])[0]
                yr = int(dp[0]) if dp else 0
                title = ((m.get("title") or [""])[0]).strip().rstrip(".")
            if not title: continue
            names = [fmt_author(a) for a in auths]
            if len(names) > 5: auth_str = f"{names[0]} et al."
            elif len(names) > 1: auth_str = ", ".join(names[:-1]) + " & " + names[-1]
            else: auth_str = names[0] if names else "Consortium"
            return {
                "key": key, "title": title.replace("\u2010", "-").replace("\u2013", "-"),
                "authors": auth_str, "all_authors": auths, "first_author": auths[0] if auths else "",
                "journal": journal, "volume": str(vol), "pages": str(pages), "year": int(yr),
                "doi": f"https://doi.org/{doi.lower()}" if not doi.startswith("http") else doi,
            }
        except Exception:
            continue
    return None

# Fix print years on Ref 10 (Andrews 2022), Ref 29 (Arijs 2018), Ref 34 (JASPAR 2024) from official CrossRef print dates
YEAR_FIX = {"andrews_2022": 2022, "arijs_2018": 2018, "jaspar_2024": 2024}
for r in base_refs:
    if r["key"] in YEAR_FIX:
        r["year"] = YEAR_FIX[r["key"]]
    # Clean Dvorak 1986 author string
    if r["key"] == "dvorak_1986":
        r["authors"] = "Dvorak, H.F."

added = []
for key, doi in NEW_DOIS:
    rec = fetch_by_doi(key, doi)
    if rec:
        added.append(rec)
        print(f"OK {key}: {rec['authors']} ({rec['year']}) {rec['journal']} | {rec['title'][:65]} | {rec['doi']}", flush=True)
    else:
        print(f"MISS {key} ({doi})", flush=True)
    time.sleep(0.15)

all_refs = base_refs + added
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(all_refs, f, indent=2, ensure_ascii=False)

lines = ["# References\n"]
for i, r in enumerate(all_refs, 1):
    vp = f"**{r['volume']}**, {r['pages']}" if (r.get("volume") and r.get("pages")) else (f"**{r['volume']}**" if r.get("volume") else r.get("pages", ""))
    vp_sep = f" {vp}" if vp else ""
    doi_str = f" {r['doi']}" if r.get("doi") else ""
    lines.append(f"{i}. {r['authors']} {r['title']}. *{r['journal']}*{vp_sep} ({r['year']}).{doi_str}")
with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
print(f"\nTOTAL VERIFIED REFERENCES: {len(all_refs)} saved to {OUT_MD}", flush=True)
