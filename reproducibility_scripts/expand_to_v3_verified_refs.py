import json, os, time, urllib.request, urllib.parse

IN_JSON = r".\manuscript\verified_60_nature_references.json"
OUT_JSON = r".\manuscript\verified_v3_nature_references.json"
OUT_MD = r".\manuscript\verified_v3_nature_references.md"
OUT_BIB = r".\manuscript\verified_v3_nature_references.bib"

with open(IN_JSON, "r", encoding="utf-8") as f:
    base_refs = json.load(f)

# Lookup exact DOI for Kang 2024 ("Systematic dissection of tumor-normal single-cell ecosystems across a thousand tumors of 30 cancer types")
kang_doi = None
try:
    q = urllib.parse.quote("Systematic dissection of tumor-normal single-cell ecosystems across a thousand tumors of 30 cancer types")
    req = urllib.request.Request(f"https://api.openalex.org/works?search={q}&per-page=3&mailto=research@example.org", headers={"User-Agent": "SciAudit/1.0"})
    with urllib.request.urlopen(req, timeout=15) as r:
        for h in json.loads(r.read().decode()).get("results", []):
            if "thousand tumors" in (h.get("title") or "").lower() and h.get("doi"):
                kang_doi = h["doi"].replace("https://doi.org/", "")
                print("Resolved Kang 2024 DOI:", kang_doi)
                break
except Exception as e:
    print("Kang lookup err:", e)

NEW_DOIS = [
    ("replogle_2022", "10.1016/j.cell.2022.05.013"),
    ("nadig_2025", "10.1038/s41588-025-02169-3"),
    ("tahoe100m_2026", "10.1016/j.cell.2026.08.035"),
    ("cellgemma_2026", "10.64898/2026.12.02.770332"),
    ("parse10m_2025", "10.64898/2025.12.12.693897"),
    ("kang_2024", kang_doi or "10.1038/s41467-024-50082-0"),
    ("pelka_2021_coad", "10.1016/j.cell.2021.08.003"),
    ("wu_2021_brca", "10.1038/s41588-021-00911-1"),
    ("kim_2020_luad", "10.1038/s41467-020-16164-1"),
    ("steele_2020_paad", "10.1038/s43018-020-00121-4"),
    ("lu_2022_lihc", "10.1038/s41467-022-32283-3"),
    ("zhang_2021_rcc", "10.1073/pnas.2103240118"),
    ("nichede_2024", "10.1186/s13059-023-03159-6"),
    ("cell2location_2022", "10.1038/s41587-021-01139-4"),
    ("lee_2026_crohn", "10.1038/s12276-026-01763-7"),
    ("jimenez_2014_escrt", "10.1126/science.1247136"),
    ("guarnaccia_2018_wdr5", "10.3390/jcm7020021"),
    ("di_giorgio_2016_hdac", "10.2217/epi.15.106"),
    ("san_miguel_2014_pano", "10.1016/s1470-2045(14)70440-1"),
    ("sun_2022_tucidinostat", "10.3389/fphar.2022.932914"),
    ("chari_2019_selinexor", "10.1056/nejmoa1903455"),
    ("sands_2024_tl1a", "10.1056/nejmoa2314076"),
]

def fmt_author(name):
    parts = name.strip().split()
    if len(parts) < 2: return name
    return f"{parts[-1]}, {''.join(p[0].upper() + '.' for p in parts[:-1] if p)}"

def fetch_by_doi(key, doi):
    for src_name in ("crossref", "openalex"):
        try:
            if src_name == "crossref":
                url = f"https://api.crossref.org/works/{urllib.parse.quote(doi)}"
                req = urllib.request.Request(url, headers={"User-Agent": "ScientificManuscriptAudit/1.0 (mailto:research@example.org)"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    m = json.loads(r.read().decode("utf-8"))["message"]
                auths = [f"{a.get('given','')} {a.get('family','')}".strip() for a in m.get("author", [])]
                journal = (m.get("container-title") or [""])[0]
                if not journal and m.get("institution"):
                    journal = m["institution"][0].get("name", "Preprint")
                vol = m.get("volume") or ""
                pages = m.get("page") or m.get("article-number") or ""
                dp = (m.get("published-print") or m.get("published-online") or m.get("posted") or m.get("issued") or {}).get("date-parts", [[0]])[0]
                yr = int(dp[0]) if dp else 0
                title = ((m.get("title") or [""])[0]).strip().rstrip(".")
            else:
                url = f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(doi)}?mailto=research@example.org"
                req = urllib.request.Request(url, headers={"User-Agent": "ScientificManuscriptAudit/1.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    w = json.loads(r.read().decode("utf-8"))
                auths = [a["author"]["display_name"] for a in w.get("authorships", []) if a.get("author", {}).get("display_name")]
                src = (w.get("primary_location") or {}).get("source") or {}
                journal = src.get("display_name") or "Preprint"
                bib = w.get("biblio") or {}
                vol, fp, lp = bib.get("volume") or "", bib.get("first_page") or "", bib.get("last_page") or ""
                pages = f"{fp}-{lp}" if (fp and lp and fp != lp) else (fp or "")
                yr = w.get("publication_year") or 0
                title = (w.get("title") or "").strip().rstrip(".")
            if not title or not auths: continue
            names = [fmt_author(a) for a in auths]
            if len(names) > 5: auth_str = f"{names[0]} et al."
            elif len(names) > 1: auth_str = ", ".join(names[:-1]) + " & " + names[-1]
            else: auth_str = names[0]
            clean_title = title.replace("\u2010", "-").replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'")
            clean_journal = journal.replace(" (Cold Spring Harbor Laboratory)", "")
            return {
                "key": key, "title": clean_title, "authors": auth_str, "all_authors": auths,
                "first_author": auths[0], "journal": clean_journal, "volume": str(vol),
                "pages": str(pages), "year": int(yr), "doi": f"https://doi.org/{doi.lower()}"
            }
        except Exception:
            continue
    return None

added = []
for key, doi in NEW_DOIS:
    rec = fetch_by_doi(key, doi)
    if rec:
        added.append(rec)
        print(f"OK {key:22s}: {rec['authors']} ({rec['year']}) {rec['journal']} | {rec['title'][:60]} | {rec['doi']}", flush=True)
    else:
        print(f"MISS {key} ({doi})", flush=True)
    time.sleep(0.12)

all_refs = base_refs + added
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(all_refs, f, indent=2, ensure_ascii=False)

lines = ["# References\n"]
bib_lines = []
for i, r in enumerate(all_refs, 1):
    vp = f"**{r['volume']}**, {r['pages']}" if (r.get("volume") and r.get("pages")) else (f"**{r['volume']}**" if r.get("volume") else r.get("pages", ""))
    vp_sep = f" {vp}" if vp else ""
    doi_str = f" {r['doi']}" if r.get("doi") else ""
    lines.append(f"{i}. {r['authors']} {r['title']}. *{r['journal']}*{vp_sep} ({r['year']}).{doi_str}")
    bib_lines.append(f"@article{{{r['key']},\n  author={{{' and '.join(r.get('all_authors', [r['authors']])[:5])}}},\n  title={{{r['title']}}},\n  journal={{{r['journal']}}},\n  year={{{r['year']}}},\n  doi={{{r.get('doi','').replace('https://doi.org/','')}}}\n}}\n")

with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
with open(OUT_BIB, "w", encoding="utf-8") as f:
    f.write("\n".join(bib_lines))
print(f"\nTOTAL VERIFIED V3 REFERENCES: {len(all_refs)} -> {OUT_MD}")
