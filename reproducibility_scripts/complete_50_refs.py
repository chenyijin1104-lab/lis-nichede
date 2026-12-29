import json, os, time, urllib.request, urllib.parse

IN_JSON = r".\manuscript\verified_48_nature_references.json"
OUT_JSON = r".\manuscript\verified_50_nature_references.json"
OUT_MD = r".\manuscript\verified_50_nature_references.md"

with open(IN_JSON, "r", encoding="utf-8") as f:
    existing = json.load(f)["verified"]

# Exact DOIs or broad title queries for the 6 missing + 2 extra cohort anchors (LGRC & GSE227136 / Mantel-Haenszel)
EXTRA = [
    ("henderson_2020", "doi:10.1038/s41586-020-2938-9"),
    ("gribben_2024", "doi:10.1038/s41586-024-07465-2"),
    ("argemi_2019", "doi:10.1038/s41467-019-11004-3"),
    ("woroniecka_2011", "doi:10.2337/db10-1181"),
    ("jaspar_2024", "doi:10.1093/nar/gkad1059"),
    ("dvorak_1986", "doi:10.1056/NEJM198612253152606"),
    ("natri_2024", "search:Cell-type-specific and disease-associated expression quantitative trait loci in the human lung"),
    ("kim_2015_lgrc", "search:Integrative phenotyping framework IPF LGRC microarray GSE47460"),
    ("mantel_1959", "doi:10.1093/jnci/22.4.719"),
]

def fmt_author(name):
    parts = name.strip().split()
    if len(parts) < 2: return name
    surname = parts[-1]
    initials = "".join(p[0].upper() + "." for p in parts[:-1] if p)
    return f"{surname}, {initials}"

def parse_work(w, key):
    auths = w.get("authorships", [])
    fa = auths[0]["author"]["display_name"] if auths else ""
    doi = w.get("doi") or ""
    src = (w.get("primary_location") or {}).get("source") or {}
    journal = src.get("display_name") or ""
    if not journal:
        for loc in w.get("locations", []):
            s2 = (loc or {}).get("source") or {}
            if s2.get("display_name"): journal = s2["display_name"]; break
    bib = w.get("biblio") or {}
    vol, fp, lp = bib.get("volume") or "", bib.get("first_page") or "", bib.get("last_page") or ""
    pages = f"{fp}-{lp}" if (fp and lp and fp != lp) else (fp or "")
    names = [fmt_author(a["author"]["display_name"]) for a in auths if a.get("author", {}).get("display_name")]
    if len(names) > 5: auth_str = f"{names[0]} et al."
    elif len(names) > 1: auth_str = ", ".join(names[:-1]) + " & " + names[-1]
    elif names: auth_str = names[0]
    else: auth_str = "Consortium"
    return {
        "key": key, "title": (w.get("title") or "").strip().rstrip("."),
        "authors": auth_str, "first_author": fa, "journal": journal,
        "volume": vol, "pages": pages, "year": w.get("publication_year") or 0,
        "doi": doi, "pmid": (w.get("ids") or {}).get("pmid") or "",
        "cited_by_count": w.get("cited_by_count", 0), "openalex_id": w.get("id", ""),
    }

added = []
for key, spec in EXTRA:
    try:
        if spec.startswith("doi:"):
            doi_val = spec[4:]
            url = f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(doi_val)}?mailto=research@example.org"
            req = urllib.request.Request(url, headers={"User-Agent": "ScientificManuscriptAudit/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                w = json.loads(r.read().decode("utf-8"))
            rec = parse_work(w, key)
        else:
            q = spec[7:]
            url = f"https://api.openalex.org/works?search={urllib.parse.quote(q)}&per-page=3&mailto=research@example.org"
            req = urllib.request.Request(url, headers={"User-Agent": "ScientificManuscriptAudit/1.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                res = json.loads(r.read().decode("utf-8")).get("results", [])
            rec = parse_work(res[0], key) if res else None
        if rec:
            added.append(rec)
            print(f"ADD {key}: {rec['authors']} ({rec['year']}) {rec['journal']} | {rec['title'][:75]} | {rec['doi']}", flush=True)
    except Exception as e:
        print(f"ERR {key}: {e}", flush=True)
    time.sleep(0.15)

# Also fix DerSimonian 1986 original paper (OpenAlex returned 2015 reprint; replace with original 1986 DOI 10.1016/0197-2456(86)90046-2!)
try:
    url = "https://api.openalex.org/works/https://doi.org/10.1016/0197-2456(86)90046-2?mailto=research@example.org"
    req = urllib.request.Request(url, headers={"User-Agent": "ScientificManuscriptAudit/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        w86 = json.loads(r.read().decode("utf-8"))
    rec86 = parse_work(w86, "dersimonian_1986")
    existing = [rec86 if x["key"] == "dersimonian_1986" else x for x in existing]
    print(f"FIX dersimonian_1986 -> {rec86['authors']} ({rec86['year']}) {rec86['journal']} | {rec86['doi']}", flush=True)
except Exception as e:
    print(f"WARN dersimonian_1986 fix: {e}", flush=True)

# Merge in clean narrative citation order!
all_map = {r["key"]: r for r in existing + added}
# Fix title/journal minor casing glitches (e.g., "Cell stem cell" -> "Cell Stem Cell", "PLoS Biology" -> "PLOS Biology", non-breaking hyphens)
for k, r in all_map.items():
    if r["journal"] == "Cell stem cell": r["journal"] = "Cell Stem Cell"
    r["authors"] = r["authors"].replace("\u2010", "-").replace("\u2013", "-")
    r["title"] = r["title"].replace("\u2010", "-").replace("\u2013", "-")

ORDER = [
    "henderson_2020", "buechler_2021", "fabre_2023", "zhang_2025", "tabula_sapiens_2022", "dominguez_conde_2022",
    "gribben_2024", "argemi_2019", "ramachandran_2019", "andrews_2022", "andrews_2024", "govaere_2020",
    "lake_2023", "wilson_2022", "abedini_2024", "kirita_2020", "woroniecka_2011",
    "habermann_2020", "adams_2020", "kobayashi_2020", "strunz_2020", "natri_2024", "vannan_2025", "yang_2013", "prasse_2019",
    "garrido_trigo_2023", "smillie_2019", "arijs_2009", "arijs_2018",
    "chaffin_2022", "deng_2021", "zhang_gastric_2019",
    "encode_2020", "jaspar_2024", "vierbuchen_2017", "martinez_zamudio_2020", "larsen_2021", "avsec_2021", "avsec_2026",
    "munger_1999", "fanjul_1994",
    "dvorak_1986", "puram_2017", "liu_tcga_2018", "goldman_xena_2020",
    "mantel_1959", "delong_1988", "dersimonian_1986", "benjamini_1995", "weissgerber_2015",
]
final_list = [all_map[k] for k in ORDER if k in all_map]
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(final_list, f, indent=2, ensure_ascii=False)

lines = ["# References\n"]
for i, r in enumerate(final_list, 1):
    vp = f"**{r['volume']}**, {r['pages']}" if (r["volume"] and r["pages"]) else (f"**{r['volume']}**" if r["volume"] else r["pages"])
    vp_sep = f" {vp}" if vp else ""
    doi_str = f" {r['doi']}" if r["doi"] else ""
    lines.append(f"{i}. {r['authors']} {r['title']}. *{r['journal']}*{vp_sep} ({r['year']}).{doi_str}")
with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print(f"\nFINAL ORDERED REFERENCES: {len(final_list)} saved to {OUT_MD}", flush=True)
