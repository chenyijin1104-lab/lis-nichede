import urllib.request, urllib.parse, json, time

queries = [
    ("kang_2024_nc", "A pan-cancer single-cell and spatial transcriptomic atlas"),
    ("kang_2024_pubmed", "Kang pan-cancer 104 single-cell spatial Nature Communications 2024"),
    ("nadig_2025", "Transcriptome-wide characterization of genetic perturbations across cell types Nadig"),
    ("nichede_2024", "Niche-DE context-specific differential gene expression spatial"),
    ("cell2location_2022", "Cell2location maps fine-grained cell types in spatial transcriptomics"),
    ("jimenez_2014_escrt", "ESCRT machinery is required for plasma membrane repair Jimenez"),
    ("gse159115_zhang", "Single-cell analyses of renal cell cancers reveal insights into tumor microenvironment cell of origin"),
    ("panobinostat_2014", "Panobinostat plus bortezomib and dexamethasone versus placebo San-Miguel Lancet Oncology"),
    ("belinostat_2015", "Belinostat in patients with relapsed or refractory peripheral T-cell lymphoma O'Connor"),
    ("selinexor_2019", "Oral Selinexor-Dexamethasone for Triple-Class Refractory Multiple Myeloma Chari"),
    ("wdr5_guarnaccia", "WDR5 chromatin MYC Tansey"),
    ("hdac7_di_giorgio", "HDAC7 class IIa histone deacetylase epithelial"),
    ("sc_perturbation_cellgemma", "CellGemma virtual cell perturbation"),
]

print("=== OPENALEX ===")
for k, q in queries:
    try:
        url = f"https://api.openalex.org/works?search={urllib.parse.quote(q)}&per-page=3&mailto=research@example.org"
        req = urllib.request.Request(url, headers={"User-Agent": "SciAudit/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            res = json.loads(r.read().decode("utf-8")).get("results", [])
        print(f"[{k}]")
        for h in res[:2]:
            fa = (h.get("authorships") or [{}])[0].get("author", {}).get("display_name", "")
            src = ((h.get("primary_location") or {}).get("source") or {}).get("display_name", "")
            yr = h.get("publication_year")
            doi = h.get("doi")
            tit = (h.get("title") or "")[:90]
            print(f"  {yr} | {fa} | {src} | {doi} | {tit}")
    except Exception as e:
        print(f"[{k}] ERR: {e}")
    time.sleep(0.12)

# Also query NCBI E-utilities for GSE289496, GSE159115, Nadig 2025, Kang 2024
print("\n=== PUBMED ESEARCH ===")
pm_queries = [
    ("kang_2024", "(Kang[Author]) AND (pan-cancer[Title]) AND (spatial[Title/Abstract]) AND (2024[DP])"),
    ("nadig_2025", "(Nadig[Author]) AND (Perturb-seq[Title/Abstract] OR perturbation[Title]) AND (2024:2026[DP])"),
    ("gse289496", "GSE289496"),
    ("gse159115", "GSE159115"),
    ("nichede", "Niche-DE[Title]"),
]
for k, q in pm_queries:
    try:
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&retmode=json&retmax=3&term={urllib.parse.quote(q)}"
        with urllib.request.urlopen(url, timeout=15) as r:
            ids = json.loads(r.read().decode())["esearchresult"]["idlist"]
        if ids:
            u2 = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&retmode=json&id={','.join(ids)}"
            with urllib.request.urlopen(u2, timeout=15) as r2:
                summ = json.loads(r2.read().decode())["result"]
            print(f"[{k}] PMIDs={ids}")
            for pid in ids:
                rec = summ.get(pid, {})
                doi = next((x["value"] for x in rec.get("articleids", []) if x.get("idtype") == "doi"), "")
                print(f"  PMID={pid} | {rec.get('pubdate','')} | {rec.get('source','')} | DOI={doi} | {rec.get('title','')[:90]}")
        else:
            print(f"[{k}] NO PMID")
    except Exception as e:
        print(f"[{k}] ERR: {e}")
    time.sleep(0.35)
