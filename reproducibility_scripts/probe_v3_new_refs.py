import json, os, urllib.request, urllib.parse, time

with open(r".\manuscript\verified_60_nature_references.json", encoding="utf-8") as f:
    refs60 = json.load(f)

print(f"Existing refs: {len(refs60)}")
existing_dois = {r.get("doi", "").lower() for r in refs60}
for i, r in enumerate(refs60, 1):
    print(f"{i:2d}. {r['key']:24s} | {r['year']} | {r['doi']}")

# Search OpenAlex for new Stage 12-14 primary references
QUERIES = [
    ("kang_2024_pancan", "Pan-cancer single-cell and spatial transcriptomics atlas Kang 2024"),
    ("kang_2024_alt", "pan-cancer single-cell RNA-seq spatial transcriptomics 104 datasets"),
    ("replogle_2022", "Mapping information-rich genotype-phenotype landscapes with genome-scale Perturb-seq"),
    ("nadig_2025", "Transcriptome-wide characterization of genetic perturbations across human cell types"),
    ("tahoe_100m_2025", "Tahoe-100M single-cell perturbation atlas"),
    ("pelka_2021_coad", "Spatially organized multicellular immune hubs in human colorectal cancer"),
    ("wu_2021_brca", "A single-cell and spatially resolved atlas of human breast cancers"),
    ("kim_2020_luad", "Single-cell RNA sequencing demonstrates the molecular and cellular reprogramming of metastatic lung adenocarcinoma"),
    ("steele_2020_paad", "Multimodal mapping of the tumor and peripheral blood immune landscape in human pancreatic cancer"),
    ("lu_2022_lihc", "A single-cell atlas of the multicellular ecosystem of primary and metastatic hepatocellular carcinoma"),
    ("parse_10m_2025", "Cytokine-induced immune states across human donors single-cell 10 million"),
    ("sands_2024_tl1a", "Tulisokibart Anti-TL1A Monoclonal Antibody Ulcerative Colitis"),
    ("abedini_2024_kidney", "Spatially resolved human kidney multi-omics single cell atlas highlights the key role of the fibrotic microenvironment"),
    ("miao_2024_escrt", "ESCRT plasma membrane repair epithelial"),
    ("wang_2024_hdac7", "HDAC7 fibrosis epithelial myofibroblast"),
    ("panobinostat_fda", "Panobinostat histone deacetylase inhibitor multiple myeloma"),
    ("tucidinostat_class1", "Chidamide tucidinostat selective histone deacetylase inhibitor"),
    ("xpo1_selinexor", "XPO1 nuclear export selinexor cancer"),
    ("gse289496_crohn", "Spatial transcriptomics Crohn disease Xenium intestine epithelial"),
    ("shi_2025_nature", "PMC12240829"),
    ("wu_2024_hdac7_lung", "HDAC7 pulmonary fibrosis epithelial"),
    ("parse_cytokine_oelen", "Parse Biosciences 10M cytokine PBMC"),
]

print("\n=== OPENALEX SEARCH FOR NEW V3 REFS ===")
for key, q in QUERIES:
    try:
        url = f"https://api.openalex.org/works?search={urllib.parse.quote(q)}&per-page=3&mailto=research@example.org"
        req = urllib.request.Request(url, headers={"User-Agent": "ScientificManuscriptAudit/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode("utf-8"))
        hits = data.get("results", [])
        print(f"\n[{key}] query={q}")
        for h in hits[:2]:
            doi = h.get("doi") or ""
            yr = h.get("publication_year")
            src = ((h.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
            fa = (h.get("authorships") or [{}])[0].get("author", {}).get("display_name", "")
            title = (h.get("title") or "")[:95]
            dup = " [ALREADY IN 60]" if doi.lower() in existing_dois else ""
            print(f"   {yr} | {fa} | {src} | {doi}{dup} | {title}")
    except Exception as e:
        print(f"[{key}] ERR: {e}")
    time.sleep(0.12)
