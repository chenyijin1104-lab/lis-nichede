import json, os, time, urllib.request, urllib.parse

OUT_JSON = r".\manuscript\verified_48_nature_references.json"
OUT_MD = r".\manuscript\verified_48_nature_references.md"

# Curated queries: (cite_key, openalex_query, expected_year_min, expected_first_author_substr)
QUERIES = [
    ("henderson_2020", "Fibrosis from mechanisms to medicines Henderson Rieder Wynn", 2020, "Henderson"),
    ("buechler_2021", "Cross-tissue organization of the fibroblast lineage Buechler", 2021, "Buechler"),
    ("fabre_2023", "Identification of a broadly fibrogenic macrophage subset induced by type 3 inflammation Fabre", 2023, "Fabre"),
    ("zhang_2025", "Cross-tissue multicellular coordination and its rewiring in cancer", 2025, ""),
    ("tabula_sapiens_2022", "The Tabula Sapiens A multiple-organ single-cell transcriptomic atlas of humans", 2022, ""),
    ("dominguez_conde_2022", "Cross-tissue immune cell analysis reveals tissue-specific features in humans", 2022, ""),
    ("gribben_2024", "Acquisition of epithelial plasticity in human chronic liver disease Gribben", 2024, "Gribben"),
    ("argemi_2019", "Defective HNF4alpha-dependent gene expression as a driver of hepatocellular failure in alcoholic hepatitis", 2019, "Argemi"),
    ("ramachandran_2019", "Resolving the fibrotic niche of human liver cirrhosis at single-cell level", 2019, "Ramachandran"),
    ("andrews_2022", "Single-cell single-nucleus and spatial RNA sequencing of the human liver identifies cholangiocyte", 2021, "Andrews"),
    ("andrews_2024", "Single-cell single-nucleus and spatial transcriptomics characterization of the immunological landscape in the healthy and PSC human liver", 2024, "Andrews"),
    ("govaere_2020", "Transcriptomic profiling across the nonalcoholic fatty liver disease spectrum reveals gene signatures for steatohepatitis and fibrosis", 2020, "Govaere"),
    ("lake_2023", "An atlas of healthy and injured cell states and niches in the human kidney", 2023, "Lake"),
    ("wilson_2022", "Multimodal single cell sequencing implicates chromatin accessibility and genetic background in diabetic kidney disease progression", 2022, "Wilson"),
    ("abedini_2024", "Spatially resolved human kidney multi-omics single cell atlas highlights the key role of the fibrotic microenvironment", 2024, "Abedini"),
    ("kirita_2020", "Cell profiling of mouse acute kidney injury reveals conserved cellular responses to injury", 2020, "Kirita"),
    ("woroniecka_2011", "Transcriptome analysis of human diabetic kidney disease Woroniecka", 2011, "Woroniecka"),
    ("habermann_2020", "Single-cell RNA sequencing reveals profibrotic roles of distinct epithelial and mesenchymal lineages in pulmonary fibrosis", 2020, "Habermann"),
    ("adams_2020", "Single-cell RNA-seq reveals ectopic and aberrant lung-resident cell populations in idiopathic pulmonary fibrosis", 2020, "Adams"),
    ("kobayashi_2020", "Persistence of a regeneration-associated transitional alveolar epithelial cell state in pulmonary fibrosis", 2020, "Kobayashi"),
    ("strunz_2020", "Alveolar regeneration through a Krt8+ transitional stem cell state that persists in human lung fibrosis", 2020, "Strunz"),
    ("vannan_2025", "Spatial transcriptomics identifies molecular niche dysregulation associated with distal lung remodeling in pulmonary fibrosis", 2024, "Vannan"),
    ("yang_2013", "Expression of cilium-associated genes defines novel molecular subtypes of idiopathic pulmonary fibrosis", 2013, "Yang"),
    ("prasse_2019", "BAL cell gene expression is indicative of outcome and airway basal cell involvement in idiopathic pulmonary fibrosis", 2019, "Prasse"),
    ("garrido_trigo_2023", "Macrophage and neutrophil heterogeneity at single-cell spatial resolution in human inflammatory bowel disease", 2023, "Garrido"),
    ("smillie_2019", "Intra- and inter-cellular rewiring of the human colon during ulcerative colitis", 2019, "Smillie"),
    ("arijs_2009", "Mucosal gene signatures to predict response to infliximab in patients with ulcerative colitis", 2009, "Arijs"),
    ("arijs_2018", "Effect of vedolizumab induction therapy for patients with ulcerative colitis on colonic mucosal gene expression", 2017, "Arijs"),
    ("chaffin_2022", "Single-nucleus profiling of human dilated and hypertrophic cardiomyopathy", 2022, "Chaffin"),
    ("deng_2021", "Single-cell RNA-seq reveals fibroblast heterogeneity and increased mesenchymal fibroblasts in human keloid", 2021, "Deng"),
    ("zhang_gastric_2019", "Dissecting the single-cell transcriptome network underlying gastric premalignant lesions and early gastric cancer", 2019, "Zhang"),
    ("encode_2020", "Expanded encyclopaedias of DNA elements in the human and mouse genomes", 2020, ""),
    ("jaspar_2024", "JASPAR 2024 20th anniversary of the open-access database of transcription factor binding profiles", 2023, "Rauluseviciute"),
    ("vierbuchen_2017", "AP-1 transcription factors and the BAF complex mediate signal-dependent enhancer selection", 2017, "Vierbuchen"),
    ("martinez_zamudio_2020", "AP-1 imprints a reversible transcriptional programme of senescent cells", 2020, "Mart"),
    ("larsen_2021", "Establishment maintenance and recall of inflammatory memory", 2021, "Larsen"),
    ("avsec_2021", "Effective gene expression prediction from sequence by integrating long-range interactions", 2021, "Avsec"),
    ("avsec_2026", "Advancing regulatory variant effect prediction with AlphaGenome", 2025, "Avsec"),
    ("munger_1999", "The integrin alpha v beta 6 binds and activates latent TGF beta 1 a mechanism for regulating pulmonary inflammation and fibrosis", 1999, "Munger"),
    ("fanjul_1994", "A new class of retinoids with selective inhibition of AP-1 inhibits proliferation", 1994, "Fanjul"),
    ("dvorak_1986", "Tumors wounds that do not heal Similarities between tumor stroma generation and wound healing", 1986, "Dvorak"),
    ("puram_2017", "Single-cell transcriptomic analysis of primary and metastatic tumor ecosystems in head and neck cancer", 2017, "Puram"),
    ("liu_tcga_2018", "An integrated TCGA pan-cancer clinical data resource to drive high-quality survival outcome analytics", 2018, "Liu"),
    ("goldman_xena_2020", "Visualizing and interpreting cancer genomics data via the Xena platform", 2020, "Goldman"),
    ("delong_1988", "Comparing the areas under two or more correlated receiver operating characteristic curves a nonparametric approach", 1988, "DeLong"),
    ("dersimonian_1986", "Meta-analysis in clinical trials DerSimonian Laird", 1986, "DerSimonian"),
    ("benjamini_1995", "Controlling the false discovery rate a practical and powerful approach to multiple testing", 1995, "Benjamini"),
    ("weissgerber_2015", "Beyond bar and line graphs time for a new data presentation paradigm", 2015, "Weissgerber"),
]

def fmt_author(name):
    parts = name.strip().split()
    if len(parts) < 2:
        return name
    surname = parts[-1]
    initials = "".join(p[0].upper() + "." for p in parts[:-1] if p)
    return f"{surname}, {initials}"

def query_openalex(q, ymin, fa_sub):
    url = f"https://api.openalex.org/works?search={urllib.parse.quote(q)}&per-page=5&mailto=research@example.org"
    req = urllib.request.Request(url, headers={"User-Agent": "ScientificManuscriptAudit/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        data = json.loads(r.read().decode("utf-8"))
    for w in data.get("results", []):
        yr = w.get("publication_year") or 0
        if yr < ymin - 1:
            continue
        auths = w.get("authorships", [])
        fa = auths[0]["author"]["display_name"] if auths else ""
        if fa_sub and fa_sub.lower() not in fa.lower() and not any(fa_sub.lower() in a["author"]["display_name"].lower() for a in auths[:3]):
            continue
        doi = w.get("doi") or ""
        src = (w.get("primary_location") or {}).get("source") or {}
        journal = src.get("display_name") or ""
        if not journal:
            for loc in w.get("locations", []):
                s2 = (loc or {}).get("source") or {}
                if s2.get("display_name"):
                    journal = s2["display_name"]; break
        bib = w.get("biblio") or {}
        vol = bib.get("volume") or ""
        fp = bib.get("first_page") or ""
        lp = bib.get("last_page") or ""
        pages = f"{fp}-{lp}" if (fp and lp and fp != lp) else (fp or "")
        names = [fmt_author(a["author"]["display_name"]) for a in auths if a.get("author", {}).get("display_name")]
        if len(names) > 5:
            auth_str = f"{names[0]} et al."
        elif len(names) > 1:
            auth_str = ", ".join(names[:-1]) + " & " + names[-1]
        elif names:
            auth_str = names[0]
        else:
            auth_str = "Consortium"
        title = (w.get("title") or "").strip().rstrip(".")
        pmid = (w.get("ids") or {}).get("pmid") or ""
        return {
            "title": title, "authors": auth_str, "first_author": fa, "journal": journal,
            "volume": vol, "pages": pages, "year": yr, "doi": doi, "pmid": pmid,
            "cited_by_count": w.get("cited_by_count", 0), "openalex_id": w.get("id", ""),
        }
    return None

refs = []
missing = []
for key, q, ymin, fa in QUERIES:
    try:
        res = query_openalex(q, ymin, fa)
        if res:
            res["key"] = key
            refs.append(res)
            print(f"OK [{len(refs):02d}] {key}: {res['authors']} ({res['year']}) {res['journal']} | {res['doi']}", flush=True)
        else:
            missing.append(key)
            print(f"MISS {key}", flush=True)
    except Exception as e:
        missing.append(key)
        print(f"ERR {key}: {e}", flush=True)
    time.sleep(0.12)

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump({"verified": refs, "missing": missing}, f, indent=2, ensure_ascii=False)

lines = ["# Verified References (Nature Style)\n\n## References\n"]
for i, r in enumerate(refs, 1):
    vp = f"**{r['volume']}**, {r['pages']}" if (r["volume"] and r["pages"]) else (f"**{r['volume']}**" if r["volume"] else r["pages"])
    vp_sep = f" {vp}" if vp else ""
    doi_str = f" {r['doi']}" if r["doi"] else ""
    lines.append(f"{i}. {r['authors']} {r['title']}. *{r['journal']}*{vp_sep} ({r['year']}).{doi_str}")
with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print(f"\nTOTAL VERIFIED: {len(refs)}/{len(QUERIES)} | MISSING: {missing}", flush=True)
