import urllib.request, urllib.parse, json

QUERIES = {
    "GASTRIC_METAPLASIA_SCRNA": '("gastric" AND "intestinal metaplasia") AND ("scRNA-seq" OR "single-cell RNA") AND "Homo sapiens"[Organism]',
    "BARRETT_ESOPH_SCRNA": '("Barrett" AND "esophagus") AND ("scRNA-seq" OR "single-cell RNA") AND "Homo sapiens"[Organism]',
    "BAF_SMARCA4_KO_EPI": '("SMARCA4" OR "BRG1" OR "ARID1A" OR "BRM014") AND ("knockout" OR "degradation" OR "inhibition") AND ("ATAC" OR "RNA-seq") AND ("A549" OR "HepG2" OR "epithelial" OR "organoid") AND "Homo sapiens"[Organism]',
    "FOSL1_JUN_KO_RNA": '("FOSL1" OR "FRA1" OR "c-JUN") AND ("knockout" OR "knockdown" OR "CRISPR" OR "shRNA") AND ("RNA-seq") AND "Homo sapiens"[Organism]',
    "LUNG_IPF_XENIUM_SPATIAL": '("Xenium" OR "CosMx") AND ("IPF" OR "pulmonary fibrosis") AND "Homo sapiens"[Organism]',
}

for tag, q in QUERIES.items():
    u = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=gds&term=" + urllib.parse.quote(q) + "&retmax=8&retmode=json"
    ids = json.loads(urllib.request.urlopen(u, timeout=20).read())["esearchresult"]["idlist"]
    print(f"\n=== {tag} (hits={len(ids)}) ===", flush=True)
    if ids:
        sm = json.loads(urllib.request.urlopen("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=gds&id=" + ",".join(ids) + "&retmode=json", timeout=20).read())["result"]
        for i in ids:
            d = sm.get(i, {})
            if d.get("entrytype") == "GSE":
                print(f"  {d['accession']:10s} (n={str(d.get('n_samples')):>3s}, {d.get('pdat')}): {d.get('title','')[:100]}", flush=True)
