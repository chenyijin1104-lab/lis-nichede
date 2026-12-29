import os, json, urllib.request, urllib.parse, re

OUT = r".\results\stage16_upgrades\upgrade3_spatial_benchmark"
os.makedirs(OUT, exist_ok=True)

# 1. Check GSE250346 (our 45-sample Lung Xenium IPF cohort) supplementary files for molecule-level transcripts.parquet / csv.gz!
for gse in ("GSE250346", "GSE282765", "GSE250345"):
    try:
        u = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=self&form=text&view=quick"
        txt = urllib.request.urlopen(u, timeout=20).read().decode("utf-8", errors="ignore")
        title = re.findall(r"!Series_title = (.*)", txt)
        supps = [os.path.basename(s.strip()) for s in re.findall(r"!Series_supplementary_file = (.*)", txt)]
        samps = re.findall(r"!Series_sample_id = (.*)", txt)
        print(f"[{gse}] (n={len(samps)}) {title[0] if title else ''} | supps={supps[:8]}")
        # Check first 2 GSMs of GSE250346 for transcripts files
        if gse == "GSE250346" and samps:
            for gsm in samps[:3]:
                u2 = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gsm}&targ=self&form=text&view=quick"
                t2 = urllib.request.urlopen(u2, timeout=20).read().decode("utf-8", errors="ignore")
                gsupps = [s.strip() for s in re.findall(r"!Sample_supplementary_file_\d+ = (.*)", t2)]
                gt = re.findall(r"!Sample_title = (.*)", t2)
                print(f"   {gsm} ({gt[0] if gt else ''}): {[os.path.basename(x) for x in gsupps]}")
    except Exception as e:
        print(f"[{gse}] ERR: {e}")

# 2. Search NCBI GEO for human kidney/liver/lung Xenium or CosMx multi-donor datasets with molecule transcripts or cell matrices
queries = {
    "xenium_kidney_liver_fibrosis": '("Xenium"[All Fields]) AND ("kidney"[All Fields] OR "liver"[All Fields] OR "cirrhosis"[All Fields] OR "MASH"[All Fields] OR "fibrosis"[All Fields]) AND "Homo sapiens"[Organism]',
    "cosmx_kidney_liver_fibrosis": '("CosMx"[All Fields]) AND ("kidney"[All Fields] OR "liver"[All Fields] OR "fibrosis"[All Fields] OR "CKD"[All Fields] OR "MASH"[All Fields]) AND "Homo sapiens"[Organism]',
}
for k, q in queries.items():
    u = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urllib.parse.urlencode({"db": "gds", "term": q, "retmax": 20, "retmode": "json"})
    ids = json.loads(urllib.request.urlopen(u, timeout=20).read().decode("utf-8")).get("esearchresult", {}).get("idlist", [])
    print(f"\n=== {k} ({len(ids)} hits) ===")
    if ids:
        u2 = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?" + urllib.parse.urlencode({"db": "gds", "id": ",".join(ids), "retmode": "json"})
        s = json.loads(urllib.request.urlopen(u2, timeout=20).read().decode("utf-8")).get("result", {})
        for i in ids:
            rec = s.get(i, {})
            if rec.get("entrytype") == "GSE":
                print(f"  {rec.get('accession')} (n={rec.get('n_samples')}, supp={rec.get('suppfile')}): {rec.get('title','')[:100]}")
