import urllib.request, urllib.parse, json, gzip
from collections import Counter

# 1. Inspect GSE214695 Colon IBD cell_annotation.csv.gz
u = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE214nnn/GSE214695/suppl/GSE214695_cell_annotation.csv.gz"
raw = urllib.request.urlopen(u, timeout=25).read()
lines = gzip.decompress(raw).decode("utf-8", errors="ignore").splitlines()
print(f"=== GSE214695 Colon IBD Annotations: {len(lines)-1:,} cells ===")
print("Header:", lines[0])
for l in lines[1:4]:
    print(" ", l)
cols = lines[0].replace('"', "").split(",")
c_sample, c_ct = Counter(), Counter()
for l in lines[1:]:
    p = l.replace('"', "").split(",")
    if len(p) >= 3:
        c_sample[p[1]] += 1
        c_ct[p[-1]] += 1
print("Samples:", dict(c_sample.most_common(25)))
print("Top 25 Cell Types:", dict(c_ct.most_common(25)))

# 2. Probe Lung IPF Spatial + Clinical Fibrosis Biomarker/Progression cohorts
for name, q in [
    ("LUNG_IPF_SPATIAL", '("idiopathic pulmonary fibrosis" OR "pulmonary fibrosis") AND ("Visium" OR "Xenium" OR "spatial transcriptomics") AND "Homo sapiens"[Organism]'),
    ("LIVER_MASH_BIOPSY_STAGE", '("NAFLD" OR "NASH" OR "MASLD" OR "MASH") AND "fibrosis" AND "liver biopsy" AND "Homo sapiens"[Organism] AND ("Expression profiling by high throughput sequencing"[DataSet Type])'),
    ("KIDNEY_CKD_PROGRESSION", '("diabetic kidney" OR "chronic kidney disease") AND ("eGFR" OR "fibrosis") AND ("tubulointerstitial" OR "kidney biopsy") AND "Homo sapiens"[Organism]'),
]:
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=gds&term=" + urllib.parse.quote(q) + "&retmax=8&retmode=json"
    ids = json.loads(urllib.request.urlopen(url, timeout=20).read())["esearchresult"]["idlist"]
    print(f"\n=== {name} ===")
    if ids:
        sm = json.loads(urllib.request.urlopen("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=gds&id=" + ",".join(ids) + "&retmode=json", timeout=20).read())["result"]
        for i in ids:
            d = sm[i]
            if d.get("entrytype") == "GSE":
                print(f"  {d['accession']} (n={d.get('n_samples')}, {d.get('pdat')}): {d.get('title','')[:105]}")
