import urllib.request, urllib.parse, json

# 1. Check GSE165045 Pancreas CP GSMs (sorted CD45+ immune vs unsorted whole pancreas?)
u = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE165045&targ=gsm&form=text&view=brief"
txt = urllib.request.urlopen(u, timeout=20).read().decode("utf-8", errors="ignore")
print("=== GSE165045 CHRONIC PANCREATITIS GSM AUDIT ===")
cnt = 0
for l in txt.splitlines():
    if l.startswith(("!Sample_title", "!Sample_source_name_ch1", "!Sample_characteristics_ch1")):
        print(" ", l[:120])
        cnt += 1
        if cnt >= 15: break

# 2. Search GEO for UNSORTED Human Chronic Pancreatitis / Acinar-Ductal Metaplasia OR Human Kidney/Lung/Colon/Pancreas Epithelial scRNA/snRNA!
for tag, q in [
    ("PANCREAS_CP_UNSORTED", '("chronic pancreatitis" OR "acinar-to-ductal") AND ("single-cell" OR "single-nucleus" OR "snRNA-seq" OR "scRNA-seq") AND "Homo sapiens"[Organism]'),
    ("LIVER_MULTI_DONOR_VISIUM", '("Visium" OR "spatial transcriptomics") AND ("cirrhosis" OR "NAFLD" OR "MASH" OR "MASLD" OR "liver fibrosis") AND "Homo sapiens"[Organism]'),
]:
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=gds&term=" + urllib.parse.quote(q) + "&retmax=8&retmode=json"
    ids = json.loads(urllib.request.urlopen(url, timeout=20).read())["esearchresult"]["idlist"]
    print(f"\n=== {tag} ===")
    if ids:
        sm = json.loads(urllib.request.urlopen("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=gds&id=" + ",".join(ids) + "&retmode=json", timeout=20).read())["result"]
        for i in ids:
            d = sm.get(i, {})
            if d.get("entrytype") == "GSE":
                print(f"  {d['accession']:10s} (n={str(d.get('n_samples')):>3s}, {d.get('pdat')}): {d.get('title','')[:100]}")
