import os
import json
import urllib.request
import urllib.parse

OUT = r".\results\stage1_multi_organ_probe.json"

def fetch_json(url, timeout=25):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))

def head_mb(url):
    u = url.replace("ftp://ftp.ncbi.nlm.nih.gov", "https://ftp.ncbi.nlm.nih.gov")
    try:
        req = urllib.request.Request(u, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return round(int(r.headers.get("Content-Length", 0)) / 1e6, 1)
    except Exception as e:
        return -1

# 1. Exact GSE195460 (Kidney Control1-6 + DN1-7) .h5 URLs, sizes, and genome build from GEO + PMC!
print("=== 1. KIDNEY GSE195460 EXACT .h5 FILES & GENOME BUILD ===", flush=True)
u_gse = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE195460&targ=all&form=text&view=quick"
txt = urllib.request.urlopen(u_gse, timeout=30).read().decode("utf-8", errors="replace")
# Extract genome build hints from data_processing lines
proc_lines = [l for l in txt.splitlines() if "hg38" in l.lower() or "grch38" in l.lower() or "hg19" in l.lower() or "grch37" in l.lower() or "genome" in l.lower()]
print("  Genome build hints in GSE195460:")
for pl in sorted(set(proc_lines))[:8]:
    print("   ", pl[:160])

h5_files = []
for l in txt.splitlines():
    if "supplementary_file" in l and ".h5" in l and "fragments" not in l:
        url = l.split("= ", 1)[1].strip()
        fn = url.split("/")[-1]
        if fn not in [x["file"] for x in h5_files]:
            mb = head_mb(url)
            h5_files.append({"file": fn, "mb": mb, "url": url.replace("ftp://", "https://")})
print(f"  Found {len(h5_files)} .h5 files (total={sum(x['mb'] for x in h5_files if x['mb']>0):.1f} MB):")
for x in sorted(h5_files, key=lambda z: z["file"]):
    print(f"    {x['file']:58s} | {x['mb']:6.1f} MB")

# 2. Live GEO search for: (a) Human Lung Fibrosis/IPF snATAC or Multiome, (b) Human Colon/IBD fibrosis snRNA/scRNA, (c) Human Pancreatitis snRNA/scRNA
queries = {
    "LUNG_IPF_SNATAC": 'Homo sapiens[orgn] AND ("pulmonary fibrosis"[tiab] OR IPF[tiab] OR "interstitial lung"[tiab] OR COPD[tiab]) AND ("snATAC"[tiab] OR "scATAC"[tiab] OR "ATAC-seq"[tiab] OR multiome[tiab]) AND gse[etyp]',
    "COLON_IBD_FIBROSIS": 'Homo sapiens[orgn] AND ("ulcerative colitis"[tiab] OR "Crohn"[tiab] OR "inflammatory bowel"[tiab]) AND ("single-cell"[tiab] OR "single-nucleus"[tiab] OR snRNA[tiab]) AND (epithelial[tiab] OR colon[tiab]) AND 2022:2026[pdat] AND gse[etyp]',
    "PANCREAS_CP": 'Homo sapiens[orgn] AND ("chronic pancreatitis"[tiab] OR pancreatitis[tiab]) AND ("single-cell"[tiab] OR "single-nucleus"[tiab] OR snRNA[tiab]) AND gse[etyp]',
}
res_all = {"GSE195460_h5": h5_files, "searches": {}}
for lbl, q in queries.items():
    u = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=gds&retmode=json&retmax=12&term=" + urllib.parse.quote(q)
    ids = fetch_json(u).get("esearchresult", {}).get("idlist", [])
    print(f"\n=== 2. [{lbl}] ({len(ids)} hits) ===", flush=True)
    hits = []
    if ids:
        su = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=gds&retmode=json&id={','.join(ids)}"
        sd = fetch_json(su).get("result", {})
        for gid in ids:
            rec = sd.get(str(gid), {})
            acc = rec.get("accession", "")
            n = rec.get("n_samples", 0)
            if acc.startswith("GSE") and n >= 4:
                # Quick check of series suppl files
                u2 = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ=self&form=text&view=quick"
                t2 = urllib.request.urlopen(u2, timeout=15).read().decode("utf-8", errors="replace")
                supps = [l.split("= ",1)[1].strip().split("/")[-1] for l in t2.splitlines() if l.startswith("!Series_supplementary_file =")]
                row = {"gse": acc, "n": n, "pdat": rec.get("pdat", ""), "title": rec.get("title", "")[:100], "supps": supps[:4]}
                hits.append(row)
                print(f"  {acc} | n={n:3d} | {row['pdat']} | {row['title'][:75]} | {supps[:3]}", flush=True)
    res_all["searches"][lbl] = hits

with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(res_all, fh, indent=2)
print("\nSaved stage1_multi_organ_probe.json", flush=True)
