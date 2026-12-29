import os
import urllib.request
import re

DST = r"./data_raw\stage6_clinical"
os.makedirs(DST, exist_ok=True)

def dl(url, fname):
    out = os.path.join(DST, fname)
    if os.path.exists(out) and os.path.getsize(out) > 1000:
        print(f"CACHED {fname} ({os.path.getsize(out)/1e6:.2f} MB)", flush=True)
        return
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=90) as r, open(out + ".tmp", "wb") as f:
        while True:
            b = r.read(1024 * 1024)
            if not b: break
            f.write(b)
    os.replace(out + ".tmp", out)
    print(f"DONE   {fname} ({os.path.getsize(out)/1e6:.2f} MB)", flush=True)

# 1. Liver MASH F0-F4 (GSE135251, n=216)
dl("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE135nnn/GSE135251/matrix/GSE135251_series_matrix.txt.gz", "GSE135251_series_matrix.txt.gz")
dl("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE135nnn/GSE135251/suppl/GSE135251_RAW.tar", "GSE135251_RAW.tar")

# 2. Kidney CKD Tubulointerstitial (GSE137570 n=41 RNA-seq + GSE30529 n=22 DKD tubules)
dl("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE137nnn/GSE137570/suppl/GSE137570_Doyle_et_al.Normalized_read_counts.xlsx", "GSE137570_counts.xlsx")
# Find matrix files for GSE137570 & GSE70866 via directory listing
for gse in ["GSE137570", "GSE70866"]:
    pref = gse[:-3] + "nnn"
    idx_u = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{pref}/{gse}/matrix/"
    html = urllib.request.urlopen(idx_u, timeout=20).read().decode("utf-8", errors="ignore")
    for fn in sorted(set(re.findall(r'href="([^"]+_series_matrix\.txt\.gz)"', html))):
        dl(idx_u + fn, fn)

dl("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE30nnn/GSE30529/matrix/GSE30529_series_matrix.txt.gz", "GSE30529_series_matrix.txt.gz")
dl("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE32nnn/GSE32537/matrix/GSE32537_series_matrix.txt.gz", "GSE32537_series_matrix.txt.gz")
print("ALL STAGE 6 CLINICAL COHORT FILES DOWNLOADED.", flush=True)
