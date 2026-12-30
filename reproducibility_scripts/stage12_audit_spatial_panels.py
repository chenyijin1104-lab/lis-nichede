import os, re, gzip, json, urllib.request

OUT = r"./data_raw\stage12_nature_upgrade_pilot\spatial_audit"
os.makedirs(OUT, exist_ok=True)
BASE_RES = r".\results"
import pandas as pd
u4_up = set(pd.read_csv(os.path.join(BASE_RES, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index)
u4_dn = set(pd.read_csv(os.path.join(BASE_RES, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index)
CORE_MARKERS = {"CTHRC1", "POSTN", "COL1A1", "FAP", "ACTA2", "SPP1", "TREM2", "CD68", "EPCAM", "KRT7", "KRT17", "ITGB6", "ITGAV", "SOX4", "GDF15", "MMP7", "LAMC2", "ANXA1", "ANXA2", "SERPINE1", "HNF4A", "ALB", "LRP2", "SLC34A1", "VCAM1", "HAVCR1"}

def fetch(url, dest=None):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        data = r.read()
    if dest:
        with open(dest, "wb") as f: f.write(data)
    return data

# 1. GSE310392 (Liver 43 Xenium): download filelist.txt + 100g gene list + check individual GSM suppls!
print("=== 1. GSE310392 (LIVER XENIUM) ===", flush=True)
fl310 = fetch("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE310nnn/GSE310392/suppl/filelist.txt", os.path.join(OUT, "GSE310392_filelist.txt")).decode("utf-8", errors="ignore")
print("GSE310392 filelist.txt:\n", fl310[:1200])
gl310 = gzip.decompress(fetch("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE310nnn/GSE310392/suppl/GSE310392_Q6VTXC_mMulti_100g_gene_list.csv.gz", os.path.join(OUT, "GSE310392_100g.csv.gz"))).decode("utf-8", errors="ignore")
print("GSE310392 100g gene list head:\n", gl310[:800])
toks310 = set(re.findall(r"\b[A-Z][A-Z0-9\-]{1,15}\b", gl310.upper()))
print("  Overlap 100g with 58-UP:", sorted(toks310 & u4_up), "| 16-DN:", sorted(toks310 & u4_dn), "| Core:", sorted(toks310 & CORE_MARKERS))
# Also check SOFT family header for exact assay/panel description & sample count
soft310 = gzip.decompress(fetch("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE310nnn/GSE310392/matrix/GSE310392_series_matrix.txt.gz", os.path.join(OUT, "GSE310392_matrix.txt.gz"))).decode("utf-8", errors="ignore")
for line in soft310.splitlines():
    if any(line.startswith(k) for k in ["!Series_title", "!Series_overall_design", "!Sample_title", "!Sample_supplementary_file"]):
        print(" ", line[:240])
        if line.startswith("!Sample_title"):
            titles = line.split("\t")[1:]
            print(f"   -> Total GSMs in matrix: {len(titles)} | first 8: {titles[:8]}")

# 2. GSE289496 (Colon Crohn Xenium): filelist.txt + matrix
print("\n=== 2. GSE289496 (COLON CROHN XENIUM) ===", flush=True)
fl289 = fetch("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE289nnn/GSE289496/suppl/filelist.txt", os.path.join(OUT, "GSE289496_filelist.txt")).decode("utf-8", errors="ignore")
fl289_lines = fl289.splitlines()
print(f"GSE289496 filelist lines: {len(fl289_lines)}")
for l in fl289_lines[:15]: print(" ", l)
xen_lines = [l for l in fl289_lines if "xen" in l.lower() or "cosmx" in l.lower() or "spatial" in l.lower() or "h5" in l.lower() or "gene" in l.lower()]
print(f"  Spatial/Xenium-matching lines ({len(xen_lines)}):")
for l in xen_lines[:12]: print("  *", l)

# 3. GSE211785 (Kidney CosMx/Spatial): list ALL 25 suppl files!
print("\n=== 3. GSE211785 (KIDNEY COSMX + MULTIOME — ALL 25 SUPPL FILES) ===", flush=True)
html211 = fetch("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE211nnn/GSE211785/suppl/").decode("utf-8", errors="ignore")
files211 = re.findall(r'href="([^"?/][^"]+)"[^>]*>[^<]+</a>\s+\S+\s+\S+\s+(\S+)', html211)
for fn, sz in files211:
    print(f"  {sz:>7s}  {fn}")

# 4. Also check GSE202186 (Immune Dictionary) filelist & map xlsx
print("\n=== 4. GSE202186 (IMMUNE DICTIONARY) ===", flush=True)
fl202 = fetch("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE202nnn/GSE202186/suppl/filelist.txt", os.path.join(OUT, "GSE202186_filelist.txt")).decode("utf-8", errors="ignore")
print(f"GSE202186 filelist lines: {len(fl202.splitlines())}")
for l in fl202.splitlines()[:10]: print(" ", l)
