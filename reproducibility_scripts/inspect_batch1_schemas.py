import os, gzip, tarfile
import pandas as pd

D = r"./data_raw\nature_expansion_s7_10"

def show_matrix_meta(rel):
    p = os.path.join(D, rel)
    if not os.path.exists(p): return
    print(f"\n--- META {rel} ---")
    with gzip.open(p, "rt", errors="ignore") as f:
        for l in f:
            if l.startswith(("!Sample_title", "!Sample_characteristics_ch1", "!Sample_source_name_ch1", "!Sample_platform_id")):
                print(" ", l[:155].strip())
            elif l.startswith("!series_matrix_table_begin"):
                break

# 1. Perturbations
for fn in ["perturb/GSE347695_FPKMs_allSamples.csv.gz", "perturb/GSE243763_SuppTable2_RNA.csv.gz", "perturb/GSE243753_SuppTable3_ATAC.csv.gz", "perturb/GSE351288_A549_counts.tsv.gz"]:
    p = os.path.join(D, fn)
    if os.path.exists(p):
        sep = "\t" if fn.endswith(".tsv.gz") else ","
        df = pd.read_csv(p, sep=sep, nrows=3)
        print(f"\n=== FILE {fn} | cols({len(df.columns)})={list(df.columns[:12])} ===")
        print(df.iloc[:2, :6].to_string())

p267 = os.path.join(D, "perturb/GSE267599_RAW.tar")
if os.path.exists(p267):
    with tarfile.open(p267) as tf:
        ns = tf.getnames()
        print(f"\n=== GSE267599_RAW.tar (n={len(ns)}) sample={ns[:4]} ===")
        raw = gzip.decompress(tf.extractfile(ns[0]).read()).decode("utf-8", errors="ignore").splitlines()[:3]
        print(" ", raw)

# 2. Organ #3 Colon IBD Epithelial ATAC + RNA
p282 = os.path.join(D, "organ3_colon_atac/GSE282442_RAW.tar")
if os.path.exists(p282):
    with tarfile.open(p282) as tf:
        ns = tf.getnames()
        print(f"\n=== GSE282442_RAW.tar (n={len(ns)}) sample={ns[:5]} ===")
        raw = gzip.decompress(tf.extractfile(ns[0]).read()).decode("utf-8", errors="ignore").splitlines()[:3]
        print(" ", raw)
p284 = os.path.join(D, "organ3_colon_atac/GSE282444_gene_counts.txt.gz")
if os.path.exists(p284):
    df = pd.read_csv(p284, sep="\t", nrows=3)
    print(f"\n=== GSE282444 RNA | cols({len(df.columns)})={list(df.columns[:10])} ===")

# 3. Multi-donor Liver Spatial GSE287826
p287 = os.path.join(D, "spatial_ext/GSE287826_Liver_WTA.xlsx")
if os.path.exists(p287):
    xl = pd.ExcelFile(p287)
    print(f"\n=== GSE287826 Liver WTA Excel | sheets={xl.sheet_names} ===")
    for sh in xl.sheet_names[:3]:
        d_ = pd.read_excel(xl, sheet_name=sh, nrows=3)
        print(f"  Sheet {sh}: cols({len(d_.columns)})={list(d_.columns[:8])}")

for rel in [
    "perturb/GSE347695_series_matrix.txt.gz",
    "perturb/GSE267599_series_matrix.txt.gz",
    "perturb/GSE243763_series_matrix.txt.gz",
    "perturb/GSE351288_series_matrix.txt.gz",
    "organ3_colon_atac/GSE282442_series_matrix.txt.gz",
    "organ3_colon_atac/GSE282444_series_matrix.txt.gz",
    "spatial_ext/GSE287826_series_matrix.txt.gz",
    "clinical_ext/GSE16879_series_matrix.txt.gz",
    "clinical_ext/GSE73661_series_matrix.txt.gz",
]:
    show_matrix_meta(rel)
