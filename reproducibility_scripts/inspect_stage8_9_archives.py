import os, tarfile, gzip
import pandas as pd

D = r"./data_raw\nature_expansion_s7_10"
# 1. Inspect GSE287826 Multi-donor Liver MASH Spatial WTA Excel
xl = os.path.join(D, "spatial_ext", "GSE287826_Liver_WTA.xlsx")
sp = pd.read_excel(xl, sheet_name="SegmentProperties")
print("=== 1. GSE287826 LIVER SPATIAL GEOMX SEGMENT PROPERTIES ===")
print("Shape:", sp.shape)
print(sp[["SlideName", "ScanLabel", "ROILabel", "SegmentDisplayName"]].head(15).to_string())
print("Unique slides:", sp["SlideName"].nunique(), "Unique scan:", sp["ScanLabel"].nunique())
# Inspect GSE287826 series_matrix characteristics for donor/genotype!
with gzip.open(os.path.join(D, "spatial_ext", "GSE287826_series_matrix.txt.gz"), "rt", errors="ignore") as f:
    for l in f:
        if l.startswith(("!Sample_title", "!Sample_characteristics_ch1")):
            vals = [x.strip('"') for x in l.strip().split("\t")[1:]]
            print("  META:", pd.Series(vals).value_counts().head(8).to_dict())

# 2. Inspect GSE285246 Lung IPF Spatial RAW.tar
p_lung = os.path.join(D, "spatial_ext", "GSE285246_Lung_IPF_Spatial_RAW.tar")
with tarfile.open(p_lung) as tf:
    ns = tf.getnames()
print(f"\n=== 2. GSE285246 LUNG IPF SPATIAL RAW.tar (n={len(ns)}) ===")
for n in ns[:15]: print(" ", n)

# 3. Inspect GSE325137 Skin Ectoderm Keloid RAW.tar
p_skin = os.path.join(D, "organ5_skin", "GSE325137_RAW.tar")
with tarfile.open(p_skin) as tf:
    ns2 = tf.getnames()
print(f"\n=== 3. GSE325137 SKIN ECTODERM KELOID RAW.tar (n={len(ns2)}) ===")
for n in ns2[:15]: print(" ", n)
