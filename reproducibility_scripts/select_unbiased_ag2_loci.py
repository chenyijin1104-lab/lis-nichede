import os
import pandas as pd
import numpy as np

BASE = r".\results"
EXT_LIV = r"./archive_output"
mal = pd.read_csv(os.path.join(BASE, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
sn = pd.read_csv(os.path.join(BASE, "kidney_gse195460_snatac", "dual_organ_real_snatac_gene_enhancers.csv"), index_col=0)
tss = pd.read_csv(os.path.join(EXT_LIV, "hg38_gene_tss.csv")).set_index("gene_name")
orig10 = {"SOX4", "ITGB6", "ITGAV", "PMEPA1", "KRT7", "LAMC2", "ANXA1", "ANXA2", "MYOF", "SELENBP1"}
gating = {"VCAM1", "HAVCR1", "PROM1", "DCDC2", "CDH6", "CFH", "SPP1", "TPM1", "LRP2", "CUBN", "SLC34A1", "SLC5A12", "SLC13A3", "SLC22A6", "SLC22A8", "ALDOB", "MIOX", "GATM", "PCK1", "HNF4A"}

df = mal[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos"]].join(sn[["Liv_MASH_Enh", "Liv_ALD_Enh", "Kid_DN_Enh"]], how="inner").dropna()
df = df[df.index.isin(tss.index) & ~df.index.isin(orig10 | gating)].copy()

# 1. Top 8 NEW Conserved UP (ranked purely by min(Liver_HepC6, Kidney_aPT) in RNA, blind to snATAC!)
up_cand = df[(df["Liver_HepC6"] > 1.2) & (df["Kidney_aPT"] > 1.2) & (df["Lung_KRT17pos"] > 0.3)].copy()
up_cand["score"] = up_cand[["Liver_HepC6", "Kidney_aPT"]].min(axis=1)
new_up = up_cand.sort_values("score", ascending=False).head(8)

# 2. Top 6 NEW Conserved DN (ranked purely by max(Liver_HepC6, Kidney_aPT) in RNA, blind to snATAC!)
dn_cand = df[(df["Liver_HepC6"] < -0.6) & (df["Kidney_aPT"] < -0.6) & (df["Lung_KRT17pos"] < -0.1)].copy()
dn_cand["score"] = dn_cand[["Liver_HepC6", "Kidney_aPT"]].max(axis=1)
new_dn = dn_cand.sort_values("score", ascending=True).head(6)

# 3. 3 Liver-ONLY UP (Liver_HepC6 > 1.5, |Kidney_aPT| < 0.15) & 3 Kidney-ONLY UP (Kidney_aPT > 1.5, |Liver_HepC6| < 0.15)
liv_only = df[(df["Liver_HepC6"] > 1.5) & (df["Kidney_aPT"].abs() < 0.15)].sort_values("Liver_HepC6", ascending=False).head(3)
kid_only = df[(df["Kidney_aPT"] > 1.5) & (df["Liver_HepC6"].abs() < 0.15)].sort_values("Kidney_aPT", ascending=False).head(3)

# 4. 6 Deterministic Null/Unchanged Background Genes (|RNA LFC| < 0.08 in BOTH Liver & Kidney, evenly spaced alphabetically!)
null_cand = df[(df["Liver_HepC6"].abs() < 0.08) & (df["Kidney_aPT"].abs() < 0.08) & (df["Lung_KRT17pos"].abs() < 0.08)].sort_index()
step = max(1, len(null_cand) // 6)
null_bg = null_cand.iloc[::step].head(6)

out = []
for cat, sub in [("NEW_ATTR_UP", new_up), ("NEW_ATTR_DN", new_dn), ("LIVER_ONLY_UP", liv_only), ("KIDNEY_ONLY_UP", kid_only), ("NULL_STATIC", null_bg)]:
    sub = sub.copy()
    sub["category"] = cat
    out.append(sub)
sel = pd.concat(out)
sel.to_csv(os.path.join(BASE, "stage4_motif_grammar", "unbiased_26_new_ag2_loci.csv"))
print(sel[["category", "Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos", "Liv_MASH_Enh", "Liv_ALD_Enh", "Kid_DN_Enh"]].round(2).to_string())
