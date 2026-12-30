import os
import numpy as np
import pandas as pd
from scipy import stats

BASE = r".\results"
RES_LIV = r"./archive_output"
EXT_LIV = os.path.join(RES_LIV, "gse281574_extracted")
LUNG_RAW = r"./data_raw\gse227136_lung\Aggregated_expression"

mal_df = pd.read_csv(os.path.join(BASE, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
lfc_df = pd.read_parquet(os.path.join(BASE, "four_organ_lfc_matrix.parquet"))
liv_enh = pd.read_csv(os.path.join(RES_LIV, "killswitch2a_cross_etiology_enhancer_master.csv"), index_col=0)
lin_means = {o: pd.read_parquet(os.path.join(BASE, f"lin_mean_{o}.parquet")) for o in ["Liver", "Kidney", "Lung", "Heart"]}
dc24 = pd.read_parquet(os.path.join(RES_LIV, "gse244832_donor_cluster_counts.parquet"))

# 1. Cross-Lineage Negative Controls + Pure Epithelial-Intrinsic Check on the 3-Organ Maladaptive Attractor!
#    Compare: (a) Liver Hep_C6 vs Kidney aPT (SAME parenchyma-maladaptive axis)
#             (b) Liver Hep_C6 vs Kidney FIB / MAC / EC (CROSS-LINEAGE negative controls!)
#             (c) Liver Hep_C6 vs Liver Myofib (C11+C16 vs Quiescent HSC C3) (within-organ stromal activation control!)
#             (d) Ambient-purged: ONLY genes NOT enriched in Fibroblast/Macrophage in Liver & Kidney!
v_myo = dc24[[c for c in dc24.columns if c.endswith("__C11") or c.endswith("__C16")]].sum(axis=1)
v_qhsc = dc24[[c for c in dc24.columns if c.endswith("__C3")]].sum(axis=1)
liv_myofib_lfc = np.log2(v_myo / v_myo.sum() * 1e6 + 1.0) - np.log2(v_qhsc / v_qhsc.sum() * 1e6 + 1.0)

print("=== 1. CROSS-LINEAGE NEGATIVE CONTROLS & AMBIENT EXCLUSION FOR MALADAPTIVE ATTRACTOR ===")
checks = [
    ("SAME-AXIS: Liver Hep_C6 vs Kidney aPT (ALL)", mal_df["Liver_HepC6"], mal_df["Kidney_aPT"]),
    ("SAME-AXIS: Liver Hep_C6 vs Lung KRT17+ (ALL)", mal_df["Liver_HepC6"], mal_df["Lung_KRT17pos"]),
    ("SAME-AXIS: Kidney aPT   vs Lung KRT17+ (ALL)", mal_df["Kidney_aPT"], mal_df["Lung_KRT17pos"]),
    ("CROSS-LIN NEG: Liver Hep_C6 vs Kidney FIB (DKD)", mal_df["Liver_HepC6"], lfc_df["Kidney__DKD__Fibroblast"]),
    ("CROSS-LIN NEG: Liver Hep_C6 vs Kidney MAC (DKD)", mal_df["Liver_HepC6"], lfc_df["Kidney__DKD__Macrophage"]),
    ("CROSS-LIN NEG: Liver Hep_C6 vs Lung FIB (IPF)", mal_df["Liver_HepC6"], lfc_df["Lung__IPF__Fibroblast"]),
    ("CROSS-LIN NEG: Liver Hep_C6 vs Lung MAC (IPF)", mal_df["Liver_HepC6"], lfc_df["Lung__IPF__Macrophage"]),
    ("CROSS-LIN NEG: Kidney aPT   vs Liver Myofib (C11/16 vs C3)", mal_df["Kidney_aPT"], liv_myofib_lfc),
    ("CROSS-LIN NEG: Lung KRT17+  vs Liver Myofib (C11/16 vs C3)", mal_df["Lung_KRT17pos"], liv_myofib_lfc),
    ("STROMA-ONLY:   Liver Myofib vs Kidney FIB (DKD)", liv_myofib_lfc, lfc_df["Kidney__DKD__Fibroblast"]),
    ("STROMA-ONLY:   Liver Myofib vs Lung FIB (IPF)", liv_myofib_lfc, lfc_df["Lung__IPF__Fibroblast"]),
    ("STROMA-ONLY:   Liver Myofib vs Heart FIB (DCM)", liv_myofib_lfc, lfc_df["Heart__DCM__Fibroblast"]),
]
for lbl, s1, s2 in checks:
    sh = s1.index.intersection(s2.index)
    sub = pd.DataFrame({"a": s1.loc[sh], "b": s2.loc[sh]}).dropna()
    sub = sub[(sub["a"] != 0) & (sub["b"] != 0)]
    r, p = stats.spearmanr(sub["a"], sub["b"])
    print(f"  {lbl:58s} (n={len(sub):5d}): rho={r:+.4f} (p={p:.2e})")

# Ambient-purged Parenchyma-Specific Check: exclude any gene whose Fibroblast or Macrophage expression exceeds Parenchyma by >2x in Liver OR Kidney!
lm_l = lin_means["Liver"]
lm_k = lin_means["Kidney"]
epi_ok_l = lm_l["Parenchyma"] >= lm_l[["Fibroblast", "Endothelial", "Macrophage"]].max(axis=1) - 1.0
epi_ok_k = lm_k["Parenchyma"] >= lm_k[["Fibroblast", "Endothelial", "Macrophage"]].max(axis=1) - 1.0
epi_clean_genes = lm_l.index[epi_ok_l].intersection(lm_k.index[epi_ok_k])
print(f"\n=== 2. AMBIENT-PURGED EPITHELIAL-INTRINSIC CHECK (n={len(epi_clean_genes):,} non-stromal-dominant genes) ===")
for lbl, c1, c2 in [
    ("Ambient-Purged: Liver Hep_C6 vs Kidney aPT", "Liver_HepC6", "Kidney_aPT"),
    ("Ambient-Purged: Liver Hep_C6 vs Lung KRT17+", "Liver_HepC6", "Lung_KRT17pos"),
    ("Ambient-Purged: Liver Hep_C6 vs Lung TransAT2", "Liver_HepC6", "Lung_TransAT2"),
    ("Ambient-Purged: Kidney aPT   vs Lung KRT17+", "Kidney_aPT", "Lung_KRT17pos"),
]:
    sub = mal_df.reindex(epi_clean_genes)[[c1, c2]].dropna()
    sub = sub[(sub[c1] != 0) & (sub[c2] != 0)]
    r, p = stats.spearmanr(sub[c1], sub[c2])
    print(f"  {lbl:48s} (n={len(sub):5d}): rho={r:+.4f} (p={p:.2e})")

# 3. CHROMATIN VALIDATION OF THE 3-ORGAN EPITHELIAL FAILED-REPAIR ATTRACTOR (n=80 UP, n=12 DN) IN BOTH LIVER MASH & ALD snATAC!
core3 = mal_df[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos"]].dropna()
attr_up = core3[(core3["Liver_HepC6"] > 1.0) & (core3["Kidney_aPT"] > 1.0) & (core3["Lung_KRT17pos"] > 0.2)].index
attr_dn = core3[(core3["Liver_HepC6"] < -0.5) & (core3["Kidney_aPT"] < -0.5) & (core3["Lung_KRT17pos"] < -0.1)].index

bg = liv_enh.dropna(subset=["mash_enh_lfc", "ald_ac_enh_lfc"])
print(f"\n=== 3. LIVER PAIRED snATAC ENHANCER OPENING OF 3-ORGAN EPITHELIAL FAILED-REPAIR ATTRACTOR ===")
for lbl, gset in [("3-Organ Epithelial Attractor UP (n=80)", attr_up), ("3-Organ Epithelial Attractor DN", attr_dn)]:
    in_g = bg.index.intersection(gset)
    out_g = bg.index.difference(in_g)
    m_in, m_out = bg.loc[in_g, "mash_enh_lfc"], bg.loc[out_g, "mash_enh_lfc"]
    a_in, a_out = bg.loc[in_g, "ald_ac_enh_lfc"], bg.loc[out_g, "ald_ac_enh_lfc"]
    pm = stats.mannwhitneyu(m_in, m_out).pvalue
    pa = stats.mannwhitneyu(a_in, a_out).pvalue
    pct_open_both = ((m_in > 0.25) & (a_in > 0.25)).mean() * 100
    bg_open_both = ((m_out > 0.25) & (a_out > 0.25)).mean() * 100
    print(f"  {lbl:42s} (n_enh={len(in_g):2d}) | MASH Enh med={m_in.median():+.3f} (bg={m_out.median():+.3f}, p={pm:.2e}) | ALD AC Enh med={a_in.median():+.3f} (bg={a_out.median():+.3f}, p={pa:.2e}) | Both>+0.25: {pct_open_both:.1f}% vs bg {bg_open_both:.1f}%")

# 4. CHECK WHETHER KIDNEY aPT ALONE (ZERO LIVER INPUT!) PREDICTS LIVER MASH & ALD snATAC ENHANCER ACCESSIBILITY!!
sh_k_at = bg.index.intersection(mal_df.index)
ka_sub = pd.DataFrame({
    "Kidney_aPT_RNA": mal_df.loc[sh_k_at, "Kidney_aPT"],
    "Lung_KRT17_RNA": mal_df.loc[sh_k_at, "Lung_KRT17pos"],
    "Liver_MASH_EnhATAC": bg.loc[sh_k_at, "mash_enh_lfc"],
    "Liver_ALD_EnhATAC": bg.loc[sh_k_at, "ald_ac_enh_lfc"],
}).dropna()
print(f"\n=== 4. CROSS-ORGAN RNA -> CHROMATIN PREDICTION (ZERO LIVER RNA USED!) ===")
for rc in ["Kidney_aPT_RNA", "Lung_KRT17_RNA"]:
    for ac in ["Liver_MASH_EnhATAC", "Liver_ALD_EnhATAC"]:
        r, p = stats.spearmanr(ka_sub[rc], ka_sub[ac])
        # Restricted to strong movers in the OTHER organ (|RNA| > 1.0 in Kidney or > 0.5 in Lung)
        thr = 1.0 if "Kidney" in rc else 0.5
        hi = ka_sub[ka_sub[rc].abs() > thr]
        r_hi, p_hi = stats.spearmanr(hi[rc], hi[ac])
        print(f"  {rc:16s} -> {ac:18s} | ALL (n={len(ka_sub):4d}): rho={r:+.4f} (p={p:.2e}) | Strong |RNA|>{thr} (n={len(hi):3d}): rho={r_hi:+.4f} (p={p_hi:.2e})")
