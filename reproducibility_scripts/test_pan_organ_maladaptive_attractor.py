import os
import numpy as np
import pandas as pd
from scipy import stats

BASE = r".\results"
RES_LIV = r"./archive_output"
LUNG_RAW = r"./data_raw\gse227136_lung\Aggregated_expression"
KID_DIR = os.path.join(BASE, "kidney_kpmp")
LNG_DIR = os.path.join(BASE, "lung_gse227136")

lfc_df = pd.read_parquet(os.path.join(BASE, "four_organ_lfc_matrix.parquet"))
liv_enh = pd.read_csv(os.path.join(RES_LIV, "killswitch2a_cross_etiology_enhancer_master.csv"), index_col=0)
hgnc = pd.read_csv(os.path.join(RES_LIV, "hgnc_complete_set.tsv"), sep="\t", usecols=["symbol", "ensembl_gene_id"], low_memory=False)
hgnc = hgnc[hgnc["ensembl_gene_id"].notna() & hgnc["symbol"].notna()]
ensg2sym = dict(zip(hgnc["ensembl_gene_id"], hgnc["symbol"]))

PRIMARY_ARMS = [
    ("Liver", "MASH"), ("Liver", "ALD_AC"),
    ("Kidney", "DKD"), ("Kidney", "H_CKD"),
    ("Lung", "IPF"), ("Lung", "NonIPF_ILD"),
    ("Heart", "DCM"), ("Heart", "ICM"),
]
ORGANS = ["Liver", "Kidney", "Lung", "Heart"]
LINEAGES = ["Parenchyma", "Fibroblast", "Endothelial", "Macrophage"]

# =========================================================================
# TEST 1: EXACT ORGAN-INDEPENDENT ANALYTICAL NULL FOR 8/8 UNIVERSAL GENES
# P_null(8/8 UP) = prod_{organ o} P_o(Etio1_o > 0 & Etio2_o > 0)
# (Preserves exact within-organ etiology correlation & UP/DOWN skew!)
# =========================================================================
print("=== 1. EXACT ORGAN-INDEPENDENT NULL TEST FOR 8/8 UNIVERSAL GENES ===")
univ_sets = {}
for lin in LINEAGES:
    cols = [f"{o}__{e}__{lin}" for (o, e) in PRIMARY_ARMS]
    sub = lfc_df[cols].dropna()
    n = len(sub)
    p_up_null = 1.0
    p_dn_null = 1.0
    org_fracs = []
    for o in ORGANS:
        c_o = [f"{o}__{e}__{lin}" for (oo, e) in PRIMARY_ARMS if oo == o]
        pu = ((sub[c_o[0]] > 0) & (sub[c_o[1]] > 0)).mean()
        pdn = ((sub[c_o[0]] < 0) & (sub[c_o[1]] < 0)).mean()
        p_up_null *= pu
        p_dn_null *= pdn
        org_fracs.append(f"{o[:2]}({pu:.2f}/{pdn:.2f})")
    obs_up = int((sub > 0).all(axis=1).sum())
    obs_dn = int((sub < 0).all(axis=1).sum())
    exp_up = n * p_up_null
    exp_dn = n * p_dn_null
    pv_up = stats.binomtest(obs_up, n, p_up_null, alternative="greater").pvalue
    pv_dn = stats.binomtest(obs_dn, n, p_dn_null, alternative="greater").pvalue
    univ_sets[(lin, "UP")] = set(sub[(sub > 0).all(axis=1)].index)
    univ_sets[(lin, "DN")] = set(sub[(sub < 0).all(axis=1)].index)
    print(f"  {lin:11s} (n={n}) | 8/8 UP: obs={obs_up:3d} vs exact_null={exp_up:5.1f} (fold={obs_up/max(exp_up,0.1):.2f}x, p={pv_up:.2e}) | 8/8 DN: obs={obs_dn:3d} vs exact_null={exp_dn:5.1f} (fold={obs_dn/max(exp_dn,0.1):.2f}x, p={pv_dn:.2e})")

# Check overlap between Parenchyma 8/8 UP and Fibroblast/Endothelial/Macrophage 8/8 UP (ambient vs intrinsic!)
p_up = univ_sets[("Parenchyma", "UP")]
f_up = univ_sets[("Fibroblast", "UP")]
e_up = univ_sets[("Endothelial", "UP")]
m_up = univ_sets[("Macrophage", "UP")]
p_only_up = p_up - (f_up | e_up | m_up)
p_shared_f = p_up & f_up
print(f"\n  Parenchyma 8/8 UP breakdown (n={len(p_up)}): Parenchyma-EXCLUSIVE={len(p_only_up)} | Shared w/ Fib={len(p_shared_f)} | Shared w/ EC={len(p_up & e_up)} | Shared w/ Mac={len(p_up & m_up)}")

# Check Liver snATAC distal enhancer opening (BOTH MASH & ALD AC) for Parenchyma 8/8 UP & Parenchyma-Exclusive UP vs Background!
print("\n=== 2. LIVER PAIRED snATAC ENHANCER VALIDATION OF 4-ORGAN UNIVERSAL PARENCHYMAL GENES ===")
bg_enh = liv_enh.dropna(subset=["mash_enh_lfc", "ald_ac_enh_lfc"])
for lbl, gset in [
    ("4-Organ Parenchyma 8/8 UP (all)", p_up),
    ("4-Organ Parenchyma-EXCLUSIVE 8/8 UP", p_only_up),
    ("4-Organ Parenchyma 8/8 DN (all)", univ_sets[("Parenchyma", "DN")]),
    ("4-Organ Fibroblast 8/8 UP (in Hep ATAC)", f_up),
]:
    in_g = bg_enh.index.intersection(list(gset))
    out_g = bg_enh.index.difference(in_g)
    m_in, m_out = bg_enh.loc[in_g, "mash_enh_lfc"], bg_enh.loc[out_g, "mash_enh_lfc"]
    a_in, a_out = bg_enh.loc[in_g, "ald_ac_enh_lfc"], bg_enh.loc[out_g, "ald_ac_enh_lfc"]
    pm = stats.mannwhitneyu(m_in, m_out).pvalue
    pa = stats.mannwhitneyu(a_in, a_out).pvalue
    print(f"  {lbl:42s} (n={len(in_g):3d}) | MASH Enh med={m_in.median():+.3f} (bg={m_out.median():+.3f}, p={pm:.2e}) | ALD AC Enh med={a_in.median():+.3f} (bg={a_out.median():+.3f}, p={pa:.2e})")

# =========================================================================
# TEST 3: MALADAPTIVE PARENCHYMAL STATE ATTRACTOR ACROSS 4 HUMAN ORGANS!
#   Organ 1 (Liver):  GSE244832 Hep_C6 (stressed hep) vs CoreHep (C0,1,4,7)
#   Organ 2 (Kidney): KPMP Adaptive_aPT (failed-repair PT) vs Healthy_PT (PT-S1/S2/S3)
#   Organ 3 (Lung):   GSE227136 TransitionalAT2 vs AT2  AND  KRT5-KRT17+ (Aberrant Basaloid) vs AT2
#   Organ 4 (Heart):  GSE298023 Failing CM (DCM/ICM) vs Donor CM
# =========================================================================
print("\n=== 3. CROSS-ORGAN MALADAPTIVE PARENCHYMAL STATE ATTRACTOR (DIRECT STATE-vs-HEALTHY LFC) ===")
# 3A. Liver Hep_C6 vs CoreHep (from GSE244832 donor_cluster_counts)
dc24 = pd.read_parquet(os.path.join(RES_LIV, "gse244832_donor_cluster_counts.parquet"))
c6_cols = [c for c in dc24.columns if c.endswith("__C6")]
core_cols = [c for c in dc24.columns if any(c.endswith(f"__C{k}") for k in (0, 1, 4, 7))]
v_c6 = dc24[c6_cols].sum(axis=1)
v_core = dc24[core_cols].sum(axis=1)
liv_mal_lfc = np.log2(v_c6 / v_c6.sum() * 1e6 + 1.0) - np.log2(v_core / v_core.sum() * 1e6 + 1.0)

# 3B. Kidney Adaptive_aPT vs Healthy_PT (donor-averaged from kpmp_pt_states_by_patient.csv!)
kpt = pd.read_csv(os.path.join(KID_DIR, "kpmp_pt_states_by_patient.csv"), index_col=0)
apt_cols = [c for c in kpt.columns if c.endswith("__Adaptive_aPT") and kpt[c].sum() >= 50000]
hpt_cols = [c for c in kpt.columns if c.endswith("__Healthy_PT") and kpt[c].sum() >= 50000]
k_apt_log = np.log2(kpt[apt_cols].div(kpt[apt_cols].sum(axis=0), axis=1) * 1e6 + 1.0).mean(axis=1)
k_hpt_log = np.log2(kpt[hpt_cols].div(kpt[hpt_cols].sum(axis=0), axis=1) * 1e6 + 1.0).mean(axis=1)
kid_mal_lfc = k_apt_log - k_hpt_log

# 3C. Lung TransitionalAT2 vs AT2 AND KRT5-KRT17+ vs AT2 (GSE227136)
def load_lung_sym(fname):
    d = pd.read_csv(os.path.join(LUNG_RAW, fname), sep="\t", index_col=0)
    d["sym"] = [ensg2sym.get(g, "") for g in d.index]
    return d[d["sym"] != ""].groupby("sym").mean()

at2 = load_lung_sym("epithelial_AT2_agg.tsv")
tat2 = load_lung_sym("epithelial_TransitionalAT2_agg.tsv")
krt17 = load_lung_sym("epithelial_KRT5-KRT17+_agg.tsv")
sh_t = at2.index.intersection(tat2.index)
sh_k = at2.index.intersection(krt17.index)
# Paired donor difference where both states exist in same donors!
don_t = at2.columns.intersection(tat2.columns)
don_k = at2.columns.intersection(krt17.columns)
lung_tat2_lfc = (tat2.loc[sh_t, don_t] - at2.loc[sh_t, don_t]).mean(axis=1)
lung_krt17_lfc = (krt17.loc[sh_k, don_k] - at2.loc[sh_k, don_k]).mean(axis=1)

# 3D. Heart Failing CM (DCM + ICM average) vs Donor CM
heart_cm_lfc = 0.5 * (lfc_df["Heart__DCM__Parenchyma"] + lfc_df["Heart__ICM__Parenchyma"])

# Also load Liver ALD_AC Pure Hep LFC (completely independent cohort from GSE244832!)
liv_ald_lfc = lfc_df["Liver__ALD_AC__Parenchyma"]

mal_dict = {
    "Liver_HepC6": liv_mal_lfc,
    "Liver_ALD_AC": liv_ald_lfc,
    "Kidney_aPT": kid_mal_lfc,
    "Lung_TransAT2": lung_tat2_lfc,
    "Lung_KRT17pos": lung_krt17_lfc,
    "Heart_FailCM": heart_cm_lfc,
}
mal_df = pd.DataFrame(mal_dict)
mal_df.to_csv(os.path.join(BASE, "pan_organ_maladaptive_states_lfc.csv"))

names = list(mal_dict.keys())
print(f"  Donor counts: Kidney aPT n={len(apt_cols)} vs Healthy_PT n={len(hpt_cols)} | Lung TransAT2 paired n={len(don_t)}, KRT17+ paired n={len(don_k)}\n")
rho_mat = pd.DataFrame(index=names, columns=names, dtype=float)
for n1 in names:
    for n2 in names:
        if n1 == n2:
            rho_mat.loc[n1, n2] = 1.0
            continue
        sub = mal_df[[n1, n2]].dropna()
        sub = sub[(sub[n1] != 0) & (sub[n2] != 0)]
        r, p = stats.spearmanr(sub[n1], sub[n2])
        rho_mat.loc[n1, n2] = float(r)
print("[Pairwise Spearman rho across Maladaptive Parenchymal States (4 Organs)]")
print(rho_mat.round(3).to_string())

# Check pairwise p-values & top shared Maladaptive Attractor genes across ALL 3 Epithelial Organs (Liver HepC6 + Kidney aPT + Lung KRT17+/TransAT2) + Heart CM!
print("\n--- Exact Cross-Organ Pairwise Statistics (Maladaptive Parenchymal States) ---")
for (a, b) in [
    ("Liver_HepC6", "Kidney_aPT"),
    ("Liver_HepC6", "Lung_KRT17pos"),
    ("Liver_HepC6", "Lung_TransAT2"),
    ("Liver_HepC6", "Heart_FailCM"),
    ("Kidney_aPT", "Lung_KRT17pos"),
    ("Kidney_aPT", "Lung_TransAT2"),
    ("Kidney_aPT", "Heart_FailCM"),
    ("Lung_KRT17pos", "Heart_FailCM"),
    ("Liver_ALD_AC", "Kidney_aPT"),
    ("Liver_ALD_AC", "Lung_KRT17pos"),
]:
    sub = mal_df[[a, b]].dropna()
    sub = sub[(sub[a] != 0) & (sub[b] != 0)]
    r, p = stats.spearmanr(sub[a], sub[b])
    rp, _ = stats.pearsonr(sub[a], sub[b])
    # Also restricted to strong movers in a (|lfc| > 1.0)
    hi = sub[sub[a].abs() > 1.0]
    r_hi, p_hi = stats.spearmanr(hi[a], hi[b]) if len(hi) > 30 else (np.nan, 1.0)
    same_hi = ((hi[a] * hi[b]) > 0).mean() * 100 if len(hi) > 30 else np.nan
    print(f"  {a:14s} vs {b:14s} (n={len(sub):5d}): all rho={r:+.4f} r={rp:+.4f} (p={p:.2e}) | |a|>1 (n={len(hi):4d}): rho={r_hi:+.4f} same={same_hi:5.1f}%")

# Top 25 Conserved 3-Organ Epithelial + 4-Organ Maladaptive Parenchymal Attractor Genes (WITH Liver MASH & ALD snATAC!)
core4 = mal_df[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos", "Lung_TransAT2", "Heart_FailCM"]].dropna()
all5_up = core4[(core4["Liver_HepC6"] > 0.5) & (core4["Kidney_aPT"] > 0.5) & (core4["Lung_KRT17pos"] > 0.1) & (core4["Heart_FailCM"] > 0.2)].copy()
all3_epi_up = core4[(core4["Liver_HepC6"] > 1.0) & (core4["Kidney_aPT"] > 1.0) & (core4["Lung_KRT17pos"] > 0.2)].copy()
all3_epi_dn = core4[(core4["Liver_HepC6"] < -0.8) & (core4["Kidney_aPT"] < -0.8) & (core4["Lung_KRT17pos"] < -0.1)].copy()
all3_epi_up["liv_MASH_enh"] = liv_enh["mash_enh_lfc"].reindex(all3_epi_up.index)
all3_epi_up["liv_AC_enh"] = liv_enh["ald_ac_enh_lfc"].reindex(all3_epi_up.index)
all3_epi_up["score"] = all3_epi_up["Liver_HepC6"] + all3_epi_up["Kidney_aPT"] + 2.0 * all3_epi_up["Lung_KRT17pos"] + all3_epi_up["Heart_FailCM"]

print(f"\n=== 4. CONSERVED MALADAPTIVE PARENCHYMAL ATTRACTOR GENES ===")
print(f"  3-Organ Epithelial Strong UP (HepC6>1, aPT>1, KRT17+>0.2): n={len(all3_epi_up)} | 4-Organ (+Heart CM>0.2): n={len(all5_up)}")
print(all3_epi_up.sort_values("score", ascending=False).head(25).round(2).to_string())
print(f"\n  3-Organ Epithelial Strong DOWN (HepC6<-0.8, aPT<-0.8, KRT17+<-0.1): n={len(all3_epi_dn)}")
print(all3_epi_dn.sort_values("Liver_HepC6", ascending=True).head(15).round(2).to_string())
