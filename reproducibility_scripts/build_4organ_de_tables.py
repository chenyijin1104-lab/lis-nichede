import os
import glob
import numpy as np
import pandas as pd
from scipy import stats

RES_LIV = r"./archive_output"
EXT_LIV = os.path.join(RES_LIV, "gse281574_extracted")
BASE = r".\results"
LUNG_RAW = r"./data_raw\gse227136_lung\Aggregated_expression"
KID_DIR = os.path.join(BASE, "kidney_kpmp")
HRT_DIR = os.path.join(BASE, "heart_gse298023")
LNG_DIR = os.path.join(BASE, "lung_gse227136")

# HGNC ENSG -> Symbol mapping for Lung GSE227136
hgnc = pd.read_csv(os.path.join(RES_LIV, "hgnc_complete_set.tsv"), sep="\t", usecols=["symbol", "ensembl_gene_id"], low_memory=False)
hgnc = hgnc[hgnc["ensembl_gene_id"].notna() & hgnc["symbol"].notna()]
ensg2sym = dict(zip(hgnc["ensembl_gene_id"], hgnc["symbol"]))

def log2cpm_df(df):
    libs = np.maximum(df.sum(axis=0).astype(np.float64), 1.0)
    return np.log2(df.astype(np.float64).div(libs, axis=1) * 1e6 + 1.0)

def split_half_rel(df_dis, df_ctrl):
    """Independent split-half Spearman-Brown reliability (zero shared donors!)."""
    cd, cc = sorted(df_dis.columns), sorted(df_ctrl.columns)
    if len(cd) < 2 or len(cc) < 2:
        return np.nan
    da, db = cd[0::2], cd[1::2]
    ca, cb = cc[0::2], cc[1::2]
    lfc_a = df_dis[da].mean(axis=1) - df_ctrl[ca].mean(axis=1)
    lfc_b = df_dis[db].mean(axis=1) - df_ctrl[cb].mean(axis=1)
    r = stats.spearmanr(lfc_a, lfc_b)[0]
    return (2.0 * r / (1.0 + r)) if r > 0 else np.nan

def compute_arm(df_log, dis_cols, ctrl_cols):
    dis_cols = [c for c in dis_cols if c in df_log.columns]
    ctrl_cols = [c for c in ctrl_cols if c in df_log.columns]
    m_d = df_log[dis_cols].mean(axis=1)
    m_c = df_log[ctrl_cols].mean(axis=1)
    lfc = m_d - m_c
    mx = np.maximum(m_d, m_c)
    rel = split_half_rel(df_log[dis_cols], df_log[ctrl_cols])
    return lfc, mx, len(dis_cols), len(ctrl_cols), rel

# =========================================================
# 1. ORGAN 1: LIVER (GSE244832 MASH & GSE281574 ALD_AC/AH)
# =========================================================
dc24 = pd.read_parquet(os.path.join(RES_LIV, "gse244832_donor_cluster_counts.parquet"))
m24 = pd.read_csv(os.path.join(RES_LIV, "gse244832_donor_cluster_meta.csv"))
dcond24 = m24[["orig.ident", "condition"]].drop_duplicates().set_index("orig.ident")["condition"]
n24 = sorted(dcond24[dcond24 == "NORMAL"].index.tolist())
s24 = sorted(dcond24[dcond24 == "NASH"].index.tolist())
rna28 = pd.read_csv(os.path.join(EXT_LIV, "pb_rna_sample_celltype.csv"), index_col=0)

arms = {}     # (organ, etio, lineage) -> Series(lfc)
expr_max = {} # (organ, lineage) -> Series(mean/max expr across cohorts for lineage specificity)
meta_rows = []
within_rows = []

liv_map = [("Parenchyma", [0, 1, 4, 6, 7], "Hepatocyte"), ("Fibroblast", [3, 11, 16], "HSC"),
           ("Endothelial", [2, 8, 13, 15, 17], "LSEC"), ("Macrophage", [5], "Kupffer_Cell")]
liv_lin_mean = {}
for lin, cl24, sr28 in liv_map:
    pb24 = {}
    for d in n24 + s24:
        cols = [f"{d}__C{c}" for c in cl24 if f"{d}__C{c}" in dc24.columns]
        pb24[d] = dc24[cols].sum(axis=1)
    df24 = log2cpm_df(pd.DataFrame(pb24, index=dc24.index))
    lfc_m, mx_m, nd_m, nc_m, rel_m = compute_arm(df24, s24, n24)
    arms[("Liver", "MASH", lin)] = lfc_m
    meta_rows.append({"organ": "Liver", "etiology": "MASH", "lineage": lin, "n_dis": nd_m, "n_ctrl": nc_m, "R_sb": rel_m})

    s28 = ["Nor1", "Nor2", "AC1", "AC2", "AH1", "AH2"]
    df28 = log2cpm_df(rna28[[f"{s}__{sr28}" for s in s28]])
    df28.columns = s28
    lfc_ac, mx_ac, nd_a, nc_a, rel_ac = compute_arm(df28, ["AC1", "AC2"], ["Nor1", "Nor2"])
    lfc_ah, mx_ah, nd_h, nc_h, rel_ah = compute_arm(df28, ["AH1", "AH2"], ["Nor1", "Nor2"])
    arms[("Liver", "ALD_AC", lin)] = lfc_ac
    arms[("Liver", "ALD_AH", lin)] = lfc_ah
    meta_rows.append({"organ": "Liver", "etiology": "ALD_AC", "lineage": lin, "n_dis": nd_a, "n_ctrl": nc_a, "R_sb": rel_ac})
    meta_rows.append({"organ": "Liver", "etiology": "ALD_AH", "lineage": lin, "n_dis": nd_h, "n_ctrl": nc_h, "R_sb": rel_ah})
    liv_lin_mean[lin] = df24.mean(axis=1)

    sh = lfc_m.index.intersection(lfc_ac.index)
    sh = sh[(mx_m.loc[sh] >= 2.0) & (mx_ac.loc[sh] >= 2.0)]
    r_raw = stats.spearmanr(lfc_m.loc[sh], lfc_ac.loc[sh])[0]
    r_true = r_raw / np.sqrt(rel_m * rel_ac) if (rel_m > 0 and rel_ac > 0) else np.nan
    within_rows.append({"organ": "Liver", "pair": "MASH_vs_ALD_AC", "lineage": lin, "n_genes": len(sh), "raw_rho": r_raw, "disatt_rho": r_true, "R1": rel_m, "R2": rel_ac})

# =========================================================
# 2. ORGAN 2: KIDNEY KPMP (GSE183277: DKD, H-CKD, AKI vs Ref)
# =========================================================
k_pb = pd.read_csv(os.path.join(KID_DIR, "kpmp_pb_patient_lineage.csv"), index_col=0)
k_meta = pd.read_csv(os.path.join(KID_DIR, "kpmp_donor_meta.csv"))
k_nuc = pd.read_csv(os.path.join(KID_DIR, "kpmp_nuclei_counts.csv"))
# Map patient -> primary cond2 (Ref, DKD, H-CKD, AKI, COV-AKI)
pat_cond = k_meta.groupby("patient_clean")["cond2"].first().to_dict()
nuc_lut = {(str(r["patient_clean"]), str(r["lineage"])): int(r["Freq"]) for _, r in k_nuc.iterrows()}

kid_map = [("Parenchyma", "PT"), ("Parenchyma_TAL", "TAL"), ("Fibroblast", "FIB"), ("Endothelial", "EC"), ("Macrophage", "MAC")]
kid_lin_mean = {}
for lin, code in kid_map:
    # Keep donors with >= 30 nuclei in this lineage to avoid single-cell noise!
    valid_pats = [p for p in pat_cond if nuc_lut.get((str(p), code), 0) >= 30 and f"{p}__{code}" in k_pb.columns]
    cols = [f"{p}__{code}" for p in valid_pats]
    df_k = log2cpm_df(k_pb[cols])
    df_k.columns = valid_pats
    ref_p = sorted([p for p in valid_pats if pat_cond[p] == "Ref"])
    dkd_p = sorted([p for p in valid_pats if pat_cond[p] == "DKD"])
    hckd_p = sorted([p for p in valid_pats if pat_cond[p] == "H-CKD"])
    aki_p = sorted([p for p in valid_pats if pat_cond[p] in ("AKI", "COV-AKI")])
    if lin != "Parenchyma_TAL":
        kid_lin_mean[lin] = df_k.mean(axis=1)
    for ename, dlist in [("DKD", dkd_p), ("H_CKD", hckd_p), ("AKI", aki_p)]:
        lfc, mx, nd, nc, rel = compute_arm(df_k, dlist, ref_p)
        arms[("Kidney", ename, lin)] = lfc
        meta_rows.append({"organ": "Kidney", "etiology": ename, "lineage": lin, "n_dis": nd, "n_ctrl": nc, "R_sb": rel})
    # Zero-shared-denominator split-control within-organ convergence: (DKD - Ref_A) vs (H_CKD - Ref_B) AND (CKD_DKD - Ref_A) vs (AKI - Ref_B)!
    ref_a, ref_b = ref_p[0::2], ref_p[1::2]
    for pair_lbl, g1, g2 in [("DKD_vs_HCKD", dkd_p, hckd_p), ("DKD_vs_AKI", dkd_p, aki_p), ("HCKD_vs_AKI", hckd_p, aki_p)]:
        if len(g1) >= 2 and len(g2) >= 2 and len(ref_a) >= 2 and len(ref_b) >= 2:
            v1 = df_k[g1].mean(axis=1) - df_k[ref_a].mean(axis=1)
            v2 = df_k[g2].mean(axis=1) - df_k[ref_b].mean(axis=1)
            ex = df_k.mean(axis=1) >= 1.5
            r_raw = stats.spearmanr(v1[ex], v2[ex])[0]
            R1 = split_half_rel(df_k[g1], df_k[ref_a])
            R2 = split_half_rel(df_k[g2], df_k[ref_b])
            r_true = r_raw / np.sqrt(R1 * R2) if (R1 > 0 and R2 > 0) else np.nan
            within_rows.append({"organ": "Kidney", "pair": pair_lbl, "lineage": lin, "n_genes": int(ex.sum()), "raw_rho": r_raw, "disatt_rho": r_true, "R1": R1, "R2": R2})

# =========================================================
# 3. ORGAN 3: LUNG (GSE227136: IPF vs Non-IPF ILD vs Control, verified GSM labels only!)
# =========================================================
lmeta = pd.read_csv(os.path.join(LNG_DIR, "gse227136_full_gsm_meta.csv"))
lmeta["diag"] = lmeta["disease state/diagnosis"].fillna(lmeta["diagnosis"]).fillna(lmeta["disease state"])
lmeta["donor_id"] = lmeta["title"].str.replace(r"-(MF|LF)$", "", regex=True).str.replace("VUILDD", "VUILD", regex=False)
l_dmap = lmeta.groupby("donor_id")["diag"].first().to_dict()

lung_files = {
    "Parenchyma": "epithelial_AT2_agg.tsv",
    "Fibroblast": "mesenchymal_AlveolarFB_agg_agg.tsv",
    "Endothelial": "endothelial_gCap_agg.tsv",
    "Macrophage": "immune_Alveolarmacrophage_agg.tsv",
}
lung_lin_mean = {}
for lin, fn in lung_files.items():
    df_l = pd.read_csv(os.path.join(LUNG_RAW, fn), sep="\t", index_col=0)
    # Map ENSG -> Symbol cleanly
    df_l["sym"] = [ensg2sym.get(g, "") for g in df_l.index]
    df_l = df_l[df_l["sym"] != ""].groupby("sym").mean()
    # Keep strictly GSM-verified donors
    ctrl_d = sorted([c for c in df_l.columns if l_dmap.get(c) == "Control"])
    ipf_d = sorted([c for c in df_l.columns if l_dmap.get(c) == "IPF"])
    nonipf_d = sorted([c for c in df_l.columns if l_dmap.get(c) not in (None, "Control", "IPF")])
    lung_lin_mean[lin] = df_l[ctrl_d + ipf_d + nonipf_d].mean(axis=1)
    for ename, dlist in [("IPF", ipf_d), ("NonIPF_ILD", nonipf_d)]:
        lfc, mx, nd, nc, rel = compute_arm(df_l, dlist, ctrl_d)
        arms[("Lung", ename, lin)] = lfc
        meta_rows.append({"organ": "Lung", "etiology": ename, "lineage": lin, "n_dis": nd, "n_ctrl": nc, "R_sb": rel})
    # Zero-shared-denominator split-control within-organ convergence: (IPF - Ctrl_A) vs (NonIPF_ILD - Ctrl_B)
    ca, cb = ctrl_d[0::2], ctrl_d[1::2]
    v1 = df_l[ipf_d].mean(axis=1) - df_l[ca].mean(axis=1)
    v2 = df_l[nonipf_d].mean(axis=1) - df_l[cb].mean(axis=1)
    ex = df_l[ctrl_d + ipf_d + nonipf_d].mean(axis=1) >= 0.2
    r_raw = stats.spearmanr(v1[ex], v2[ex])[0]
    R1 = split_half_rel(df_l[ipf_d], df_l[ca])
    R2 = split_half_rel(df_l[nonipf_d], df_l[cb])
    r_true = r_raw / np.sqrt(R1 * R2) if (R1 > 0 and R2 > 0) else np.nan
    within_rows.append({"organ": "Lung", "pair": "IPF_vs_NonIPF_ILD", "lineage": lin, "n_genes": int(ex.sum()), "raw_rho": r_raw, "disatt_rho": r_true, "R1": R1, "R2": R2})

# =========================================================
# 4. ORGAN 4: HEART (GSE298023: DCM, ICM, ICM_scar vs Donor)
# =========================================================
h_pb = pd.read_parquet(os.path.join(HRT_DIR, "heart_gse298023_pb_sample_lineage.parquet"))
h_qc = pd.read_csv(os.path.join(HRT_DIR, "heart_gse298023_qc.csv"))
hrt_map = [("Parenchyma", "CM"), ("Fibroblast", "FIB"), ("Endothelial", "EC"), ("Macrophage", "MAC")]
hrt_lin_mean = {}
for lin, code in hrt_map:
    valid = h_qc[h_qc[f"n_{code}"] >= 50]
    cols = [f"{r['gsm']}_{r['sample_id']}__{code}" for _, r in valid.iterrows()]
    df_h = log2cpm_df(h_pb[cols])
    col_cond = {f"{r['gsm']}_{r['sample_id']}__{code}": r["condition"] for _, r in valid.iterrows()}
    don_c = sorted([c for c in cols if col_cond[c] == "Donor"])
    dcm_c = sorted([c for c in cols if col_cond[c] == "DCM"])
    icm_c = sorted([c for c in cols if col_cond[c] == "ICM"])
    scar_c = sorted([c for c in cols if col_cond[c] == "ICM_scar"])
    hrt_lin_mean[lin] = df_h.mean(axis=1)
    for ename, dlist in [("DCM", dcm_c), ("ICM", icm_c), ("ICM_scar", scar_c)]:
        lfc, mx, nd, nc, rel = compute_arm(df_h, dlist, don_c)
        arms[("Heart", ename, lin)] = lfc
        meta_rows.append({"organ": "Heart", "etiology": ename, "lineage": lin, "n_dis": nd, "n_ctrl": nc, "R_sb": rel})
    # Zero-shared-denominator split-control: (DCM - Donor1) vs (ICM - Donor2)
    if len(don_c) == 2:
        v1 = df_h[dcm_c].mean(axis=1) - df_h[don_c[0]]
        v2 = df_h[icm_c].mean(axis=1) - df_h[don_c[1]]
        ex = df_h.mean(axis=1) >= 1.5
        r_raw = stats.spearmanr(v1[ex], v2[ex])[0]
        # Reliability using Donor1/Donor2 split on DCM vs ICM
        R1 = split_half_rel(df_h[dcm_c], df_h[don_c])
        R2 = split_half_rel(df_h[icm_c], df_h[don_c])
        r_true = r_raw / np.sqrt(R1 * R2) if (R1 > 0 and R2 > 0) else np.nan
        within_rows.append({"organ": "Heart", "pair": "DCM_vs_ICM", "lineage": lin, "n_genes": int(ex.sum()), "raw_rho": r_raw, "disatt_rho": r_true, "R1": R1, "R2": R2})

# Save master LFC table + lineage specificity + metadata
lfc_df = pd.DataFrame({f"{o}__{e}__{l}": s for (o, e, l), s in arms.items()})
lfc_df.to_parquet(os.path.join(BASE, "four_organ_lfc_matrix.parquet"))
for oname, ldict in [("Liver", liv_lin_mean), ("Kidney", kid_lin_mean), ("Lung", lung_lin_mean), ("Heart", hrt_lin_mean)]:
    pd.DataFrame(ldict).to_parquet(os.path.join(BASE, f"lin_mean_{oname}.parquet"))

meta_df = pd.DataFrame(meta_rows)
within_df = pd.DataFrame(within_rows)
meta_df.to_csv(os.path.join(BASE, "four_organ_arm_summary.csv"), index=False)
within_df.to_csv(os.path.join(BASE, "four_organ_within_organ_convergence.csv"), index=False)

print("=== 1. FOUR-ORGAN ARM SUMMARY (DONORS & SPLIT-HALF RELIABILITY) ===")
print(meta_df.round(3).to_string(index=False))
print("\n=== 2. ZERO-SHARED-DENOMINATOR WITHIN-ORGAN CROSS-ETIOLOGY CONVERGENCE ===")
print(within_df.round(3).to_string(index=False))
