import os
import json
import numpy as np
import pandas as pd
from scipy import stats

RES_LIV = r"./archive_output"
EXT_LIV = os.path.join(RES_LIV, "gse281574_extracted")
BASE = r".\results"
KID_AT = os.path.join(BASE, "kidney_gse195460_snatac")

kqc = pd.read_csv(os.path.join(KID_AT, "gse195460_strict_apt_qc.csv"))
ctrl_d = kqc[kqc["condition"] == "Control"]["donor"].tolist()
dn_d = kqc[kqc["condition"] == "DN"]["donor"].tolist()
dn_deep = [d for d in dn_d if d not in {"DN6", "DN7"}]

k_allpt = pd.read_parquet(os.path.join(KID_AT, "kidney_116k_All_PT.parquet"))
k_hpt = pd.read_parquet(os.path.join(KID_AT, "kidney_116k_Strict_HPT.parquet"))
k_apt = pd.read_parquet(os.path.join(KID_AT, "kidney_116k_Strict_aPT.parquet"))
k_str = pd.read_parquet(os.path.join(KID_AT, "kidney_116k_Stroma_Imm.parquet"))

lqc = pd.read_csv(os.path.join(RES_LIV, "gse244832_atac_donor_qc.csv"))
lnorm = lqc[lqc["condition"] == "NORMAL"]["donor"].tolist()
lmash = lqc[lqc["condition"] == "MASH"]["donor"].tolist()
l24_hep = pd.read_parquet(os.path.join(RES_LIV, "gse244832_atac_116k_pure_hep.parquet"))
l24_npc = pd.read_parquet(os.path.join(RES_LIV, "gse244832_atac_116k_npc.parquet"))
atac28_sc = pd.read_csv(os.path.join(EXT_LIV, "pb_atac_sample_celltype.csv"), index_col=0)
rna28_sc = pd.read_csv(os.path.join(EXT_LIV, "pb_rna_sample_celltype.csv"), index_col=0)
tss_df = pd.read_csv(os.path.join(EXT_LIV, "hg38_gene_tss.csv"))

samples28 = ["Nor1", "Nor2", "AC1", "AC2", "AH1", "AH2"]
l28_hep = pd.DataFrame({s: atac28_sc[f"{s}__Hepatocyte"].astype(np.float64) for s in samples28}, index=atac28_sc.index)
non_hep_cts = [ct for ct in sorted({c.split("__", 1)[1] for c in atac28_sc.columns}) if ct != "Hepatocyte"]
hep_ac_cpm = atac28_sc[["AC1__Hepatocyte", "AC2__Hepatocyte"]].sum(axis=1)
hep_ac_cpm = hep_ac_cpm / max(hep_ac_cpm.sum(), 1.0) * 1e6
nonhep_ac_max = pd.DataFrame({
    ct: atac28_sc[[f"AC1__{ct}", f"AC2__{ct}"]].sum(axis=1) / max(atac28_sc[[f"AC1__{ct}", f"AC2__{ct}"]].sum().sum(), 1.0) * 1e6
    for ct in non_hep_cts if f"AC1__{ct}" in atac28_sc.columns
}, index=atac28_sc.index).max(axis=1)
liv_hep_ratio = (hep_ac_cpm + 0.5) / (nonhep_ac_max + 0.5)

peaks = l24_hep.index.to_series().str.extract(r"^([^-]+)-(\d+)-(\d+)$")
peaks.columns = ["chr", "start", "end"]
peaks["start"] = peaks["start"].astype(np.int64)
peaks["end"] = peaks["end"].astype(np.int64)
peaks["width"] = peaks["end"] - peaks["start"]
peaks["mid"] = (peaks["start"] + peaks["end"]) // 2
peaks["peak_id"] = l24_hep.index
tss_valid = tss_df[tss_df["gene_name"].isin(rna28_sc.index)].copy()
pg_rows = []
for chrom, gp in peaks.groupby("chr"):
    gt = tss_valid[tss_valid["chr"] == chrom].sort_values("tss")
    if gt.empty: continue
    tp, tn, pm = gt["tss"].values, gt["gene_name"].values, gp["mid"].values
    idx = np.searchsorted(tp, pm)
    il, ir = np.clip(idx - 1, 0, len(tp) - 1), np.clip(idx, 0, len(tp) - 1)
    dl, dr = np.abs(pm - tp[il]), np.abs(pm - tp[ir])
    cr = dr < dl
    pg_rows.append(pd.DataFrame({"peak_id": gp["peak_id"].values, "chr": chrom, "start": gp["start"].values, "end": gp["end"].values, "width": gp["width"].values, "gene": tn[np.where(cr, ir, il)], "dist": np.where(cr, dr, dl)}))
pg = pd.concat(pg_rows, ignore_index=True).set_index("peak_id")
pg["region"] = np.where(pg["dist"] <= 2000, "promoter", np.where(pg["dist"] <= 100000, "distal_enhancer", "far"))
enh_ids = pg.index[pg["region"] == "distal_enhancer"].intersection(l24_hep.index)

def log2_cpm(df, ids):
    s = df.loc[ids].astype(np.float64)
    return np.log2(s.div(np.maximum(s.sum(axis=0), 1.0), axis=1) * 1e6 + 1.0)

pk_allpt = log2_cpm(k_allpt, enh_ids)
pk_hpt = log2_cpm(k_hpt, enh_ids)
pk_apt = log2_cpm(k_apt, enh_ids)
pk_str = log2_cpm(k_str, enh_ids)
pl_mash = log2_cpm(l24_hep, enh_ids)
pl_npc = log2_cpm(l24_npc, enh_ids)
pl_ald = log2_cpm(l28_hep, enh_ids)

# Kidney epithelial-vs-stroma specificity on unbiased All_PT (DN)
kid_pt_cpm = k_allpt.loc[enh_ids, dn_d].sum(axis=1)
kid_pt_cpm = kid_pt_cpm / max(kid_pt_cpm.sum(), 1.0) * 1e6
kid_str_cpm = k_str.loc[enh_ids].sum(axis=1)
kid_str_cpm = kid_str_cpm / max(kid_str_cpm.sum(), 1.0) * 1e6
kid_epi_ratio = (kid_pt_cpm + 0.5) / (kid_str_cpm + 0.5)

# Paired within-donor Strict aPT vs Strict HPT across donors with >= 50 Strict_aPT nuclei (zero cross-donor depth bias!)
paired_dn = kqc[(kqc["condition"] == "DN") & (kqc["n_Strict_aPT"] >= 50)]["donor"].tolist()
paired_all = kqc[kqc["n_Strict_aPT"] >= 50]["donor"].tolist()

lfc_k_dn = pk_allpt[dn_d].mean(axis=1) - pk_allpt[ctrl_d].mean(axis=1)
lfc_k_dn_deep = pk_allpt[dn_deep].mean(axis=1) - pk_allpt[ctrl_d].mean(axis=1)
lfc_k_pair_dn = (pk_apt[paired_dn] - pk_hpt[paired_dn]).mean(axis=1)
lfc_k_pair_all = (pk_apt[paired_all] - pk_hpt[paired_all]).mean(axis=1)
lfc_k_str_dn = pk_str[dn_d].mean(axis=1) - pk_str[ctrl_d].mean(axis=1)
lfc_l_mash = pl_mash[lmash].mean(axis=1) - pl_mash[lnorm].mean(axis=1)
lfc_l_ac = pl_ald[["AC1", "AC2"]].mean(axis=1) - pl_ald[["Nor1", "Nor2"]].mean(axis=1)
lfc_l_npc = pl_npc[lmash].mean(axis=1) - pl_npc[lnorm].mean(axis=1)

active_both = (l24_hep.loc[enh_ids].sum(axis=1) >= 70) & (l28_hep.loc[enh_ids].sum(axis=1) >= 60) & (k_allpt.loc[enh_ids].sum(axis=1) >= 80)
act_ids = enh_ids[active_both]
epi_pure = act_ids[(liv_hep_ratio.loc[act_ids] >= 1.0) & (kid_epi_ratio.loc[act_ids] >= 1.0)]

print(f"=== 1. PEAK-LEVEL REAL DUAL-ORGAN snATAC CONVERGENCE (EXACT SHARED hg38 DISTAL ENHANCERS) ===")
print(f"  Paired DN donors (>=50 Strict_aPT): {paired_dn} (n={len(paired_dn)}) | All paired: n={len(paired_all)}")
print(f"  Active overlapping hg38 peaks: ALL={len(act_ids):,} | STRICT Dual-Organ Epithelial-Dominant={len(epi_pure):,}")
for lbl, ids_u, x, y in [
    ("ALL: Kidney DN-PT (7v6) vs Liver MASH Hep", act_ids, lfc_k_dn, lfc_l_mash),
    ("ALL: Kidney DN-PT (7v6) vs Liver ALD AC Hep", act_ids, lfc_k_dn, lfc_l_ac),
    ("ALL: Kidney DN1-5 Deep vs Liver ALD AC Hep", act_ids, lfc_k_dn_deep, lfc_l_ac),
    ("ALL: Kidney Paired aPT-HPT (DN) vs Liver MASH", act_ids, lfc_k_pair_dn, lfc_l_mash),
    ("ALL: Kidney Paired aPT-HPT (DN) vs Liver ALD AC", act_ids, lfc_k_pair_dn, lfc_l_ac),
    ("PURE EPI: Kidney DN-PT vs Liver MASH Hep", epi_pure, lfc_k_dn, lfc_l_mash),
    ("PURE EPI: Kidney DN-PT vs Liver ALD AC Hep", epi_pure, lfc_k_dn, lfc_l_ac),
    ("PURE EPI: Kidney Paired aPT-HPT vs Liver ALD AC", epi_pure, lfc_k_pair_dn, lfc_l_ac),
    ("NEG CTRL: Kidney Stroma DN vs Liver MASH Hep", act_ids, lfc_k_str_dn, lfc_l_mash),
    ("NEG CTRL: Kidney Stroma DN vs Liver ALD AC Hep", act_ids, lfc_k_str_dn, lfc_l_ac),
    ("NEG CTRL: Kidney Paired aPT vs Liver MASH NPC", act_ids, lfc_k_pair_dn, lfc_l_npc),
]:
    r, p = stats.spearmanr(x.loc[ids_u], y.loc[ids_u])
    print(f"  {lbl:50s} (n={len(ids_u):5d}): rho={r:+.4f} (p={p:.2e})")

# Gene-level distal enhancer accessibility (donor-level matrices)
def gene_mat(mat_df, cols):
    m = mat_df.loc[enh_ids, cols].astype(np.float64)
    lib = np.maximum(m.sum(axis=0), 1.0)
    mg = m.copy(); mg["gene"] = pg.loc[enh_ids, "gene"].values
    return np.log2(mg.groupby("gene").sum().div(lib, axis=1) * 1e6 + 1.0)

gm_k_all = gene_mat(k_allpt, ctrl_d + dn_d)
gm_k_apt = gene_mat(k_apt, paired_all)
gm_k_hpt = gene_mat(k_hpt, paired_all)
gm_l_mash = gene_mat(l24_hep, lnorm + lmash)
gm_l_ald = gene_mat(l28_hep, ["Nor1", "Nor2", "AC1", "AC2"])

g_df = pd.DataFrame({
    "Liv_MASH_Enh": gm_l_mash[lmash].mean(axis=1) - gm_l_mash[lnorm].mean(axis=1),
    "Liv_ALD_Enh": gm_l_ald[["AC1", "AC2"]].mean(axis=1) - gm_l_ald[["Nor1", "Nor2"]].mean(axis=1),
    "Kid_DN_Enh": gm_k_all[dn_d].mean(axis=1) - gm_k_all[ctrl_d].mean(axis=1),
    "Kid_DNdeep_Enh": gm_k_all[dn_deep].mean(axis=1) - gm_k_all[ctrl_d].mean(axis=1),
    "Kid_Pair_aPT_DN": (gm_k_apt[paired_dn] - gm_k_hpt[paired_dn]).mean(axis=1),
    "Kid_Pair_aPT_All": (gm_k_apt[paired_all] - gm_k_hpt[paired_all]).mean(axis=1),
}).dropna()

# Compute exact donor-level MW p (DN 7v6) & Paired Wilcoxon p (Strict aPT vs HPT in paired_all)
mal_df = pd.read_csv(os.path.join(BASE, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
core3 = mal_df[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos"]].dropna()
excl = {"VCAM1", "HAVCR1", "PROM1", "DCDC2", "CDH6", "CFH", "SPP1", "TPM1", "LRP2", "CUBN", "SLC34A1", "SLC5A12", "SLC13A3", "SLC22A6", "SLC22A8", "ALDOB", "MIOX", "GATM", "PCK1", "HNF4A"}
attr_up = [g for g in core3[(core3["Liver_HepC6"] > 1.0) & (core3["Kidney_aPT"] > 1.0) & (core3["Lung_KRT17pos"] > 0.2)].index if g not in excl]
attr_dn = [g for g in core3[(core3["Liver_HepC6"] < -0.5) & (core3["Kidney_aPT"] < -0.5) & (core3["Lung_KRT17pos"] < -0.1)].index if g not in excl]

print(f"\n=== 2. DISJOINT 3-ORGAN ATTRACTOR ENHANCER VALIDATION (ZERO GATING MARKER OVERLAP) ===")
for lbl, gset in [(f"Attractor UP (n={len(attr_up)})", attr_up), (f"Attractor DN (n={len(attr_dn)})", attr_dn)]:
    in_g = g_df.index.intersection(gset)
    out_g = g_df.index.difference(in_g)
    for col in ["Kid_DN_Enh", "Kid_DNdeep_Enh", "Kid_Pair_aPT_DN", "Liv_MASH_Enh", "Liv_ALD_Enh"]:
        vi, vo = g_df.loc[in_g, col], g_df.loc[out_g, col]
        p = stats.mannwhitneyu(vi, vo).pvalue
        print(f"  {lbl:24s} | {col:16s}: med={vi.median():+.3f} vs bg={vo.median():+.3f} (MW p={p:.2e})")

ag2 = pd.read_csv(os.path.join(BASE, "ag2_cross_organ_500bp_enhancer_grammar.csv")).set_index("gene")
print("\n=== 3. 10 FLAGSHIP LOCI: ALPHAGENOME 2 vs REAL LIVER (MASH/ALD) vs REAL KIDNEY (DN 7v6, DN1-5, PAIRED aPT) ===")
print(f"  {'Gene':9s} | {'AG2_Liv':>7s} {'LMash':>6s} {'LALD':>6s} | {'AG2_Kid':>7s} {'K_DN7v6':>7s} {'p_MW':>7s} {'K_DN5v6':>7s} {'K_PairDN':>8s} {'K_PairAll':>9s}")
kp_ag, kp_dn, kp_pr = [], [], []
for g in ag2.index:
    r = ag2.loc[g]
    row = g_df.loc[g]
    pmw = stats.mannwhitneyu(gm_k_all.loc[g, dn_d], gm_k_all.loc[g, ctrl_d]).pvalue
    kp_ag.append(r["ag2_Kid_aPT_sum_lfc"]); kp_dn.append(row["Kid_DN_Enh"]); kp_pr.append(row["Kid_Pair_aPT_DN"])
    print(f"  {g:9s} | {r['ag2_Liv_C6_sum_lfc']:+7.2f} {row['Liv_MASH_Enh']:+6.2f} {row['Liv_ALD_Enh']:+6.2f} | {r['ag2_Kid_aPT_sum_lfc']:+7.2f} {row['Kid_DN_Enh']:+7.2f} {pmw:7.4f} {row['Kid_DNdeep_Enh']:+7.2f} {row['Kid_Pair_aPT_DN']:+8.2f} {row['Kid_Pair_aPT_All']:+9.2f}")
print(f"  -> AG2_Kid vs Real Kid_DN7v6    : rho={stats.spearmanr(kp_ag, kp_dn).statistic:+.4f} (p={stats.spearmanr(kp_ag, kp_dn).pvalue:.4f}) | Sign match={(np.array(kp_ag)*np.array(kp_dn)>0).mean()*100:.1f}%")
print(f"  -> AG2_Kid vs Real Kid_Pair_aPT : rho={stats.spearmanr(kp_ag, kp_pr).statistic:+.4f} (p={stats.spearmanr(kp_ag, kp_pr).pvalue:.4f}) | Sign match={(np.array(kp_ag)*np.array(kp_pr)>0).mean()*100:.1f}%")

# Export CLEAN Triple-Opened, Triple-Closed, and Accessibility-Matched Static Background hg38 distal enhancers (STRICT Dual-Organ Epithelial-Dominant!)
p_epi = pd.DataFrame({
    "chr": pg.loc[epi_pure, "chr"], "start": pg.loc[epi_pure, "start"], "end": pg.loc[epi_pure, "end"],
    "width": pg.loc[epi_pure, "width"], "gene": pg.loc[epi_pure, "gene"], "dist": pg.loc[epi_pure, "dist"],
    "lfc_Liv_MASH": lfc_l_mash.loc[epi_pure], "lfc_Liv_ALD_AC": lfc_l_ac.loc[epi_pure],
    "lfc_Kid_DN_PT": lfc_k_dn.loc[epi_pure], "lfc_Kid_Pair_aPT": lfc_k_pair_dn.loc[epi_pure],
    "mean_log2cpm_Liv": pl_mash.loc[epi_pure].mean(axis=1), "mean_log2cpm_Kid": pk_allpt.loc[epi_pure].mean(axis=1),
    "liv_hep_ratio": liv_hep_ratio.loc[epi_pure], "kid_epi_ratio": kid_epi_ratio.loc[epi_pure],
}, index=epi_pure)
p_epi.to_csv(os.path.join(KID_AT, "clean_dual_organ_pure_epi_enhancers_hg38.csv"))
tri_up = p_epi[(p_epi["lfc_Liv_MASH"] > 0.30) & (p_epi["lfc_Liv_ALD_AC"] > 0.30) & (p_epi["lfc_Kid_DN_PT"] > 0.20) & (p_epi["lfc_Kid_Pair_aPT"] > 0.0)]
tri_up_clin = p_epi[(p_epi["lfc_Liv_MASH"] > 0.30) & (p_epi["lfc_Liv_ALD_AC"] > 0.30) & (p_epi["lfc_Kid_DN_PT"] > 0.20)]
tri_dn = p_epi[(p_epi["lfc_Liv_MASH"] < -0.25) & (p_epi["lfc_Liv_ALD_AC"] < -0.25) & (p_epi["lfc_Kid_DN_PT"] < -0.20)]
static_bg = p_epi[(p_epi["lfc_Liv_MASH"].abs() < 0.12) & (p_epi["lfc_Liv_ALD_AC"].abs() < 0.15) & (p_epi["lfc_Kid_DN_PT"].abs() < 0.12)]
tri_up_clin.to_csv(os.path.join(KID_AT, "verified_triple_UP_clinical_hg38.csv"))
tri_up.to_csv(os.path.join(KID_AT, "verified_triple_UP_strict_hg38.csv"))
tri_dn.to_csv(os.path.join(KID_AT, "verified_triple_DN_clinical_hg38.csv"))
static_bg.to_csv(os.path.join(KID_AT, "verified_static_BG_hg38.csv"))
print(f"\n=== 4. EXPORTED CLEAN DUAL-ORGAN PURE-EPITHELIAL ENHANCER SETS (N={len(p_epi):,} pure hg38 peaks) ===")
print(f"  TRIPLE_UP_CLINICAL (LivMASH>0.3 & LivALD>0.3 & KidDN>0.2)           : n={len(tri_up_clin)}")
print(f"  TRIPLE_UP_STRICT   (+ Kid Paired aPT > 0)                           : n={len(tri_up)}")
print(f"  TRIPLE_DN_CLINICAL (LivMASH<-0.25 & LivALD<-0.25 & KidDN<-0.20)     : n={len(tri_dn)}")
print(f"  STATIC_BG          (|LFC|<0.12/0.15 in all 3 cohorts)               : n={len(static_bg)}")
print("  Top 15 TRIPLE_UP_STRICT Shared Dual-Organ Opened Individual Enhancers:")
tri_up = tri_up.copy()
tri_up["min_lfc"] = tri_up[["lfc_Liv_MASH", "lfc_Liv_ALD_AC", "lfc_Kid_DN_PT", "lfc_Kid_Pair_aPT"]].min(axis=1)
print(tri_up.sort_values("min_lfc", ascending=False)[["gene", "dist", "width", "lfc_Liv_MASH", "lfc_Liv_ALD_AC", "lfc_Kid_DN_PT", "lfc_Kid_Pair_aPT"]].head(15).round(2).to_string())
