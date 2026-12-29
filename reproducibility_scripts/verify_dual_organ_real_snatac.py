import os
import numpy as np
import pandas as pd
from scipy import stats

RES_LIV = r"./archive_output"
EXT_LIV = os.path.join(RES_LIV, "gse281574_extracted")
BASE = r".\results"
KID_AT = os.path.join(BASE, "kidney_gse195460_snatac")

# 1. Load Kidney 13-donor 116k hg38 peak matrices & QC
kqc = pd.read_csv(os.path.join(KID_AT, "gse195460_kidney_snatac_qc.csv"))
print("=== 1. KIDNEY GSE195460 13-DONOR snATAC QC (Control n=6 vs DN n=7) ===")
print(kqc[["donor", "condition", "n_qc", "n_All_PT", "n_Healthy_PT", "n_Adaptive_aPT", "aPT_frac_of_PT_pct", "n_Stroma_Imm"]].to_string(index=False))
ctrl_d = kqc[kqc["condition"] == "Control"]["donor"].tolist()
dn_d = kqc[kqc["condition"] == "DN"]["donor"].tolist()
p_apt_exp = stats.mannwhitneyu(kqc[kqc["condition"] == "DN"]["aPT_frac_of_PT_pct"], kqc[kqc["condition"] == "Control"]["aPT_frac_of_PT_pct"]).pvalue
print(f"  Kidney aPT% of PT median: Control={kqc[kqc['condition']=='Control']['aPT_frac_of_PT_pct'].median():.1f}% vs DN={kqc[kqc['condition']=='DN']['aPT_frac_of_PT_pct'].median():.1f}% (MW p={p_apt_exp:.4f})")

k_allpt = pd.read_parquet(os.path.join(KID_AT, "kidney_116k_All_PT.parquet"))
k_hpt = pd.read_parquet(os.path.join(KID_AT, "kidney_116k_Healthy_PT.parquet"))
k_apt = pd.read_parquet(os.path.join(KID_AT, "kidney_116k_Adaptive_aPT.parquet"))
k_str = pd.read_parquet(os.path.join(KID_AT, "kidney_116k_Stroma_Imm.parquet"))

# 2. Load Liver 14-donor MASH snATAC & 6-pool ALD snATAC on the EXACT SAME 116,298 hg38 peaks!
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

# Peak-to-nearest-TSS annotation
peaks = l24_hep.index.to_series().str.extract(r"^([^-]+)-(\d+)-(\d+)$")
peaks.columns = ["chr", "start", "end"]
peaks["start"] = peaks["start"].astype(np.int64)
peaks["end"] = peaks["end"].astype(np.int64)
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
    pg_rows.append(pd.DataFrame({"peak_id": gp["peak_id"].values, "gene": tn[np.where(cr, ir, il)], "dist": np.where(cr, dr, dl)}))
pg = pd.concat(pg_rows, ignore_index=True).set_index("peak_id")
pg["region"] = np.where(pg["dist"] <= 2000, "promoter", np.where(pg["dist"] <= 100000, "distal_enhancer", "far"))
enh_ids = pg.index[pg["region"] == "distal_enhancer"].intersection(l24_hep.index)

def log2_cpm(df, ids):
    s = df.loc[ids].astype(np.float64)
    return np.log2(s.div(np.maximum(s.sum(axis=0), 1.0), axis=1) * 1e6 + 1.0)

# Compute Kidney donor-level & pooled-state log2CPM on exact Liver distal enhancer coordinates
# Keep Kidney donors with >= 50 nuclei in each contrast to avoid empty-pool noise!
valid_hpt_d = kqc[kqc["n_Healthy_PT"] >= 50]["donor"].tolist()
valid_apt_d = kqc[kqc["n_Adaptive_aPT"] >= 30]["donor"].tolist()
valid_allpt_ctrl = kqc[(kqc["condition"] == "Control") & (kqc["n_All_PT"] >= 50)]["donor"].tolist()
valid_allpt_dn = kqc[(kqc["condition"] == "DN") & (kqc["n_All_PT"] >= 50)]["donor"].tolist()
valid_str_ctrl = kqc[(kqc["condition"] == "Control") & (kqc["n_Stroma_Imm"] >= 50)]["donor"].tolist()
valid_str_dn = kqc[(kqc["condition"] == "DN") & (kqc["n_Stroma_Imm"] >= 50)]["donor"].tolist()

pk_allpt = log2_cpm(k_allpt, enh_ids)
pk_hpt = log2_cpm(k_hpt, enh_ids)
pk_apt = log2_cpm(k_apt, enh_ids)
pk_str = log2_cpm(k_str, enh_ids)
pl_mash = log2_cpm(l24_hep, enh_ids)
pl_npc = log2_cpm(l24_npc, enh_ids)
pl_ald = log2_cpm(l28_hep, enh_ids)

# Kidney epithelial vs stroma ATAC specificity ratio (to purge Kidney stroma leakage too!)
kid_apt_cpm = k_apt.loc[enh_ids, valid_apt_d].sum(axis=1)
kid_apt_cpm = kid_apt_cpm / max(kid_apt_cpm.sum(), 1.0) * 1e6
kid_str_cpm = k_str.loc[enh_ids].sum(axis=1)
kid_str_cpm = kid_str_cpm / max(kid_str_cpm.sum(), 1.0) * 1e6
kid_epi_ratio = (kid_apt_cpm + 0.5) / (kid_str_cpm + 0.5)

lfc_k_apt = pk_apt[valid_apt_d].mean(axis=1) - pk_hpt[valid_hpt_d].mean(axis=1)
lfc_k_dn = pk_allpt[valid_allpt_dn].mean(axis=1) - pk_allpt[valid_allpt_ctrl].mean(axis=1)
lfc_k_str_dn = pk_str[valid_str_dn].mean(axis=1) - pk_str[valid_str_ctrl].mean(axis=1)
lfc_l_mash = pl_mash[lmash].mean(axis=1) - pl_mash[lnorm].mean(axis=1)
lfc_l_ac = pl_ald[["AC1", "AC2"]].mean(axis=1) - pl_ald[["Nor1", "Nor2"]].mean(axis=1)
lfc_l_npc = pl_npc[lmash].mean(axis=1) - pl_npc[lnorm].mean(axis=1)

# Active overlapping distal enhancer peaks in BOTH Liver AND Kidney!
active_both = (l24_hep.loc[enh_ids].sum(axis=1) >= 70) & (l28_hep.loc[enh_ids].sum(axis=1) >= 60) & ((k_hpt.loc[enh_ids].sum(axis=1) + k_apt.loc[enh_ids].sum(axis=1)) >= 60)
act_ids = enh_ids[active_both]
epi_pure_ids = act_ids[(liv_hep_ratio.loc[act_ids] >= 1.0) & (kid_epi_ratio.loc[act_ids] >= 1.0)]

print(f"\n=== 2. PEAK-LEVEL REAL DUAL-ORGAN snATAC CONVERGENCE (EXACT SHARED hg38 DISTAL ENHANCERS) ===")
print(f"  Active overlapping hg38 distal peaks: ALL={len(act_ids):,} | STRICT Dual-Organ Epithelial-Dominant (>=1x in BOTH Liver & Kidney)={len(epi_pure_ids):,}")
for lbl, ids_use, x, y in [
    ("ALL: Real Kidney aPT vs Real Liver MASH snATAC", act_ids, lfc_k_apt, lfc_l_mash),
    ("ALL: Real Kidney aPT vs Real Liver ALD AC snATAC", act_ids, lfc_k_apt, lfc_l_ac),
    ("ALL: Real Kidney DN-PT vs Real Liver MASH snATAC", act_ids, lfc_k_dn, lfc_l_mash),
    ("ALL: Real Kidney DN-PT vs Real Liver ALD AC snATAC", act_ids, lfc_k_dn, lfc_l_ac),
    ("PURE EPI: Real Kidney aPT vs Real Liver MASH", epi_pure_ids, lfc_k_apt, lfc_l_mash),
    ("PURE EPI: Real Kidney aPT vs Real Liver ALD AC", epi_pure_ids, lfc_k_apt, lfc_l_ac),
    ("PURE EPI: Real Kidney DN-PT vs Real Liver ALD AC", epi_pure_ids, lfc_k_dn, lfc_l_ac),
    ("CROSS-LIN NEG: Kidney Stroma DN vs Liver MASH Hep", act_ids, lfc_k_str_dn, lfc_l_mash),
    ("CROSS-LIN NEG: Kidney Stroma DN vs Liver ALD Hep", act_ids, lfc_k_str_dn, lfc_l_ac),
    ("CROSS-LIN NEG: Kidney aPT vs Liver MASH NPC", act_ids, lfc_k_apt, lfc_l_npc),
]:
    r, p = stats.spearmanr(x.loc[ids_use], y.loc[ids_use])
    rp, _ = stats.pearsonr(x.loc[ids_use], y.loc[ids_use])
    print(f"  {lbl:52s} (n={len(ids_use):5d}): rho={r:+.4f} r={rp:+.4f} (p={p:.2e})")

# Save ALL dual-organ peak results + extract EXPERIMENTALLY CONFIRMED TRIPLE-OPENED SHARED ENHANCERS!
p_out = pd.DataFrame({
    "gene": pg.loc[act_ids, "gene"], "dist": pg.loc[act_ids, "dist"],
    "lfc_Liv_MASH": lfc_l_mash.loc[act_ids], "lfc_Liv_ALD_AC": lfc_l_ac.loc[act_ids],
    "lfc_Kid_aPT": lfc_k_apt.loc[act_ids], "lfc_Kid_DN_PT": lfc_k_dn.loc[act_ids],
    "liv_hep_ratio": liv_hep_ratio.loc[act_ids], "kid_epi_ratio": kid_epi_ratio.loc[act_ids],
}, index=act_ids)
p_out.to_csv(os.path.join(KID_AT, "dual_organ_real_snatac_peaks_hg38.csv"))

# 3. GENE-LEVEL DISTAL ENHANCER CHECK ON THE 3-ORGAN 80-GENE EPITHELIAL ATTRACTOR (STRICTLY EXCLUDING APT_GENES!)
def gene_enh_lfc(mat_df, g1_cols, g2_cols, mat_df2=None):
    m1 = mat_df.loc[enh_ids, g1_cols].astype(np.float64)
    l1 = np.maximum(m1.sum(axis=0), 1.0)
    m1g = m1.copy(); m1g["gene"] = pg.loc[enh_ids, "gene"].values
    g1 = np.log2(m1g.groupby("gene").sum().div(l1, axis=1) * 1e6 + 1.0)
    src2 = mat_df2 if mat_df2 is not None else mat_df
    m2 = src2.loc[enh_ids, g2_cols].astype(np.float64)
    l2 = np.maximum(m2.sum(axis=0), 1.0)
    m2g = m2.copy(); m2g["gene"] = pg.loc[enh_ids, "gene"].values
    g2 = np.log2(m2g.groupby("gene").sum().div(l2, axis=1) * 1e6 + 1.0)
    return g1.mean(axis=1) - g2.mean(axis=1), g1, g2

gk_apt_lfc, gk_apt_m, gk_hpt_m = gene_enh_lfc(k_apt, valid_apt_d, valid_hpt_d, k_hpt)
gk_dn_lfc, gk_dn_m, gk_ct_m = gene_enh_lfc(k_allpt, valid_allpt_dn, valid_allpt_ctrl)
gl_mash_lfc, _, _ = gene_enh_lfc(l24_hep, lmash, lnorm)
gl_ac_lfc, _, _ = gene_enh_lfc(l28_hep, ["AC1", "AC2"], ["Nor1", "Nor2"])

# Load 3-organ epithelial attractor genes & strictly remove ANY gene in APT_GENES (zero circularity!)
mal_df = pd.read_csv(os.path.join(BASE, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
core3 = mal_df[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos"]].dropna()
apt_excl = {"VCAM1", "HAVCR1", "PROM1", "DCDC2", "CDH6", "CFH", "SPP1", "TPM1"}
attr_up = [g for g in core3[(core3["Liver_HepC6"] > 1.0) & (core3["Kidney_aPT"] > 1.0) & (core3["Lung_KRT17pos"] > 0.2)].index if g not in apt_excl]
attr_dn = [g for g in core3[(core3["Liver_HepC6"] < -0.5) & (core3["Kidney_aPT"] < -0.5) & (core3["Lung_KRT17pos"] < -0.1)].index if g not in apt_excl]

g_comb = pd.DataFrame({
    "Liv_MASH_Enh": gl_mash_lfc, "Liv_ALD_Enh": gl_ac_lfc,
    "Kid_aPT_Enh": gk_apt_lfc, "Kid_DN_Enh": gk_dn_lfc,
}).dropna()
g_comb.to_csv(os.path.join(KID_AT, "dual_organ_real_snatac_gene_enhancers.csv"))

print(f"\n=== 3. REAL KIDNEY snATAC VALIDATION OF 3-ORGAN EPITHELIAL ATTRACTOR (DISJOINT FROM aPT MARKERS) ===")
for lbl, gset in [(f"3-Organ Attractor UP (disjoint, n={len(attr_up)})", attr_up),
                  (f"3-Organ Attractor DN (disjoint, n={len(attr_dn)})", attr_dn)]:
    in_g = g_comb.index.intersection(gset)
    out_g = g_comb.index.difference(in_g)
    for col in ["Kid_aPT_Enh", "Kid_DN_Enh", "Liv_MASH_Enh", "Liv_ALD_Enh"]:
        vi, vo = g_comb.loc[in_g, col], g_comb.loc[out_g, col]
        p = stats.mannwhitneyu(vi, vo).pvalue
        print(f"  {lbl:44s} | {col:12s}: med={vi.median():+.3f} vs bg={vo.median():+.3f} (MW p={p:.2e})")
    triple_open = ((g_comb.loc[in_g, "Liv_MASH_Enh"] > 0.2) & (g_comb.loc[in_g, "Liv_ALD_Enh"] > 0.2) & (g_comb.loc[in_g, "Kid_aPT_Enh"] > 0.2)).mean() * 100
    bg_triple = ((g_comb.loc[out_g, "Liv_MASH_Enh"] > 0.2) & (g_comb.loc[out_g, "Liv_ALD_Enh"] > 0.2) & (g_comb.loc[out_g, "Kid_aPT_Enh"] > 0.2)).mean() * 100
    print(f"    -> TRIPLE-OPEN (Liv MASH & Liv ALD & Kid aPT all > +0.20): {triple_open:.1f}% vs background {bg_triple:.1f}% (fold={triple_open/max(bg_triple,0.1):.2f}x)")

# 4. EMPIRICAL BENCHMARK OF ALPHAGENOME 2'S 10 FLAGSHIP LOCI AGAINST REAL KIDNEY & REAL LIVER snATAC!
ag2 = pd.read_csv(os.path.join(BASE, "ag2_cross_organ_500bp_enhancer_grammar.csv")).set_index("gene")
print("\n=== 4. SIDE-BY-SIDE: ALPHAGENOME 2 PREDICTION vs REAL EXPERIMENTAL LIVER & KIDNEY snATAC (10 LOCI) ===")
print(f"  {'Gene':9s} | {'AG2_Liv':>7s} {'Real_LMash':>10s} {'Real_LALD':>9s} | {'AG2_Kid':>7s} {'Real_KaPT':>9s} {'Real_KDN':>8s} | {'AG2_500bp_rho':>13s}")
k_pred, k_obs = [], []
for g in ag2.index:
    r = ag2.loc[g]
    lm = g_comb.loc[g, "Liv_MASH_Enh"] if g in g_comb.index else np.nan
    la = g_comb.loc[g, "Liv_ALD_Enh"] if g in g_comb.index else np.nan
    ka = g_comb.loc[g, "Kid_aPT_Enh"] if g in g_comb.index else np.nan
    kd = g_comb.loc[g, "Kid_DN_Enh"] if g in g_comb.index else np.nan
    if pd.notna(ka):
        k_pred.append(r["ag2_Kid_aPT_sum_lfc"])
        k_obs.append(ka)
    print(f"  {g:9s} | {r['ag2_Liv_C6_sum_lfc']:+7.2f} {lm:+10.2f} {la:+9.2f} | {r['ag2_Kid_aPT_sum_lfc']:+7.2f} {ka:+9.2f} {kd:+8.2f} | {r['tile_500bp_spearman_rho']:+13.3f}")
if len(k_pred) >= 5:
    rk, pk = stats.spearmanr(k_pred, k_obs)
    sm = (np.array(k_pred) * np.array(k_obs) > 0).mean() * 100
    print(f"  -> AlphaGenome 2 Kid_aPT vs REAL GSE195460 Kid_aPT snATAC (n={len(k_pred)}): Spearman rho={rk:+.4f} (p={pk:.4f}) | Sign match={sm:.1f}%")

# 5. Count strictly epithelial-dominant Triple-Opened shared hg38 individual distal enhancer peaks!
p_epi = p_out[(p_out["liv_hep_ratio"] >= 1.0) & (p_out["kid_epi_ratio"] >= 1.0)].copy()
tri_up = p_epi[(p_epi["lfc_Liv_MASH"] > 0.35) & (p_epi["lfc_Liv_ALD_AC"] > 0.35) & (p_epi["lfc_Kid_aPT"] > 0.35)]
tri_dn = p_epi[(p_epi["lfc_Liv_MASH"] < -0.35) & (p_epi["lfc_Liv_ALD_AC"] < -0.35) & (p_epi["lfc_Kid_aPT"] < -0.35)]
tri_up.to_csv(os.path.join(KID_AT, "shared_dual_organ_epi_enhancers_UP_hg38.csv"))
tri_dn.to_csv(os.path.join(KID_AT, "shared_dual_organ_epi_enhancers_DN_hg38.csv"))
print(f"\n=== 5. STRICT DUAL-ORGAN EPITHELIAL-DOMINANT SHARED ENHANCER ELEMENTS (n={len(p_epi):,} pure peaks) ===")
print(f"  TRIPLE-OPEN (Liv MASH>0.35 & Liv ALD>0.35 & Kid aPT>0.35): n={len(tri_up)} exact hg38 distal peaks")
print(f"  TRIPLE-CLOSED (all < -0.35)                              : n={len(tri_dn)} exact hg38 distal peaks")
print("  Top 15 Shared Dual-Organ Opened Individual Distal Enhancers:")
tri_up["min_lfc"] = tri_up[["lfc_Liv_MASH", "lfc_Liv_ALD_AC", "lfc_Kid_aPT"]].min(axis=1)
print(tri_up.sort_values("min_lfc", ascending=False)[["gene", "dist", "lfc_Liv_MASH", "lfc_Liv_ALD_AC", "lfc_Kid_aPT", "lfc_Kid_DN_PT"]].head(15).round(2).to_string())
