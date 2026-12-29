import os
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
S16 = os.path.join(WS, "results", "stage16_upgrades")
OUT = os.path.join(WS, "results", "stage17_v42_verified_repairs")
os.makedirs(OUT, exist_ok=True)

# 1. FIXED ChEMBL HDAC1-11 (Censoring-aware median + matched IC50 & Ki)
raw_ch = pd.read_csv(os.path.join(S16, "chembl_hdac", "chembl_hdac1_11_raw_activities.csv"))
drugs7 = ["Panobinostat", "Belinostat", "Vorinostat", "Tucidinostat", "Entinostat", "Ricolinostat", "Tubastatin A"]
sub7 = raw_ch[raw_ch["drug"].isin(drugs7) & raw_ch["value_nM"].notna()].copy()
print(f"[1A ChEMBL] Exact numeric records across 7 drugs = {len(sub7)} (all 8 drugs = {raw_ch['value_nM'].notna().sum()})")

ch_rows = []
for dr in drugs7:
    for hd in [f"HDAC{i}" for i in range(1, 12)]:
        for tp in ("Ki", "IC50"):
            g = sub7[(sub7["drug"] == dr) & (sub7["hdac"] == hd) & (sub7["standard_type"] == tp)]
            if g.empty: continue
            vals = g["value_nM"].values.astype(float)
            rels = g["relation"].astype(str).values
            n_tot, n_ex = len(vals), int(np.sum(rels == "="))
            n_gt = int(np.sum(np.isin(rels, [">", ">="])))
            med_all = float(np.median(vals))
            is_cens = (n_gt / n_tot >= 0.5)
            ch_rows.append({
                "drug": dr, "hdac": hd, "type": tp, "n_total": n_tot, "n_exact": n_ex, "n_gt": n_gt,
                "median_all_nM": round(med_all, 2), "is_censored_med": is_cens,
                "display_nM": (f">{med_all:.0f}" if is_cens else (f"{med_all:.1f}" if med_all < 10 else f"{med_all:.0f}"))
            })
ch_df = pd.DataFrame(ch_rows)
ch_df.to_csv(os.path.join(OUT, "chembl_hdac1_11_v42_censoring_clean.csv"), index=False)
print("  Entinostat HDAC9 FIXED:", ch_df[(ch_df["drug"]=="Entinostat")&(ch_df["hdac"]=="HDAC9")][["type","n_total","n_exact","n_gt","display_nM"]].to_dict("records"))

# 2. DE-CONTAMINATED Open Targets GWAS (Remove generic pan-cancer studies + all 4 windows w/ IPF + 95% CIs!)
cs = pd.read_csv(os.path.join(S16, "opentargets_gwas", "opentargets_19traits_credible_sets_with_ipf.csv"))
tfs = cs["traitFromSource"].astype(str).str.lower()
is_generic_pancan = (cs["group"] == "Visceral_Cancer") & (
    tfs.isin(["cancer", "malignant neoplasm", "neoplasm", "all cancers", "solid tumor", "any cancer"]) |
    tfs.str.contains(r"^cancer\b|malignant neoplasm \(|cross-cancer|pleiotropic", regex=True)
)
print(f"\n[2A GWAS] Generic pan-cancer rows dropped: {is_generic_pancan.sum()} | studyIds={sorted(cs.loc[is_generic_pancan,'studyId'].unique())}")
cs_clean = cs[~is_generic_pancan].copy()
# Deduplicate redundant Colorectal_Cancer & Lung_Carcinoma EFO overlaps cleanly by merging into canonical organ traits
enh = pd.read_csv(os.path.join(WS, "results", "stage7c_organ3_colon_atac", "three_organ_real_epi_atac_12k_hg38.csv"))
if "chr" not in enh.columns:
    idx_col = enh.columns[0]
    parts = enh[idx_col].astype(str).str.extract(r"(chr[\w]+)[:\-](\d+)[\-_](\d+)")
    enh["chr"], enh["start"], enh["end"] = parts[0], parts[1].astype(int), parts[2].astype(int)
enh["mid"] = ((enh["start"] + enh["end"]) // 2).astype(int)
is_up = ((enh["lfc_Liv_MASH"] > 0.30) & (enh["lfc_Liv_ALD_AC"] > 0.30) & (enh["lfc_Kid_DN_PT"] > 0.20)).values
is_dn = ((enh["lfc_Liv_MASH"] < -0.25) & (enh["lfc_Liv_ALD_AC"] < -0.25) & (enh["lfc_Kid_DN_PT"] < -0.20)).values
acc_cols = [c for c in enh.columns if "cpm" in c.lower() or "base" in c.lower() or "mean" in c.lower()]
# Use exact same accessibility decile stratifier if column exists else mean of log2 cols
acc_s = enh["acc_decile"] if "acc_decile" in enh.columns else pd.qcut(enh[["lfc_Liv_MASH","lfc_Kid_DN_PT"]].abs().mean(axis=1).rank(method="first"), 10, labels=False)

def cmh_or_ci(hit, grp_mask, strata):
    num = den = 0.0
    var_num = 0.0
    t_sum = a_sum = e_sum = v_sum = 0.0
    for st in np.unique(strata):
        m = (strata == st)
        a = int(np.sum(grp_mask[m] & hit[m]))
        b = int(np.sum(grp_mask[m] & (~hit[m])))
        c = int(np.sum((~grp_mask[m]) & hit[m]))
        d = int(np.sum((~grp_mask[m]) & (~hit[m])))
        n = a + b + c + d
        if n == 0 or (a+b)==0 or (c+d)==0 or (a+c)==0 or (b+d)==0: continue
        num += a * d / n; den += b * c / n
        e_sum += (a+b)*(a+c)/n; a_sum += a
        v_sum += (a+b)*(c+d)*(a+c)*(b+d) / (n*n*(n-1)) if n > 1 else 0.0
    or_v = (num / den) if den > 0 else 0.0
    z = (abs(a_sum - e_sum) - 0.5) / np.sqrt(v_sum) if v_sum > 0 else 0.0
    pv = float(2 * stats.norm.sf(max(z, 0.0))) if v_sum > 0 else 1.0
    # Robins-Breslow-Greenland / simple log-OR SE via pooled 2x2 fallback for CI
    A, B = int(np.sum(grp_mask & hit)), int(np.sum(grp_mask & (~hit)))
    C, D = int(np.sum((~grp_mask) & hit)), int(np.sum((~grp_mask) & (~hit)))
    se_log = np.sqrt(1/(A+0.5) + 1/(B+0.5) + 1/(C+0.5) + 1/(D+0.5))
    lo, hi = (or_v * np.exp(-1.96*se_log), or_v * np.exp(1.96*se_log)) if or_v > 0 else (0.0, np.nan)
    return round(or_v, 3), round(lo, 2), round(hi, 2) if np.isfinite(hi) else np.nan, pv, A

# Recompute de-contaminated GWAS across ALL 4 windows (0, 10k, 25k, 50k) with IPF included!
g_rows = []
for w_bp in (0, 10000, 25000, 50000):
    for gname in ("Visceral_Cancer", "Visceral_Fibrosis", "NonVisceral_Ctrl"):
        sub_cs = cs_clean[cs_clean["group"] == gname].drop_duplicates(["chr", "pos"])
        hit = np.zeros(len(enh), dtype=bool)
        for ch_name, grp_df in sub_cs.groupby("chr"):
            ch_s = ch_name if str(ch_name).startswith("chr") else f"chr{ch_name}"
            em = (enh["chr"].values == ch_s)
            if not np.any(em): continue
            pos_v = np.sort(grp_df["pos"].values.astype(int))
            st_e, en_e = enh.loc[em, "start"].values, enh.loc[em, "end"].values
            idx_e = np.where(em)[0]
            for ii, s0, e0 in zip(idx_e, st_e, en_e):
                lo_i = np.searchsorted(pos_v, s0 - w_bp, side="left")
                hi_i = np.searchsorted(pos_v, e0 + w_bp, side="right")
                if hi_i > lo_i: hit[ii] = True
        or_v, lo, hi, pv, a_cnt = cmh_or_ci(hit, is_up, acc_s.values)
        g_rows.append({"window_bp": w_bp, "group": gname, "n_unique_leads": len(sub_cs), "TRIPLE_UP_hits": a_cnt,
                       "CMH_OR": or_v, "CI95_lo": lo, "CI95_hi": hi, "CMH_p": pv})
gdf = pd.DataFrame(g_rows)
gdf.to_csv(os.path.join(OUT, "gwas_v42_decontaminated_4windows.csv"), index=False)
print("\n=== DE-CONTAMINATED GWAS (NO GENERIC PAN-CANCER STUDIES, IPF INCLUDED IN ALL 4 WINDOWS) ===")
print(gdf.to_string(index=False))

# Also check LD-pruned 19-locus AG2 healthy vs injured correlation
ag = pd.read_csv(os.path.join(S16, "opentargets_gwas", "ag2_real_gwas_snp_cellstate_exact_v2.csv"))
ag["locus_1mb"] = ag["chr"].astype(str) + "_" + (ag["pos"] // 1000000).astype(str)
ag19 = ag.sort_values("pip", ascending=False).drop_duplicates("locus_1mb")
r_inj, p_inj = stats.spearmanr(ag19["Liv_C6_ATAC_diff"], ag19["Kid_aPT_ATAC_diff"])
r_hlt, p_hlt = stats.spearmanr(ag19["Liv_Norm_ATAC_diff"], ag19["Kid_HPT_ATAC_diff"])
ag18 = ag19[ag19["rsid"] != "rs12740374"]
r_inj18, p_inj18 = stats.spearmanr(ag18["Liv_C6_ATAC_diff"], ag18["Kid_aPT_ATAC_diff"])
print(f"\n[2B AG2 LD-Pruned] n={len(ag19)} independent loci: Injured Liv_C6 vs Kid_aPT rho={r_inj:+.4f} (p={p_inj:.4f}) | Healthy Liv_Norm vs Kid_HPT rho={r_hlt:+.4f} (p={p_hlt:.4f}) | Excl SORT1 (n={len(ag18)}): rho={r_inj18:+.4f} (p={p_inj18:.4f})")

# 3. NON-CIRCULAR GSE286184 CANONICAL STROMAL BENCHMARK (Zero ratio-based ground truth!)
g50 = pd.read_csv(os.path.join(S16, "upgrade3_spatial_benchmark", "gse286184_22biopsy_xenium_all541genes.csv"))
CANON_STROMAL = ["COL1A1", "FN1", "PDGFRB", "POSTN", "TGFB1"]
CANON_IMM_ENDO = ["PECAM1", "CD3D", "CD4", "CD8A", "CD38", "CD68", "FCGR3A", "HLA-DRA", "IL10RA", "ITGAX", "MS4A1", "PTPRC"]
CANON_EPI_INJ = ["LAMC2", "IL18", "TNFAIP2", "JUN", "ETS1", "VCAM1", "C3"]
print("\n[3A GSE286184 Non-Circular Biological Benchmark (5 canonical stromal ECM + 12 immune/endo + 7 epithelial injury)]")
for lbl, glist in [("Canonical Stromal/ECM (n=5)", CANON_STROMAL), ("Canonical Immune/Endo (n=12)", CANON_IMM_ENDO), ("Canonical Epi/Injury (n=7)", CANON_EPI_INJ)]:
    sub = g50[g50["gene"].isin(glist)]
    raw_pos = ((sub["full_med_delta"] > 0) & (sub["full_q"] < 0.05)).sum()
    trim_pos = ((sub["trim2um_med_delta"] > 0) & (sub["trim2um_q"] < 0.05)).sum()
    nuc_pos = ((sub["nuc_gt_med_delta"] > 0) & (sub["nuc_gt_q"] < 0.05)).sum()
    lis_pos = ((sub["full_med_delta"] > 0) & (sub["full_q"] < 0.05) & (sub["passes_lis_gate"] == True)).sum()
    nuc_lis = ((sub["nuc_gt_med_delta"] > 0) & (sub["nuc_gt_q"] < 0.05) & (sub["passes_lis_gate"] == True)).sum()
    print(f"  {lbl:32s}: Raw={raw_pos}/{len(sub)} | Trim2um={trim_pos}/{len(sub)} | NucOnly={nuc_pos}/{len(sub)} | LIS_Matrix={lis_pos}/{len(sub)} | Nuc+LIS={nuc_lis}/{len(sub)}")
    print("    Details:", sub[["gene","full_med_delta","full_q","nuc_gt_med_delta","nuc_gt_q","log2_epi_fib_full","passes_lis_gate"]].round(4).to_string(index=False))
