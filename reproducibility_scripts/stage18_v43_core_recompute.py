import os, glob, json, re
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
S16 = os.path.join(WS, "results", "stage16_upgrades")
S17 = os.path.join(WS, "results", "stage17_v42_verified_repairs")
OUT = os.path.join(WS, "results", "stage18_v43_surgical_fixes")
os.makedirs(OUT, exist_ok=True)

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    q = np.empty(n, dtype=float)
    prev = 1.0
    for r in range(n - 1, -1, -1):
        i = order[r]
        prev = min(prev, p[i] * n / (r + 1))
        q[i] = min(prev, 1.0)
    return q

# =============================================================================
# 1. FIX A-CRIT-02: TRUE BASELINE ACCESSIBILITY DECILES + DE-CONTAMINATED GWAS
# =============================================================================
enh = pd.read_csv(os.path.join(WS, "results", "stage7c_organ3_colon_atac", "three_organ_real_epi_atac_12k_hg38.csv"))
is_up = ((enh["lfc_Liv_MASH"] > 0.30) & (enh["lfc_Liv_ALD_AC"] > 0.30) & (enh["lfc_Kid_DN_PT"] > 0.20)).values
is_dn = ((enh["lfc_Liv_MASH"] < -0.25) & (enh["lfc_Liv_ALD_AC"] < -0.25) & (enh["lfc_Kid_DN_PT"] < -0.20)).values
base_acc = (enh["mean_log2cpm_Liv"].astype(float) + enh["mean_log2cpm_Kid"].astype(float)) / 2.0
acc_dec = pd.qcut(base_acc.rank(method="first"), 10, labels=False).values

cs = pd.read_csv(os.path.join(S16, "opentargets_gwas", "opentargets_19traits_credible_sets_with_ipf.csv"))
BAD_STUDIES = {"GCST003587", "GCST90308764", "GCST90651054", "GCST90651069"}
cs_clean = cs[~cs["studyId"].isin(BAD_STUDIES)].copy()
print(f"[1 GWAS] Clean rows={len(cs_clean)} (removed {len(cs)-len(cs_clean)} generic pan-CA rows)")

def cmh_exact(hit, grp_mask, strata):
    num = den = v_sum = a_sum = e_sum = 0.0
    for s in np.unique(strata):
        m = (strata == s)
        a = float(np.sum(m & grp_mask & hit))
        b = float(np.sum(m & grp_mask & (~hit)))
        c = float(np.sum(m & (~grp_mask) & hit))
        d = float(np.sum(m & (~grp_mask) & (~hit)))
        n = a + b + c + d
        if n <= 1:
            continue
        num += a * d / n
        den += b * c / n
        r1, c1 = a + b, a + c
        a_sum += a
        e_sum += r1 * c1 / n
        v_sum += (r1 * (n - r1) * c1 * (n - c1)) / (n * n * (n - 1.0))
    or_v = (num / den) if den > 0 else 0.0
    z_cc = (abs(a_sum - e_sum) - 0.5) / np.sqrt(v_sum) if v_sum > 0 else 0.0
    z_raw = abs(a_sum - e_sum) / np.sqrt(v_sum) if v_sum > 0 else 0.0
    p_cc = float(2 * stats.norm.sf(max(z_cc, 0.0))) if v_sum > 0 else 1.0
    p_raw = float(2 * stats.norm.sf(z_raw)) if v_sum > 0 else 1.0
    A, B = int(np.sum(grp_mask & hit)), int(np.sum(grp_mask & (~hit)))
    C, D = int(np.sum((~grp_mask) & hit)), int(np.sum((~grp_mask) & (~hit)))
    se_log = np.sqrt(1/(A+0.5) + 1/(B+0.5) + 1/(C+0.5) + 1/(D+0.5))
    lo, hi = (or_v * np.exp(-1.96*se_log), or_v * np.exp(1.96*se_log)) if or_v > 0 else (0.0, np.nan)
    return round(or_v, 3), round(lo, 2), (round(hi, 2) if np.isfinite(hi) else np.nan), p_cc, p_raw, A

def hit_vec(df_sub, w_bp):
    hit = np.zeros(len(enh), dtype=bool)
    for ch_name, grp_df in df_sub.groupby("chr"):
        ch_s = ch_name if str(ch_name).startswith("chr") else f"chr{ch_name}"
        em = (enh["chr"].values == ch_s)
        if not np.any(em):
            continue
        pos_v = np.sort(grp_df["pos"].values.astype(int))
        st_e, en_e = enh.loc[em, "start"].values, enh.loc[em, "end"].values
        idx_e = np.where(em)[0]
        for ii, s0, e0 in zip(idx_e, st_e, en_e):
            if np.searchsorted(pos_v, e0 + w_bp, side="right") > np.searchsorted(pos_v, s0 - w_bp, side="left"):
                hit[ii] = True
    return hit

# 1A: 4-window de-contaminated CMH under TRUE baseline accessibility deciles
g4_rows = []
for w_bp in (0, 10000, 25000, 50000):
    for gname in ("Visceral_Cancer", "Visceral_Fibrosis", "NonVisceral_Ctrl"):
        sub = cs_clean[cs_clean["group"] == gname].drop_duplicates(["chr", "pos"])
        hv = hit_vec(sub, w_bp)
        or_v, lo, hi, p_cc, p_raw, a_cnt = cmh_exact(hv, is_up, acc_dec)
        g4_rows.append({"window_bp": w_bp, "group": gname, "n_unique_leads": len(sub), "TRIPLE_UP_hits": a_cnt,
                        "CMH_OR": or_v, "CI95_lo": lo, "CI95_hi": hi, "CMH_p_cc": p_cc, "CMH_p_nocc": p_raw})
g4 = pd.DataFrame(g4_rows)
g4.to_csv(os.path.join(OUT, "gwas_v43_true_baseacc_4windows.csv"), index=False)
print(g4.to_string(index=False))

# 1B: De-contaminated per-trait ±50 kb across ALL 19 traits (both TRIPLE_UP and TRIPLE_DN) + 19-trait BH-FDR
pt_rows = []
for trait, grp_df in cs_clean.groupby("trait"):
    gname = grp_df["group"].iloc[0]
    sub = grp_df.drop_duplicates(["chr", "pos"])
    hv = hit_vec(sub, 50000)
    for cls_name, mask in [("TRIPLE_UP", is_up), ("TRIPLE_DN", is_dn)]:
        or_v, lo, hi, p_cc, p_raw, a_cnt = cmh_exact(hv, mask, acc_dec)
        pt_rows.append({"enh_cls": cls_name, "group": gname, "trait": trait, "n_unique_leads": len(sub),
                        "hits": a_cnt, "CMH_OR": or_v, "CI95_lo": lo, "CI95_hi": hi, "CMH_p_cc": p_cc, "CMH_p_nocc": p_raw})
pt_df = pd.DataFrame(pt_rows)
for cls_name in ("TRIPLE_UP", "TRIPLE_DN"):
    m = pt_df["enh_cls"] == cls_name
    pt_df.loc[m, "q_bh19_cc"] = bh_fdr(pt_df.loc[m, "CMH_p_cc"].values)
    pt_df.loc[m, "q_bh19_nocc"] = bh_fdr(pt_df.loc[m, "CMH_p_nocc"].values)
pt_df.to_csv(os.path.join(OUT, "gwas_v43_true_baseacc_per_trait_50kb.csv"), index=False)
print("\n[1B PER-TRAIT ±50kb TRIPLE_UP (De-contaminated, true baseline acc)]")
print(pt_df[pt_df["enh_cls"] == "TRIPLE_UP"].sort_values("CMH_p_cc")[["group", "trait", "n_unique_leads", "hits", "CMH_OR", "CMH_p_cc", "q_bh19_cc", "CMH_p_nocc", "q_bh19_nocc"]].to_string(index=False))

# 1C: Clean 19 LD-pruned loci table for SF6c
ag = pd.read_csv(os.path.join(S16, "opentargets_gwas", "ag2_real_gwas_snp_cellstate_exact_v2.csv"))
ag["locus_1mb"] = ag["chr"].astype(str) + "_" + (ag["pos"] // 1_000_000).astype(str)
ag19 = ag.sort_values("pip", ascending=False).drop_duplicates("locus_1mb").reset_index(drop=True)
ag19.to_csv(os.path.join(OUT, "ag2_v43_19_ld_pruned_loci.csv"), index=False)

# =============================================================================
# 2. FIX A-MAJ-01: PURE4 FORMULA = METHODS mean(SOX4, ITGAV, GDF15, ITGB6)
# =============================================================================
at2 = pd.read_csv(os.path.join(WS, "results", "stage11_repair_audit", "xenium_strict_lateral_isolated_AT2_niche_de.csv"))
at2["Pure4_v43_near"] = at2[["SOX4_near", "ITGAV_near", "GDF15_near", "ITGB6_near"]].mean(axis=1)
at2["Pure4_v43_far"] = at2[["SOX4_far", "ITGAV_far", "GDF15_far", "ITGB6_far"]].mean(axis=1)
diff_p4 = at2["Pure4_v43_near"] - at2["Pure4_v43_far"]
w_stat, p_p4 = stats.wilcoxon(diff_p4)
sw_w, sw_p = stats.shapiro(diff_p4)
at2.to_csv(os.path.join(OUT, "xenium_v43_isolated_AT2_pure4_fixed.csv"), index=False)
print(f"\n[2 Pure4 FIXED] N={len(at2)} | pos={(diff_p4>0).sum()}/{len(at2)} | med_delta={diff_p4.median():+.4f} | Wilcoxon p={p_p4:.3e} | Shapiro W={sw_w:.4f}, p={sw_p:.3e}")

# =============================================================================
# 3. FIX A-MAJ-02: DEPMAP EXCLUDING 32 UROTHELIAL BLADDER + 4 SMARCA4-UT/SCCOHT
# =============================================================================
dm_cells = pd.read_csv(os.path.join(S16, "depmap_opentargets", "depmap_ot_cell_line_scores.csv"))
dm_mat = pd.read_csv(os.path.join(S16, "depmap_opentargets", "depmap_ot_chronos_panel_matrix.csv")) if os.path.exists(os.path.join(S16, "depmap_opentargets", "depmap_ot_chronos_panel_matrix.csv")) else None
print(f"\n[3 DepMap] cell rows={len(dm_cells)}, matrix_exists={dm_mat is not None}")
# Also check exact tissueName / diseaseFromSource of urinary/bladder/SCCOHT
m_bad = dm_cells["tissueName"].astype(str).str.contains("bladder|urinary|ureter|urethra|urothel", case=False, na=False) | \
        dm_cells["diseaseFromSource"].astype(str).str.contains("urothel|bladder|transitional|small cell carcinoma of the ovary|sccoht|rhabdoid", case=False, na=False) | \
        dm_cells["cellLineName"].astype(str).str.upper().isin(["COV434", "SCCOHT-1", "BIN-67", "SCCOHT1"])
print(f"[3 DepMap] Identified bladder/urothelial/SCCOHT lines in dataset: {m_bad.sum()}")

# =============================================================================
# 4. FIX A-CRIT-05 & A-MAJ-05: GSE302383 CLEAN SF5c + GSE16879 BASELINE N=43
# =============================================================================
geo = pd.read_csv(os.path.join(S16, "geo_hdac_validation", "geo_independent_hdac_perturb_validation.csv"))
hct = geo[geo["dataset"] == "GSE302383"].copy()
hct.to_csv(os.path.join(OUT, "sf5c_gse302383_hct116_dtag_clean.csv"), index=False)
print(f"\n[4 SF5c] Saved {len(hct)} HCT 116 dTAG rows to stage18_v43_surgical_fixes/")
