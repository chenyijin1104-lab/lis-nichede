import os
import numpy as np
import pandas as pd
import anndata as ad
from scipy import stats
from scipy.spatial import cKDTree

H5_P = r"./data_raw\stage12_nature_upgrade_pilot\kidney_cosmx\GSE211785_slide0_annotated_iPTsubclusters.h5ad"
RES_OUT = r".\results\stage12_perturbseq_pilot"
os.makedirs(RES_OUT, exist_ok=True)
BASE_RES = r".\results"

u4_up = pd.read_csv(os.path.join(BASE_RES, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
u4_up = [g for g in u4_up if g not in ECM_BAN]

print("Loading Kidney CosMx 558,601 cells...", flush=True)
adata = ad.read_h5ad(H5_P)
obs = adata.obs.copy()
# Apply strict published CosMx QC flags!
qc = (obs["qcFlagsRNACounts"] == "Pass") & (obs["qcFlagsCellCounts"] == "Pass") & (obs["qcFlagsCellPropNeg"] == "Pass") & (obs["qcFlagsCellComplex"] == "Pass") & (obs["qcFlagsFOV"] == "Pass")
print(f"QC-filtered cells: {qc.sum():,} / {len(obs):,}", flush=True)
adata = adata[qc].copy()
obs = adata.obs.copy()

# Check exact units of spatial coordinates (x_slide_mm * 1000 = microns!)
xy_um = np.column_stack([obs["x_slide_mm"].astype(float).values * 1000.0, obs["y_slide_mm"].astype(float).values * 1000.0])
print(f"Spatial range (um): x=[{xy_um[:,0].min():.1f}, {xy_um[:,0].max():.1f}], y=[{xy_um[:,1].min():.1f}, {xy_um[:,1].max():.1f}]")

genes_present = [g for g in u4_up if g in adata.var_names]
# Compute per-cell expression of the 18 UP genes + check epithelial-vs-fibroblast specificity inside THIS CosMx slide!
X_sub = adata[:, genes_present].X
X_sub = X_sub.toarray() if hasattr(X_sub, "toarray") else np.asarray(X_sub, dtype=np.float32)
# Normalize by cell total counts (log1p(CP1000) for CosMx 1000-gene panel)
tot = np.maximum(obs["nCount_RNA"].astype(float).values, 1.0)
X_norm = np.log1p(X_sub / tot[:, None] * 1000.0)
df_g = pd.DataFrame(X_norm, columns=genes_present, index=obs.index)

ct = obs["cellType_CosMx_1"].astype(str).values
pt_m = (ct == "PT")
ipt_m = (ct == "iPT")
fb_m = (ct == "Fibro")
imm_m = (ct == "Immune")

print("\n=== 1. EPITHELIAL-VS-FIBROBLAST SPECIFICITY IN KIDNEY COSMX (18 OVERLAPPING 58-UP GENES) ===")
epi_only = []
for g in genes_present:
    m_ipt = df_g.loc[ipt_m, g].mean()
    m_pt = df_g.loc[pt_m, g].mean()
    m_fb = df_g.loc[fb_m, g].mean()
    m_imm = df_g.loc[imm_m, g].mean()
    ratio = m_ipt / max(m_fb, 1e-5)
    print(f"  {g:10s}: iPT={m_ipt:.4f} | PT={m_pt:.4f} | Fibro={m_fb:.4f} | Immune={m_imm:.4f} | iPT/Fibro={ratio:5.2f}x | iPT/PT={m_ipt/max(m_pt,1e-5):5.2f}x")
    if ratio >= 2.0 and m_ipt > m_pt * 1.2:
        epi_only.append(g)
print(f"  Strict Kidney CosMx epi-enriched iPT markers (iPT/Fibro>=2x & iPT>1.2x PT): {epi_only}")

# 2. Sample-level & FOV-level physical proximity (<=30 um to Fibro, <=50 um Fibro+Immune triad) & Lateral-Isolated PT Niche-DE!
for samp in obs["sample"].unique():
    sm = (obs["sample"] == samp).values
    s_ct = ct[sm]
    s_xy = xy_um[sm]
    s_fov = obs["fov"].values[sm]
    s_df = df_g.iloc[sm]
    s_type = obs.loc[sm, "type"].iloc[0]

    # Distance to Fibro, Immune, iPT
    fb_xy = s_xy[s_ct == "Fibro"]
    imm_xy = s_xy[s_ct == "Immune"]
    ipt_xy = s_xy[s_ct == "iPT"]
    d_fb, _ = cKDTree(fb_xy).query(s_xy, k=1)
    d_imm, _ = cKDTree(imm_xy).query(s_xy, k=1)
    d_ipt, _ = cKDTree(ipt_xy).query(s_xy, k=1) if len(ipt_xy) > 0 else (np.full(len(s_xy), 9999.0), None)

    is_pt = (s_ct == "PT")
    is_ipt = (s_ct == "iPT")
    print(f"\n=== 2. SAMPLE {samp} ({s_type}, QC cells={sm.sum():,}, PT={is_pt.sum():,}, iPT={is_ipt.sum():,}, Fibro={(s_ct=='Fibro').sum():,}) ===")
    print(f"  Median dist to Fibro: iPT={np.median(d_fb[is_ipt]):.1f} um vs PT={np.median(d_fb[is_pt]):.1f} um")
    print(f"  <=30 um from Fibro:   iPT={100*(d_fb[is_ipt]<=30).mean():.1f}% vs PT={100*(d_fb[is_pt]<=30).mean():.1f}% ({(d_fb[is_ipt]<=30).mean()/max((d_fb[is_pt]<=30).mean(),1e-5):.2f}x)")
    print(f"  <=50 um Fibro+Immune: iPT={100*((d_fb[is_ipt]<=50)&(d_imm[is_ipt]<=50)).mean():.1f}% vs PT={100*((d_fb[is_pt]<=50)&(d_imm[is_pt]<=50)).mean():.1f}%")

    # FOV-level paired test (avoiding cell-level pseudoreplication; note N=1 donor per slide, FOVs are spatial tiles!)
    fov_rows = []
    use_g = epi_only if epi_only else ["ITGB6", "ITGAV", "SOX4", "GDF15", "KRT7", "MMP7"]
    use_g = [g for g in use_g if g in s_df.columns]
    score_all = s_df[use_g].mean(axis=1).values
    for fv in np.unique(s_fov):
        fm = (s_fov == fv)
        f_ipt = fm & is_ipt
        f_pt = fm & is_pt
        # Lateral-isolated PT: strictly >30 um from ANY iPT AND >20 um from ANY Immune!
        iso_pt = f_pt & (d_ipt > 30.0) & (d_imm > 20.0)
        near_pt = iso_pt & (d_fb <= 30.0)
        far_pt = iso_pt & (d_fb > 60.0)
        row = {"sample": samp, "type": s_type, "fov": fv,
               "pct_iPT_near30": 100 * (d_fb[f_ipt] <= 30).mean() if f_ipt.sum() >= 5 else np.nan,
               "pct_PT_near30": 100 * (d_fb[f_pt] <= 30).mean() if f_pt.sum() >= 10 else np.nan,
               "isoPT_near_score": score_all[near_pt].mean() if near_pt.sum() >= 5 else np.nan,
               "isoPT_far_score": score_all[far_pt].mean() if far_pt.sum() >= 5 else np.nan}
        for g in ["ITGB6", "ITGAV", "SOX4", "GDF15", "KRT7", "MMP7", "SERPINE1"]:
            if g in s_df.columns:
                row[f"{g}_near"] = s_df[g].values[near_pt].mean() if near_pt.sum() >= 5 else np.nan
                row[f"{g}_far"] = s_df[g].values[far_pt].mean() if far_pt.sum() >= 5 else np.nan
        fov_rows.append(row)
    fdf = pd.DataFrame(fov_rows)
    fdf.to_csv(os.path.join(RES_OUT, f"kidney_cosmx_{samp}_fov_spatial.csv"), index=False)
    c1 = fdf.dropna(subset=["pct_iPT_near30", "pct_PT_near30"])
    if len(c1) >= 5:
        pw1 = stats.wilcoxon(c1["pct_iPT_near30"], c1["pct_PT_near30"]).pvalue
        print(f"  FOV-paired <=30um Fibro (n={len(c1)} FOVs): iPT med={c1['pct_iPT_near30'].median():.1f}% vs PT med={c1['pct_PT_near30'].median():.1f}%, up={(c1['pct_iPT_near30']>c1['pct_PT_near30']).sum()}/{len(c1)}, p={pw1:.2e}")
    c2 = fdf.dropna(subset=["isoPT_near_score", "isoPT_far_score"])
    if len(c2) >= 5:
        pw2 = stats.wilcoxon(c2["isoPT_near_score"], c2["isoPT_far_score"]).pvalue
        print(f"  FOV-paired LATERAL-ISOLATED PT (>30um iPT & >20um Imm, n={len(c2)} FOVs, genes={use_g}):")
        print(f"    Composite: near={c2['isoPT_near_score'].median():.4f} vs far={c2['isoPT_far_score'].median():.4f}, up={(c2['isoPT_near_score']>c2['isoPT_far_score']).sum()}/{len(c2)}, p={pw2:.2e}")
        for g in ["ITGB6", "ITGAV", "SOX4", "GDF15", "KRT7", "MMP7", "SERPINE1"]:
            if f"{g}_near" in c2.columns:
                subg = c2.dropna(subset=[f"{g}_near", f"{g}_far"])
                if len(subg) >= 5 and (subg[f"{g}_near"] != subg[f"{g}_far"]).any():
                    pg = stats.wilcoxon(subg[f"{g}_near"], subg[f"{g}_far"]).pvalue
                    print(f"    {g:8s}: near={subg[f'{g}_near'].median():.4f} vs far={subg[f'{g}_far'].median():.4f}, up={(subg[f'{g}_near']>subg[f'{g}_far']).sum()}/{len(subg)}, p={pg:.2e}")
