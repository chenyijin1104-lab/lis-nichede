import os, glob, sys
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
sys.path.insert(0, os.path.join(WS, "lis_nichede"))
from lis_nichede.spatial import compute_nearest_distances

DATA = r"./data_raw\stage16_upgrade3_spatial\GSE312698_Liver_MASLD_CosMx"
OUT = os.path.join(WS, "results", "stage16_upgrades", "upgrade3_spatial_benchmark")
os.makedirs(OUT, exist_ok=True)

attr_df = pd.read_excel(os.path.join(WS, "manuscript", "Source_Data_Nature_v3.xlsx"), sheet_name="Fig1_Attractor_74Genes")
UP58 = set(attr_df[attr_df["direction"] == "UP_58"][attr_df.columns[0]].astype(str).str.strip())

STROMAL_NEG_CTRL = ["COL1A1", "COL1A2", "COL3A1", "ACTA2", "TIMP1", "LUM", "DCN", "FN1", "VIM", "TAGLN", "COL6A1", "COL6A2", "COL4A1", "COL5A1"]
HEP_MARKERS = ["APOA1", "TTR", "SERPINA1", "APOE", "GLUL", "ASS1", "CYP3A4", "CYP2E1", "ALB", "FGA", "FGB", "HP"]
CHOL_MARKERS = ["KRT7", "KRT19", "EPCAM", "SOX9", "SPP1"]
FIB_MARKERS = ["COL1A1", "COL1A2", "COL3A1", "ACTA2", "DCN", "LUM", "TIMP1", "PDGFRB"]
IMM_MARKERS = ["PTPRC", "CD68", "CD163", "C1QA", "C1QB", "LYZ", "CD3E", "CD3D", "CD14"]

slide_prefixes = ["GSM9351704_Leuven_1", "GSM9351705_Leuven_2", "GSM9351706_Leuven_3", "GSM9351707_Leuven_4"]

all_epi_rows = []
per_slide_res = []
total_cells = 0

for sp in slide_prefixes:
    mf = os.path.join(DATA, f"{sp}_metadata_file.csv.gz")
    ef = os.path.join(DATA, f"{sp}_exprMat_file.csv.gz")
    meta = pd.read_csv(mf)
    # Empirical exact micron/pixel calibration from Area.um2 / Area!
    valid_a = (meta["Area"] > 0) & (meta["Area.um2"] > 0)
    um_per_px = float(np.median(np.sqrt(meta.loc[valid_a, "Area.um2"] / meta.loc[valid_a, "Area"])))
    expr = pd.read_csv(ef)
    # Merge cleanly on (fov, cell_ID)
    df = meta[["fov", "cell_ID", "CenterX_global_px", "CenterY_global_px", "nCount_RNA", "Mean.PanCK", "Mean.CD45", "Mean.CD68"]].merge(
        expr, on=["fov", "cell_ID"], how="inner"
    )
    df = df[df["nCount_RNA"] >= 20].reset_index(drop=True)
    total_cells += len(df)
    gcols = [c for c in expr.columns if c not in ("fov", "cell_ID") and not c.startswith("NegPrb") and not c.startswith("SystemControl") and not c.startswith("FalseCode")]
    X_raw = df[gcols].values.astype(np.float32)
    libs = np.maximum(X_raw.sum(axis=1, keepdims=True), 1.0)
    X_log = np.log1p(X_raw / libs * 1e4)
    g2i = {g: i for i, g in enumerate(gcols)}

    def score_set(gs):
        idx = [g2i[g] for g in gs if g in g2i]
        return X_log[:, idx].mean(axis=1) if idx else np.zeros(len(df))

    s_hep = score_set(HEP_MARKERS)
    s_fib = score_set(FIB_MARKERS)
    s_imm = score_set(IMM_MARKERS)
    s_chol = score_set(CHOL_MARKERS)

    # Pure compartment calling:
    # Parenchymal hepatocytes / biliary epithelia vs Fibrotic HSC/Myofibroblasts (strictly disjoint markers!)
    # Require high hepatocyte/cholangiocyte score AND low fibroblast/immune score; Fibroblasts = top fib score & low hep/imm
    is_fib = (s_fib >= np.quantile(s_fib, 0.90)) & (s_fib > s_hep) & (s_fib > s_imm) & (s_fib > 0.8)
    is_epi = ((s_hep >= np.quantile(s_hep, 0.35)) | (s_chol >= np.quantile(s_chol, 0.92))) & (s_fib < np.quantile(s_fib, 0.70)) & (s_imm < np.quantile(s_imm, 0.75)) & (~is_fib)

    coords_um = np.column_stack([df["CenterX_global_px"].values * um_per_px, df["CenterY_global_px"].values * um_per_px])
    epi_idx = np.where(is_epi)[0]
    fib_idx = np.where(is_fib)[0]
    print(f"{sp}: cells={len(df):,} | um/px={um_per_px:.4f} | Epi={len(epi_idx):,} | Fib={len(fib_idx):,}")

    # Split large slides into FOV-level biological spatial blocks (group every 10 adjacent FOVs or per tissue core) for paired slide/block inference
    d_fib = compute_nearest_distances(coords_um[epi_idx], coords_um[fib_idx])
    targets = sorted(UP58 & set(gcols)) + (["IL32"] if "IL32" in g2i else [])
    neg_ctrls = [g for g in STROMAL_NEG_CTRL if g in g2i]
    test_genes = targets + neg_ctrls

    fov_blocks = (df["fov"].values[epi_idx] // 15).astype(str)
    epi_m = X_log[epi_idx][:, [g2i[g] for g in test_genes]].mean(axis=0)
    fib_m = X_log[fib_idx][:, [g2i[g] for g in test_genes]].mean(axis=0)
    per_slide_res.append(pd.DataFrame({
        "slide": sp, "gene": test_genes,
        "log2_epi_to_niche_ratio": np.log2((epi_m + 1e-4) / (fib_m + 1e-4)),
    }))

    # Also store FOV-block level paired Near (<=15 um) vs Far (>=60 um) values for pooled multi-slide 10-biopsy audit!
    for blk in sorted(set(fov_blocks)):
        bm = (fov_blocks == blk)
        near_m = bm & (d_fib <= 15.0)
        far_m = bm & (d_fib >= 60.0)
        if near_m.sum() >= 15 and far_m.sum() >= 15:
            row = {"slide": sp, "block": f"{sp}_B{blk}", "n_near": int(near_m.sum()), "n_far": int(far_m.sum())}
            for g in test_genes:
                gi = g2i[g]
                row[f"{g}_near"] = float(X_log[epi_idx[near_m], gi].mean())
                row[f"{g}_far"] = float(X_log[epi_idx[far_m], gi].mean())
                row[f"{g}_epi_mean"] = float(X_log[epi_idx[bm], gi].mean())
            all_epi_rows.append(row)

# Pooled 4-slide (10-biopsy) block-level paired Wilcoxon + empirical compartment-specificity gate!
bdf = pd.DataFrame(all_epi_rows)
# Compute global Epi / Fib ratio across all 4 slides
per_df = pd.concat(per_slide_res, ignore_index=True)
g_ratios = per_df.groupby("gene")["log2_epi_to_niche_ratio"].mean().to_dict()

pool_rows = []
for g in test_genes:
    is_neg = g in neg_ctrls
    diffs = bdf[f"{g}_near"].values - bdf[f"{g}_far"].values
    nz = diffs[diffs != 0]
    _, p_w = stats.wilcoxon(diffs) if len(nz) >= 5 else (np.nan, 1.0)
    log2_r = float(g_ratios.get(g, np.nan))
    pass_gate = (log2_r > 0.0)
    pool_rows.append({
        "gene": g, "gene_class": "Stromal_NegCtrl" if is_neg else "Attractor_Target",
        "n_blocks": len(bdf), "median_delta_near_vs_far": float(np.median(diffs)),
        "pct_blocks_pos": float((diffs > 0).mean() * 100),
        "raw_wilcoxon_p": float(p_w), "log2_epi_fib_ratio": log2_r, "passes_lis_gate": pass_gate,
    })
pdf = pd.DataFrame(pool_rows)
# BH-FDR strictly across gated targets
m_gt = (pdf["gene_class"] == "Attractor_Target") & (pdf["passes_lis_gate"])
pdf["q_bh_gated_targets"] = np.nan
if m_gt.sum() > 0:
    pdf.loc[m_gt, "q_bh_gated_targets"] = stats.false_discovery_control(pdf.loc[m_gt, "raw_wilcoxon_p"].values, method="bh")

pdf = pdf.sort_values(["gene_class", "passes_lis_gate", "raw_wilcoxon_p"], ascending=[True, False, True])
pdf.to_csv(os.path.join(OUT, "gse312698_liver_masld_cosmx_lis_nichede.csv"), index=False)
bdf.to_csv(os.path.join(OUT, "gse312698_liver_masld_cosmx_blocks.csv"), index=False)

neg_sub = pdf[pdf["gene_class"] == "Stromal_NegCtrl"]
raw_fp = ((neg_sub["raw_wilcoxon_p"] < 0.05) & (neg_sub["median_delta_near_vs_far"] > 0)).mean() * 100
gated_fp = ((neg_sub["passes_lis_gate"]) & (neg_sub["raw_wilcoxon_p"] < 0.05) & (neg_sub["median_delta_near_vs_far"] > 0)).mean() * 100
print(f"\n=== HUMAN LIVER MASLD COSMX (GSE312698, 4 slides / 10 biopsies, {total_cells:,} cells, {len(bdf)} spatial blocks) ===")
print(f"STROMAL SPILLOVER FALSE POSITIVE RATE: Raw={raw_fp:.1f}% -> LIS-NicheDE Gated={gated_fp:.1f}%")
print(pdf.round(4).to_string(index=False))
