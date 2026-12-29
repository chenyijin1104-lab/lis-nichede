"""Authentic Multi-Organ Subcellular Spatial Benchmark for LIS-NicheDE:
Evaluates False-Positive Stromal Spillover Rate vs True Epithelial-Intrinsic Signal Recovery
comparing:
  M1_Naive_AllEpi  vs  M2_NormalEpi_NoIso  vs  M3_LIS_NicheDE
on authentic human subcellular spatial data:
  1. Human Kidney CosMx (GSE211785, 462,342 QC cells: HK2844 Disease vs HK3039 Healthy Neg-Control)
  2. Human Colon Crohn Xenium (GSE289496, 474,940 QC cells across 500-um spatial tiles)
"""
import gzip
import os
import sys
import anndata as ad
import numpy as np
import pandas as pd
from scipy.io import mmread

WS = r"."
sys.path.insert(0, os.path.join(WS, "lis_nichede"))
from lis_nichede.spatial import run_paired_niche_de

OUT = os.path.join(WS, "results", "stage13_lis_nichede_benchmark")
os.makedirs(OUT, exist_ok=True)
U4_UP = sorted(pd.read_csv(os.path.join(WS, "results/colon_ibd_gse214695/universal_4organ_epi_attractor_UP.csv"), index_col=0).index)
STROMAL_NEG_CTRL = ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "POSTN", "FAP", "ACTA2", "FN1", "TIMP1", "VIM", "TAGLN"]


def bench_kidney_cosmx():
    p_h5 = r"./data_raw\stage12_nature_upgrade_pilot\kidney_cosmx\GSE211785_slide0_annotated_iPTsubclusters.h5ad"
    if not os.path.exists(p_h5):
        print("Kidney CosMx h5ad missing:", p_h5)
        return []
    print("[BENCH 1] Loading Kidney CosMx (GSE211785)...", flush=True)
    adata = ad.read_h5ad(p_h5)
    obs = adata.obs.copy()
    qc = (obs["qcFlagsRNACounts"] == "Pass") & (obs["qcFlagsCellCounts"] == "Pass") & (obs["qcFlagsCellPropNeg"] == "Pass") & (obs["qcFlagsCellComplex"] == "Pass") & (obs["qcFlagsFOV"] == "Pass")
    adata = adata[qc].copy()
    obs = adata.obs.copy()
    vnames = [str(g).upper() for g in adata.var_names]
    vmap = {g: i for i, g in enumerate(vnames)}
    keep_genes = [g for g in (U4_UP + STROMAL_NEG_CTRL) if g in vmap]
    keep_idx = [vmap[g] for g in keep_genes]
    X = adata.X[:, keep_idx]
    if hasattr(X, "toarray"):
        X = X.toarray()
    tot = np.maximum(obs["nCount_RNA"].astype(float).values, 1.0)
    X_norm = np.log1p(np.asarray(X, dtype=np.float32) / tot[:, None] * 1000.0)
    expr_all = pd.DataFrame(X_norm, columns=keep_genes)

    samp_col, ct_col, fov_col = "sample", "cellType_CosMx_1", "fov"
    meta = obs[[samp_col, ct_col, fov_col, "x_slide_mm", "y_slide_mm"]].reset_index(drop=True).copy()
    meta["x_um"] = meta["x_slide_mm"].astype(np.float64) * 1000.0
    meta["y_um"] = meta["y_slide_mm"].astype(np.float64) * 1000.0
    print("  Samples:", obs[samp_col].value_counts().to_dict(), flush=True)

    res_dfs = []
    for samp_val in meta[samp_col].unique():
        m_s = (meta[samp_col] == samp_val).values
        sub_m = meta.loc[m_s].reset_index(drop=True)
        sub_e = expr_all.loc[m_s].reset_index(drop=True)
        ct_s = sub_m[ct_col].astype(str)
        pt_m = (ct_s == "PT").values
        ipt_m = ct_s.str.contains("iPT", case=False).values
        epi_m = pt_m | ipt_m
        fib_m = ct_s.str.contains("Fibro|Myofib|Pericyte", case=False).values
        imm_m = ct_s.str.contains("Immune|Macro|T_cell|B_cell|Mono|Myeloid|Neutro|Lymph", case=False).values
        print(f"  [{samp_val}] PT={pt_m.sum():,}, iPT={ipt_m.sum():,}, Fibro={fib_m.sum():,}, Imm={imm_m.sum():,}", flush=True)
        df_b = run_paired_niche_de(
            sub_e, sub_m, U4_UP, STROMAL_NEG_CTRL,
            unit_col=fov_col, xy_cols=("x_um", "y_um"),
            epi_mask=epi_m, normal_epi_mask=pt_m, lesion_epi_mask=ipt_m,
            niche_mask=fib_m, immune_mask=imm_m,
            organ=f"Kidney_CosMx_{samp_val}",
            r_near=30.0, r_far=60.0, r_lesion_excl=30.0, r_immune_excl=20.0,
            spillover_ratio_cap=1.0,
        )
        res_dfs.append(df_b)
    return res_dfs


def bench_colon_xenium():
    cdir = r"./data_raw\stage12_nature_upgrade_pilot\colon_xenium"
    f_cells = os.path.join(cdir, "GSM8803514_CD13_Inf_cells.csv.gz")
    f_mtx = os.path.join(cdir, "GSM8803514_CD13_Inf_matrix.mtx.gz")
    f_feat = os.path.join(cdir, "GSM8803514_CD13_Inf_features.tsv.gz")
    if not os.path.exists(f_cells):
        # Find exact filenames in folder
        for fn in os.listdir(cdir):
            if "cells.csv" in fn: f_cells = os.path.join(cdir, fn)
            elif "matrix.mtx" in fn: f_mtx = os.path.join(cdir, fn)
            elif "features.tsv" in fn: f_feat = os.path.join(cdir, fn)
    print(f"[BENCH 2] Loading Colon Crohn Xenium from {cdir}...", flush=True)
    cells = pd.read_csv(f_cells)
    with gzip.open(f_feat, "rt") as f:
        feats = [l.strip().split("\t")[1].upper() if "\t" in l else l.strip().upper() for l in f]
    mat = mmread(f_mtx).tocsc()
    fmap = {g: i for i, g in enumerate(feats)}
    need = sorted(set(U4_UP + STROMAL_NEG_CTRL + ["EPCAM", "CD68", "SPP1", "TREM2", "CD3E", "PTPRC"]) & set(fmap.keys()))
    sub = mat[[fmap[g] for g in need], :].toarray().T
    # Library-size normalize to log1p(CP100) for Xenium 475-gene panel
    tot = cells["transcript_counts"].values.astype(np.float64) if "transcript_counts" in cells.columns else np.asarray(mat.sum(axis=0)).ravel().astype(np.float64)
    qc = tot >= 20
    sub = sub[qc]
    cells = cells.loc[qc].reset_index(drop=True)
    tot = tot[qc]
    norm = np.log1p(sub / np.maximum(tot[:, None], 1.0) * 100.0)
    expr_df = pd.DataFrame(norm, columns=need)
    raw_df = pd.DataFrame(sub, columns=need)

    # Spatial 500-um grid tiles as pairing units
    cells["tile"] = (cells["x_centroid"] // 500).astype(int).astype(str) + "_" + (cells["y_centroid"] // 500).astype(int).astype(str)
    epcam = raw_df["EPCAM"].values if "EPCAM" in raw_df else np.zeros(len(raw_df))
    fib_c = sum(raw_df[g].values for g in ["FAP", "POSTN", "COL1A1", "ACTA2"] if g in raw_df)
    imm_c = sum(raw_df[g].values for g in ["CD68", "SPP1", "TREM2", "PTPRC", "CD3E"] if g in raw_df)
    les_c = sum(raw_df[g].values for g in ["ITGB6", "KRT7", "CXCL1"] if g in raw_df)

    epi_m = (epcam >= 2) & (fib_c == 0) & (imm_c == 0)
    lesion_m = epi_m & (les_c >= 3)
    normal_m = epi_m & (les_c == 0)
    fib_m = (fib_c >= 3) & (epcam == 0)
    imm_m = (imm_c >= 2) & (epcam == 0)
    print(f"  [Colon_Xenium] NormalEpi={normal_m.sum():,}, LesionEpi={lesion_m.sum():,}, Fibro={fib_m.sum():,}, Imm={imm_m.sum():,}", flush=True)
    df_b = run_paired_niche_de(
        expr_df, cells, U4_UP, STROMAL_NEG_CTRL,
        unit_col="tile", xy_cols=("x_centroid", "y_centroid"),
        epi_mask=epi_m, normal_epi_mask=normal_m, lesion_epi_mask=lesion_m,
        niche_mask=fib_m, immune_mask=imm_m,
        organ="Colon_Xenium_Crohn",
        r_near=30.0, r_far=80.0, r_lesion_excl=30.0, r_immune_excl=20.0,
        spillover_ratio_cap=1.0,
    )
    return [df_b]


if __name__ == "__main__":
    dfs = []
    dfs.extend(bench_kidney_cosmx())
    dfs.extend(bench_colon_xenium())
    all_df = pd.concat(dfs, ignore_index=True)
    all_df.to_csv(os.path.join(OUT, "lis_nichede_2organ_subcellular_benchmark.csv"), index=False)
    print("\n=== BENCHMARK SUMMARY: STROMAL SPILLOVER FALSE-POSITIVE RATE (p<0.05 & delta>0) vs TARGET SIGNAL ===")
    for (org, meth, gcls), g in all_df.groupby(["organ", "method", "gene_class"]):
        fp = ((g["wilcoxon_p"] < 0.05) & (g["delta_med"] > 0)).sum()
        print(f"  {org:28s} | {meth:18s} | {gcls:26s} | sig_pos={fp:2d}/{len(g):2d} ({100*fp/max(len(g),1):5.1f}%) | med_delta={g['delta_med'].median():+.4f}")
