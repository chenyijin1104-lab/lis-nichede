"""Tests for the Scanpy/AnnData native interface and post-hoc LIS-Gate composer."""
import os
import sys
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lis_nichede import apply_lis_gate, run_lis_nichede_adata
from lis_nichede.anndata_api import _bh_fdr

anndata = pytest.importorskip("anndata")


def _build_demo_adata(sparse_x: bool = True):
    obs_rows, x_rows, coords = [], [], []
    genes = ["ITGB6", "SOX4", "GDF15", "COL1A1", "POSTN", "DCN", "ZERO_ALL", "EPI_ONLY"]
    for u in range(8):
        for i in range(6):
            obs_rows.append({"donor": f"D{u}", "cell_type": "Myofibroblast"})
            coords.append([0.0, float(i * 10)])
            x_rows.append([0.05, 0.10, 0.05, 9.5, 8.2, 7.8, 0.0, 0.0])
        for i in range(6):
            obs_rows.append({"donor": f"D{u}", "cell_type": "Normal_Epi"})
            coords.append([16.0, float(i * 10)])
            x_rows.append([3.8 + 0.1 * u, 3.2 + 0.1 * u, 2.9 + 0.05 * u, 1.3 + 0.05 * u, 0.9 + 0.04 * u, 0.8 + 0.03 * u, 0.0, 2.0 + 0.1 * u])
        for i in range(6):
            obs_rows.append({"donor": f"D{u}", "cell_type": "Normal_Epi"})
            coords.append([115.0, float(i * 10)])
            x_rows.append([1.1, 1.0, 0.8, 0.05, 0.05, 0.05, 0.0, 0.4])
        for i in range(2):
            obs_rows.append({"donor": f"D{u}", "cell_type": "Lesion_Epi"})
            coords.append([205.0, float(i * 10)])
            x_rows.append([5.0, 4.5, 4.2, 0.2, 0.1, 0.1, 0.0, 3.0])

    X = np.asarray(x_rows, dtype=np.float32)
    if sparse_x:
        X = sparse.csr_matrix(X)
    obs = pd.DataFrame(obs_rows, index=[f"c{i}" for i in range(len(obs_rows))])
    var = pd.DataFrame(index=genes)
    adata = anndata.AnnData(X=X, obs=obs, var=var)
    adata.obsm["spatial"] = np.asarray(coords, dtype=np.float64)
    adata.layers["log1p"] = X.copy()
    return adata


def test_anndata_sparse_and_dense_parity_and_zero_fp():
    ad_sp = _build_demo_adata(sparse_x=True)
    ad_dn = _build_demo_adata(sparse_x=False)
    kw = dict(
        unit_col="donor",
        cell_type_col="cell_type",
        normal_epi_types=["Normal_Epi"],
        lesion_epi_types=["Lesion_Epi"],
        niche_types=["Myofibroblast"],
        target_genes=["ITGB6", "SOX4", "GDF15", "ZERO_ALL", "EPI_ONLY"],
        neg_ctrl_genes=["COL1A1", "POSTN", "DCN"],
        layer="log1p",
        organ="UnitTest_AnnData",
    )
    res_sp = run_lis_nichede_adata(ad_sp, **kw)
    res_dn = run_lis_nichede_adata(ad_dn, **kw)

    assert "lis_nichede" in ad_sp.uns
    assert np.allclose(res_sp["delta_med"].values, res_dn["delta_med"].values, atol=1e-6)
    assert np.allclose(res_sp["q_bh"].values, res_dn["q_bh"].values, atol=1e-9)

    m3 = res_sp[res_sp["method"] == "M3_LIS_NicheDE"].set_index("gene")
    # 0/0 unexpressed gene must have NaN ratio and be gated out (not +inf!)
    assert np.isnan(m3.loc["ZERO_ALL", "epi_to_fibro_ratio"])
    assert bool(m3.loc["ZERO_ALL", "spillover_gated"]) is True
    # Epi-only (fib == 0, epi > 0) must have +inf ratio and NOT be gated out
    assert np.isposinf(m3.loc["EPI_ONLY", "epi_to_fibro_ratio"])
    assert bool(m3.loc["EPI_ONLY", "spillover_gated"]) is False and m3.loc["EPI_ONLY", "q_bh"] < 0.05
    # BH-FDR timing: surviving gene q_bh in M3 must equal M3 q_bh_raw (not inflated by gated genes set to 1.0)
    assert np.isclose(m3.loc["ITGB6", "q_bh"], m3.loc["ITGB6", "q_bh_raw"], atol=1e-12)


def test_duplicate_var_names_raises_clean_error():
    ad = _build_demo_adata(sparse_x=True)
    ad.var_names = ["ITGB6", "ITGB6", "GDF15", "COL1A1", "POSTN", "DCN", "ZERO_ALL", "EPI_ONLY"]
    with pytest.raises(ValueError, match="duplicate"):
        run_lis_nichede_adata(
            ad, unit_col="donor", cell_type_col="cell_type",
            normal_epi_types=["Normal_Epi"], niche_types=["Myofibroblast"],
            target_genes=["ITGB6", "GDF15"],
        )


def test_apply_lis_gate_edge_cases_and_gse286184_parity():
    df = pd.DataFrame({
        "gene": ["LAMC2", "EPI_ONLY", "FIB_ONLY_NEGINF", "ZERO_NAN", "EXACT_PARITY", "COL1A1"],
        "log2_ef": [2.4, np.inf, -np.inf, np.nan, 0.0, -3.5],
        "p_raw": [1e-4, 2e-4, 1e-5, 1.0, 1e-3, 1e-5],
    })
    gated = apply_lis_gate(df, ratio_col="log2_ef", p_col="p_raw", ratio_cap=1.0, is_log2_ratio=True)
    assert list(gated["lis_gated"]) == [False, False, True, True, True, True]
    assert list(gated["p_lis_gated"]) == [1e-4, 2e-4, 1.0, 1.0, 1.0, 1.0]

    # Exact GSE286184 50-gene BH-before-gate parity check (TNFAIP2 q = 0.035884, 4/6 Active TP, 0/17 FP)
    csv_p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "examples", "data", "gse286184_18biopsy_50genes_summary.csv")
    gdf = pd.read_csv(csv_p)
    q_recomp = _bh_fdr(gdf["full_p"].values)
    assert np.allclose(q_recomp, gdf["full_q"].values, atol=1e-6)
    g_out = apply_lis_gate(gdf, ratio_col="log2_epi_fib_full", p_col="full_q", ratio_cap=1.0, is_log2_ratio=True)
    tnf = g_out[g_out["gene"] == "TNFAIP2"].iloc[0]
    assert not bool(tnf["lis_gated"]) and np.isclose(tnf["p_lis_gated"], 0.035884, atol=1e-5)
    sig_epi = g_out[(g_out["bio_class"] == "Canonical_Epi_Injury") & (g_out["p_lis_gated"] < 0.05) & (g_out["full_med_delta"] > 0)]
    sig_neg = g_out[g_out["bio_class"].isin(["Canonical_Stromal_ECM", "Canonical_Immune_Endo"]) & (g_out["p_lis_gated"] < 0.05) & (g_out["full_med_delta"] > 0)]
    assert set(sig_epi["gene"]) == {"LAMC2", "IL18", "TNFAIP2", "C3"}
    assert len(sig_neg) == 0
