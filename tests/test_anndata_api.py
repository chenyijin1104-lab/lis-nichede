"""Tests for the Scanpy/AnnData native interface and post-hoc LIS-Gate composer."""
import os
import sys
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lis_nichede import apply_lis_gate, run_lis_nichede_adata

anndata = pytest.importorskip("anndata")


def _build_demo_adata(sparse_x: bool = True):
    obs_rows, x_rows, coords = [], [], []
    genes = ["ITGB6", "SOX4", "GDF15", "COL1A1", "POSTN", "DCN"]
    for u in range(8):
        for i in range(6):
            obs_rows.append({"donor": f"D{u}", "cell_type": "Myofibroblast"})
            coords.append([0.0, float(i * 10)])
            x_rows.append([0.05, 0.10, 0.05, 9.5, 8.2, 7.8])
        for i in range(6):
            obs_rows.append({"donor": f"D{u}", "cell_type": "Normal_Epi"})
            coords.append([16.0, float(i * 10)])
            x_rows.append([3.8 + 0.1 * u, 3.2 + 0.1 * u, 2.9 + 0.05 * u, 1.3 + 0.05 * u, 0.9 + 0.04 * u, 0.8 + 0.03 * u])
        for i in range(6):
            obs_rows.append({"donor": f"D{u}", "cell_type": "Normal_Epi"})
            coords.append([115.0, float(i * 10)])
            x_rows.append([1.1, 1.0, 0.8, 0.05, 0.05, 0.05])
        for i in range(2):
            obs_rows.append({"donor": f"D{u}", "cell_type": "Lesion_Epi"})
            coords.append([205.0, float(i * 10)])
            x_rows.append([5.0, 4.5, 4.2, 0.2, 0.1, 0.1])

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
        target_genes=["ITGB6", "SOX4", "GDF15"],
        neg_ctrl_genes=["COL1A1", "POSTN", "DCN"],
        layer="log1p",
        organ="UnitTest_AnnData",
    )
    res_sp = run_lis_nichede_adata(ad_sp, **kw)
    res_dn = run_lis_nichede_adata(ad_dn, **kw)

    assert "lis_nichede" in ad_sp.uns
    assert np.allclose(res_sp["delta_med"].values, res_dn["delta_med"].values, atol=1e-6)
    assert np.allclose(res_sp["q_bh"].values, res_dn["q_bh"].values, atol=1e-9)

    m1_neg = res_sp[(res_sp["method"] == "M1_Naive_AllEpi") & (res_sp["gene_class"] == "Stromal_Spillover_NegCtrl")]
    m3_neg = res_sp[(res_sp["method"] == "M3_LIS_NicheDE") & (res_sp["gene_class"] == "Stromal_Spillover_NegCtrl")]
    m3_tgt = res_sp[(res_sp["method"] == "M3_LIS_NicheDE") & (res_sp["gene_class"] == "Epithelial_Target")]

    assert (m1_neg["q_bh"] < 0.05).all()
    assert bool(m3_neg["spillover_gated"].all()) and (m3_neg["q_bh"] == 1.0).all()
    assert (m3_tgt["q_bh"] < 0.05).all() and (m3_tgt["delta_med"] > 1.5).all()


def test_apply_lis_gate_posthoc_composer():
    df = pd.DataFrame({
        "gene": ["LAMC2", "IL18", "COL1A1", "JUN"],
        "log2_ef": [2.4, 1.1, -3.5, -0.066],
        "p_raw": [1e-4, 5e-3, 1e-5, 2e-3],
    })
    gated = apply_lis_gate(df, ratio_col="log2_ef", p_col="p_raw", ratio_cap=1.0, is_log2_ratio=True)
    assert list(gated["lis_gated"]) == [False, False, True, True]
    assert list(gated["p_lis_gated"]) == [1e-4, 5e-3, 1.0, 1.0]
