import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lis_nichede import compute_nearest_distances, run_paired_niche_de


def test_nearest_distances_geometry():
    q = np.array([[0.0, 0.0], [10.0, 0.0], [50.0, 50.0]])
    ref = np.array([[3.0, 4.0], [10.0, 2.0]])
    d = compute_nearest_distances(q, ref)
    assert np.allclose(d, [5.0, 2.0, np.hypot(40.0, 48.0)], atol=1e-9)
    assert np.all(np.isinf(compute_nearest_distances(q, np.empty((0, 2)))))


def test_lis_nichede_rejects_stromal_spillover_and_preserves_intrinsic():
    # Deterministic geometric grid across 8 FOVs verifying spillover gate & lateral isolation
    rows_meta, rows_expr = [], []
    for fov in range(8):
        # 6 fibroblasts near x=0, 6 near normal epi (x=15), 6 far normal epi (x=120), 2 lesion epi (x=200)
        for i in range(6):
            rows_meta.append({"fov": f"F{fov}", "x": 0.0, "y": float(i * 10), "cls": "fib"})
            rows_expr.append({"INTRINSIC_EPI": 0.1, "SPILL_COL1A1": 10.0})
        for i in range(6):
            rows_meta.append({"fov": f"F{fov}", "x": 15.0, "y": float(i * 10), "cls": "norm_epi"})
            rows_expr.append({"INTRINSIC_EPI": 4.0 + 0.1 * fov, "SPILL_COL1A1": 1.2 + 0.05 * fov})
        for i in range(6):
            rows_meta.append({"fov": f"F{fov}", "x": 120.0, "y": float(i * 10), "cls": "norm_epi"})
            rows_expr.append({"INTRINSIC_EPI": 1.5, "SPILL_COL1A1": 0.1})
        for i in range(2):
            rows_meta.append({"fov": f"F{fov}", "x": 200.0, "y": float(i * 10), "cls": "lesion"})
            rows_expr.append({"INTRINSIC_EPI": 6.0, "SPILL_COL1A1": 0.2})

    meta = pd.DataFrame(rows_meta)
    expr = pd.DataFrame(rows_expr)
    epi_m = meta["cls"].isin(["norm_epi", "lesion"]).values
    norm_m = (meta["cls"] == "norm_epi").values
    les_m = (meta["cls"] == "lesion").values
    fib_m = (meta["cls"] == "fib").values
    imm_m = np.zeros(len(meta), dtype=bool)

    res = run_paired_niche_de(
        expr_df=expr, meta_df=meta, target_genes=["INTRINSIC_EPI"], neg_ctrl_genes=["SPILL_COL1A1"],
        unit_col="fov", xy_cols=("x", "y"), epi_mask=epi_m, normal_epi_mask=norm_m,
        lesion_epi_mask=les_m, niche_mask=fib_m, immune_mask=imm_m, organ="UnitTest_Grid",
    )
    m1_spill = res[(res["method"] == "M1_Naive_AllEpi") & (res["gene"] == "SPILL_COL1A1")].iloc[0]
    m3_spill = res[(res["method"] == "M3_LIS_NicheDE") & (res["gene"] == "SPILL_COL1A1")].iloc[0]
    m3_intr = res[(res["method"] == "M3_LIS_NicheDE") & (res["gene"] == "INTRINSIC_EPI")].iloc[0]
    assert m1_spill["wilcoxon_p"] < 0.05
    assert bool(m3_spill["spillover_gated"]) is True and m3_spill["wilcoxon_p"] == 1.0
    assert bool(m3_intr["spillover_gated"]) is False and m3_intr["wilcoxon_p"] < 0.05 and m3_intr["delta_med"] > 2.0


def test_authentic_multiorgan_benchmark_zero_fp():
    pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    proj_root = os.environ.get("PAN_ORGAN_ROOT", os.path.dirname(pkg_root))
    bench = os.path.join(proj_root, "results", "stage13_lis_nichede_benchmark", "lis_nichede_2organ_subcellular_benchmark.csv")
    if not os.path.exists(bench):
        return
    df = pd.read_csv(bench)
    m3_ctrl = df[(df["method"] == "M3_LIS_NicheDE") & ((df["gene_class"] == "Stromal_Spillover_NegCtrl") | (df["organ"] == "Kidney_CosMx_HK3039"))]
    fp = ((m3_ctrl["wilcoxon_p"] < 0.05) & (m3_ctrl["delta_med"] > 0)).sum()
    assert fp == 0
    m3_sig = df[(df["method"] == "M3_LIS_NicheDE") & (df["organ"] == "Kidney_CosMx_HK2844") & (df["gene_class"] == "Epithelial_Target") & (df["wilcoxon_p"] < 0.05) & (df["delta_med"] > 0)]
    assert set(m3_sig["gene"]) == {"ANXA1", "ITGAV", "ITGB4", "ITGB6", "MMP7"}
