"""Minimal 2-second reproducible demo of LIS-NicheDE using Scanpy/AnnData and GSE286184 summary data.

Run from the repository root:
    python examples/quickstart_anndata.py
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lis_nichede import apply_lis_gate, run_lis_nichede_adata

try:
    import anndata
except ImportError as exc:
    raise SystemExit("Install optional dependency with: pip install -e '.[spatial]'") from exc


def run_anndata_quickstart() -> None:
    """Demonstrate one-line AnnData LIS-NicheDE on a deterministic 8-donor spatial grid."""
    obs_rows, x_rows, coords = [], [], []
    genes = ["ITGB6", "SOX4", "GDF15", "COL1A1", "POSTN", "DCN"]
    for d in range(8):
        for i in range(6):
            obs_rows.append({"donor": f"Donor_{d+1}", "cell_type": "CTHRC1_Myofib"})
            coords.append([0.0, float(i * 10)])
            x_rows.append([0.05, 0.10, 0.05, 9.5, 8.2, 7.8])
        for i in range(6):
            obs_rows.append({"donor": f"Donor_{d+1}", "cell_type": "Normal_Epi"})
            coords.append([16.0, float(i * 10)])
            x_rows.append([3.8 + 0.1 * d, 3.2 + 0.1 * d, 2.9 + 0.05 * d, 1.3 + 0.05 * d, 0.9 + 0.04 * d, 0.8 + 0.03 * d])
        for i in range(6):
            obs_rows.append({"donor": f"Donor_{d+1}", "cell_type": "Normal_Epi"})
            coords.append([115.0, float(i * 10)])
            x_rows.append([1.1, 1.0, 0.8, 0.05, 0.05, 0.05])

    adata = anndata.AnnData(
        X=sparse.csr_matrix(np.asarray(x_rows, dtype=np.float32)),
        obs=pd.DataFrame(obs_rows, index=[f"cell_{i}" for i in range(len(obs_rows))]),
        var=pd.DataFrame(index=genes),
    )
    adata.obsm["spatial"] = np.asarray(coords, dtype=np.float64)

    res = run_lis_nichede_adata(
        adata,
        unit_col="donor",
        cell_type_col="cell_type",
        normal_epi_types=["Normal_Epi"],
        niche_types=["CTHRC1_Myofib"],
        target_genes=["ITGB6", "SOX4", "GDF15"],
        neg_ctrl_genes=["COL1A1", "POSTN", "DCN"],
        organ="QuickStart_Demo",
    )
    print("=== 1. One-Line AnnData LIS-NicheDE Comparison ===")
    cols = ["method", "gene", "gene_class", "delta_med", "log2_epi_to_fibro", "q_bh", "spillover_gated"]
    print(res[res["method"].isin(["M1_Naive_AllEpi", "M3_LIS_NicheDE"])][cols].to_string(index=False))


def verify_gse286184_posthoc_gate() -> None:
    """Reproduce the 18-biopsy kidney Xenium GSE286184 post-hoc LIS-Gate result in <0.1 s."""
    csv_path = Path(__file__).parent / "data" / "gse286184_18biopsy_50genes_summary.csv"
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    gated = apply_lis_gate(df, ratio_col="log2_epi_fib_full", p_col="full_q", ratio_cap=1.0, is_log2_ratio=True)
    ecm = gated[gated["bio_class"] == "Canonical_Stromal_ECM"]
    neg_all = gated[gated["bio_class"].isin(["Canonical_Stromal_ECM", "Canonical_Immune_Endo"])]
    tgt = gated[gated["bio_class"] == "Canonical_Epi_Injury"]
    raw_ecm_fp = int(((ecm["full_q"] < 0.05) & (ecm["full_med_delta"] > 0)).sum())
    lis_neg_fp = int(((neg_all["p_lis_gated"] < 0.05) & (neg_all["full_med_delta"] > 0)).sum())
    lis_tp = int(((tgt["p_lis_gated"] < 0.05) & (tgt["full_med_delta"] > 0)).sum())
    print("\n=== 2. Authentic 18-Biopsy Kidney Xenium Benchmark (GSE286184) ===")
    print(f"Raw Full-Cell ECM FP: {raw_ecm_fp}/{len(ecm)} | Post-hoc LIS-Gate All-Neg FP: {lis_neg_fp}/{len(neg_all)} | Retained Tubular Targets: {lis_tp}/{len(tgt)}")


if __name__ == "__main__":
    run_anndata_quickstart()
    verify_gse286184_posthoc_gate()
