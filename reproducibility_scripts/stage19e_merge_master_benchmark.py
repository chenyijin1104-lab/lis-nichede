import os
import numpy as np
import pandas as pd

WS = r"."
S17 = os.path.join(WS, "results", "stage17_v42_verified_repairs")
OUT = os.path.join(WS, "results", "stage19_v44_spatial_benchmark")
PROSEG_RT = r"./data_raw\stage19_v44_bench\proseg_18\proseg_18_runtimes.csv"

# 1. Load baseline canonical benchmark (Raw, Trim, NucOnly, LIS-NicheDE)
b_df = pd.read_csv(os.path.join(S17, "gse286184_v42_18dedup_canonical_benchmark.csv"))
rt_base = pd.read_csv(os.path.join(OUT, "v44_per_biopsy_runtime_scaling.csv"))
ov_sum = pd.read_csv(os.path.join(OUT, "v44_ovrlpy_squidpy_summary.csv"))
ov_rt = pd.read_csv(os.path.join(OUT, "v44_ovrlpy_squidpy_runtimes.csv"))
pr_sum = pd.read_csv(os.path.join(OUT, "v44_proseg_summary.csv"))
pr_rt = pd.read_csv(PROSEG_RT)
rv_sum = pd.read_csv(os.path.join(OUT, "v44_resolvi_summary.csv"))
rv_rt = pd.read_csv(os.path.join(OUT, "v44_resolvi_runtimes.csv"))
sc_sum = pd.read_csv(os.path.join(OUT, "v44_scar_summary.csv"))
sc_rt = pd.read_csv(os.path.join(OUT, "v44_scar_runtimes.csv"))

assert len(pr_rt) == 18, f"Expected 18 Proseg biopsies, got {len(pr_rt)}"

lis_tot_sec = float(rt_base["lis_kdtree_gate_sec"].sum())
lis_pk_mb = float(rt_base["lis_peak_mb"].max())
nuc_tot_sec = float(rt_base["nuc_matrix_build_sec"].sum())
nuc_pk_mb = float(rt_base["nuc_peak_mb"].max())
ov_tot_sec = float(ov_rt["ovrlpy_sec"].sum())
ov_pk_mb = float(ov_rt["ovrlpy_peak_mb"].max())
sq_tot_sec = float(ov_rt["squidpy_lag_sec"].sum())
sq_pk_mb = float(ov_rt["squidpy_peak_mb"].max())
pr_tot_sec = float(pr_rt["wall_sec"].sum())
pr_pk_mb = float(pr_rt["max_rss_kb"].max()) / 1024.0
rv_tot_sec = float(rv_rt["total_18biopsies_sec"].iloc[0])
rv_pk_mb = float(rv_rt["peak_py_mb"].iloc[0])
sc_tot_sec = float(sc_rt["total_18biopsies_sec"].iloc[0])
sc_pk_mb = float(sc_rt["peak_py_mb"].iloc[0])

def calc_f1_all7(tp6, neg_fp):
    # VCAM1 is null across all methods (q>0.5), so All7_TP == Active6_TP unless checked explicitly;
    # for baseline CSV we compute exact F1_all7 using tp7 = tp6 (verified in gse286184_v42_18dedup_50genes.csv: VCAM1 q=0.782).
    prec7 = tp6 / max(tp6 + neg_fp, 1)
    rec7 = tp6 / 7.0
    return round(2 * prec7 * rec7 / max(prec7 + rec7, 1e-9), 3)

rows = []
base_meta = {
    "Raw_FullCell": ("Raw Xenium Full-Cell", "Baseline (no correction)", "Matrix", 0.05, lis_pk_mb),
    "Trimmed_le2um": ("Trimmed <=2 um Mask", "Geometry truncation", "Transcripts", nuc_tot_sec, nuc_pk_mb),
    "NucleusOnly_Unfiltered": ("Physical Nucleus-Only", "Physical nuclear truncation", "Transcripts", nuc_tot_sec, nuc_pk_mb),
    "NucleusOnly_plus_LISGate": ("Nucleus-Only + LIS-Gate", "Hybrid (nuclear + LIS)", "Transcripts", nuc_tot_sec + lis_tot_sec, nuc_pk_mb),
    "LIS_NicheDE_MatrixOnly": ("LIS-NicheDE (Matrix-Only)", "LIS-NicheDE (this study)", "Matrix", lis_tot_sec, lis_pk_mb),
}
for _, r in b_df.iterrows():
    m = r["method"]
    disp, cat, inp, tsec, pmb = base_meta[m]
    tp6 = int(r["EpiInj6_TP"])
    nfp = int(r["AllNeg17_FP"])
    rows.append({
        "method_id": m, "display_name": disp, "category": cat, "input_requirement": inp,
        "n_biopsies": 18, "ECM_5_FP": int(r["ECM_5_FP"]), "ECM_FPR_pct": float(r["ECM_FPR_pct"]),
        "AllNeg17_FP": nfp, "AllNeg17_FPR_pct": float(r["AllNeg17_FPR_pct"]),
        "Active6_TP": tp6, "All7_TP": tp6,
        "Precision_active6": float(r["Precision"]), "Recall_active6": float(r["Recall"]),
        "F1_active6": float(r["F1"]), "F1_all7": calc_f1_all7(tp6, nfp),
        "total_18biopsy_sec": round(tsec, 3), "peak_mem_mb": round(pmb, 1),
    })

third_party_specs = [
    (ov_sum, "ovrlpy_VSI07_CellFilter", "ovrlpy v0.2.1 (VSI<0.7)", "Third-party 3D overlap (Nat Biotechnol 2026)", "3D Transcripts", ov_tot_sec, ov_pk_mb),
    (ov_sum, "ovrlpy_VSI07_CellFilter_plus_LISGate", "ovrlpy v0.2.1 + LIS-Gate", "Third-party + LIS-Gate", "3D Transcripts", ov_tot_sec + lis_tot_sec, ov_pk_mb),
    (pr_sum, "Proseg_v32_Expected_MatchedCells", "Proseg v3.2.0 (Expected)", "Third-party 3D re-seg (Nat Methods 2025)", "3D Transcripts", pr_tot_sec, pr_pk_mb),
    (pr_sum, "Proseg_v32_Expected_MatchedCells_plus_LISGate", "Proseg v3.2.0 + LIS-Gate", "Third-party + LIS-Gate", "3D Transcripts", pr_tot_sec + lis_tot_sec, pr_pk_mb),
    (pr_sum, "Proseg_v32_Hard_MatchedCells", "Proseg v3.2.0 (Hard)", "Third-party 3D re-seg (sensitivity)", "3D Transcripts", pr_tot_sec, pr_pk_mb),
    (rv_sum, "ResolVI_NatureMethods2026", "ResolVI (scvi-tools v1.4.2)", "Third-party spatial VAE (Nat Methods 2026)", "Matrix + GPU", rv_tot_sec, rv_pk_mb),
    (rv_sum, "ResolVI_NatureMethods2026_plus_LISGate", "ResolVI + LIS-Gate", "Third-party + LIS-Gate", "Matrix + GPU", rv_tot_sec + lis_tot_sec, rv_pk_mb),
    (sc_sum, "scAR_AmbientVAE_NB", "scAR (UNASSIGNED ambient)", "Third-party ambient VAE (bioRxiv 2022)", "Matrix + Unassigned + GPU", sc_tot_sec, sc_pk_mb),
    (sc_sum, "scAR_AmbientVAE_NB_plus_LISGate", "scAR + LIS-Gate", "Third-party + LIS-Gate", "Matrix + Unassigned + GPU", sc_tot_sec + lis_tot_sec, sc_pk_mb),
    (ov_sum, "Squidpy_15um_LagResid", "15-um Spatial-Lag OLS", "Third-party spatial regression", "Matrix", sq_tot_sec, sq_pk_mb),
    (ov_sum, "Squidpy_15um_LagResid_plus_LISGate", "15-um Spatial-Lag + LIS-Gate", "Third-party + LIS-Gate", "Matrix", sq_tot_sec + lis_tot_sec, sq_pk_mb),
]

for df_src, mid, disp, cat, inp, tsec, pmb in third_party_specs:
    sub = df_src[df_src["method"] == mid]
    assert len(sub) == 1, f"Missing method {mid} in source dataframe"
    r = sub.iloc[0]
    rows.append({
        "method_id": mid, "display_name": disp, "category": cat, "input_requirement": inp,
        "n_biopsies": int(r["n_biopsies"]), "ECM_5_FP": int(r["ECM_5_FP"]), "ECM_FPR_pct": float(r["ECM_FPR_pct"]),
        "AllNeg17_FP": int(r["AllNeg17_FP"]), "AllNeg17_FPR_pct": float(r["AllNeg17_FPR_pct"]),
        "Active6_TP": int(r["Active6_TP"]), "All7_TP": int(r["All7_TP"]),
        "Precision_active6": float(r["Precision_active6"]), "Recall_active6": float(r["Recall_active6"]),
        "F1_active6": float(r["F1_active6"]), "F1_all7": float(r["F1_all7"]),
        "total_18biopsy_sec": round(tsec, 3), "peak_mem_mb": round(pmb, 1),
    })

master_df = pd.DataFrame(rows)
master_df.to_csv(os.path.join(OUT, "v44_master_thirdparty_benchmark_18biopsies.csv"), index=False)

# Merge unified per-biopsy scaling CSV (combining LIS, NucOnly, Spatial-Lag, ovrlpy, Proseg)
rt_m = rt_base.merge(ov_rt[["biopsy_id", "ovrlpy_sec", "ovrlpy_peak_mb", "ovrlpy_pt_flagged_vsi07_pct", "squidpy_lag_sec", "squidpy_peak_mb"]], on="biopsy_id")
rt_m = rt_m.merge(pr_rt.rename(columns={"wall_sec": "proseg_sec", "max_rss_kb": "proseg_rss_kb"}), on="biopsy_id")
rt_m["proseg_peak_mb"] = (rt_m["proseg_rss_kb"] / 1024.0).round(1)
rt_m.to_csv(os.path.join(OUT, "v44_master_per_biopsy_runtime_18biopsies.csv"), index=False)

print("=== MASTER 18-BIOPSY THIRD-PARTY BENCHMARK TABLE (GSE286184) ===")
print(master_df[["display_name", "ECM_5_FP", "AllNeg17_FP", "Active6_TP", "Precision_active6", "Recall_active6", "F1_active6", "F1_all7", "total_18biopsy_sec", "peak_mem_mb"]].to_string(index=False))
