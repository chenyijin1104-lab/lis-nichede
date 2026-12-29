import glob, gzip, os, sys, time, tracemalloc
if not hasattr(os, "sched_getaffinity"):
    os.sched_getaffinity = lambda pid=0: set(range(os.cpu_count() or 8))

import numpy as np
import pandas as pd
from scipy import sparse, spatial, stats
import ovrlpy

WS = r"."
sys.path.insert(0, os.path.join(WS, "lis_nichede"))
from lis_nichede.spatial import compute_nearest_distances

OUT = os.path.join(WS, "results", "stage19_v44_spatial_benchmark")
os.makedirs(OUT, exist_ok=True)

D28 = r"./data_raw\stage16_upgrade3_spatial\GSE286184"
pfiles = sorted(glob.glob(os.path.join(D28, "*_transcripts.parquet.gz")))
f0 = pd.read_csv(pfiles[0].replace("_transcripts.parquet.gz", "_features.tsv.gz"), sep="\t", header=None)
real_genes = [
    str(g).strip()
    for g in (f0[1] if f0.shape[1] > 1 else f0[0]).tolist()
    if not any(str(g).startswith(p) for p in ("NegControl", "BLANK", "Deprecated", "Unassigned", "antisense"))
]
g2i = {g: i for i, g in enumerate(real_genes)}
N_G = len(real_genes)

PT_M = [g for g in ("LRP2", "CUBN", "SLC34A1", "SLC5A12", "ALDOB", "AQP1", "GPX3", "PDZK1") if g in g2i]
FB_M = [g for g in ("COL1A1", "COL1A2", "COL3A1", "POSTN", "PDGFRB", "FN1", "ACTA2", "DCN", "LUM", "FAP") if g in g2i]
IM_M = [g for g in ("PTPRC", "CD68", "CD163", "CD3E", "C1QA", "LYZ", "MS4A1", "CD14") if g in g2i]

CANON_STR = {"COL1A1", "FN1", "PDGFRB", "POSTN", "TGFB1"}
CANON_IMM = {"PECAM1", "CD3D", "CD4", "CD8A", "CD38", "CD68", "FCGR3A", "HLA-DRA", "IL10RA", "ITGAX", "MS4A1", "PTPRC"}
CANON_INJ7 = {"LAMC2", "IL18", "TNFAIP2", "JUN", "ETS1", "VCAM1", "C3"}
CANON_INJ6 = CANON_INJ7 - {"VCAM1"}

seen_sig = set()
# Accumulators for near/far means across the 18 biopsies
methods_acc = {
    "ovrlpy_VSI07_CellFilter": ([], [], [], []),
    "ovrlpy_VSI07_TxFilter": ([], [], [], []),
    "ovrlpy_VSI08_CellFilter": ([], [], [], []),
    "Squidpy_15um_LagResid": ([], [], [], []),
}
rt_rows = []
used_bids = []

for pf in pfiles:
    pref = pf.replace("_transcripts.parquet.gz", "")
    bid = os.path.basename(pref)
    cells = pd.read_csv(pref + "_cells.csv.gz")
    sig = (len(cells), round(float(cells["x_centroid"].sum()), 1), round(float(cells["y_centroid"].sum()), 1))
    if sig in seen_sig:
        continue
    seen_sig.add(sig)

    tp = pd.read_parquet(
        gzip.open(pf, "rb"),
        columns=["cell_id", "overlaps_nucleus", "feature_name", "x_location", "y_location", "z_location", "qv"],
    )
    tp = tp[(tp["qv"] >= 20.0) & (tp["feature_name"].isin(real_genes))].copy()
    cids = cells["cell_id"].astype(str).values
    c2i = {c: i for i, c in enumerate(cids)}
    n_c = len(cids)

    tp_assigned = tp[tp["cell_id"] != "UNASSIGNED"].copy()
    tp_ci = tp_assigned["cell_id"].astype(str).map(c2i)
    ok = tp_ci.notna().values
    ci = tp_ci.values[ok].astype(np.int32)
    gi = tp_assigned["feature_name"].map(g2i).values[ok].astype(np.int32)
    is_nuc = (tp_assigned["overlaps_nucleus"].values[ok] == 1)

    def build_log1p(c_idx, g_idx):
        mat = np.zeros((n_c, N_G), dtype=np.float32)
        np.add.at(mat, (c_idx, g_idx), 1.0)
        tot = mat.sum(axis=1)
        x = np.log1p(mat / np.maximum(tot[:, None], 1.0) * 1e4)
        return x, tot

    X_nuc, cnt_nuc = build_log1p(ci[is_nuc], gi[is_nuc])
    X_full, cnt_full = build_log1p(ci, gi)
    keep_c = (cnt_full >= 15) & (cnt_nuc >= 5)

    pt_s = X_nuc[:, [g2i[g] for g in PT_M]].mean(axis=1)
    fb_s = X_nuc[:, [g2i[g] for g in FB_M]].mean(axis=1)
    im_s = X_nuc[:, [g2i[g] for g in IM_M]].mean(axis=1)
    pi = np.where(keep_c & (pt_s > 0.5) & (pt_s > fb_s * 1.5) & (pt_s > im_s * 1.5))[0]
    fi = np.where(keep_c & (fb_s > 0.5) & (fb_s > pt_s * 1.5) & (fb_s > im_s * 1.2))[0]
    if len(pi) < 40 or len(fi) < 20:
        continue

    coords = np.column_stack([cells["x_centroid"].values, cells["y_centroid"].values])
    dfb = compute_nearest_distances(coords[pi], coords[fi])
    nm, fm = (dfb <= 15.0), (dfb >= 60.0)
    if nm.sum() < 15 or fm.sum() < 15:
        continue

    used_bids.append(bid)
    ef_full = X_full[pi].mean(axis=0)
    ff_full = X_full[fi].mean(axis=0)

    # ------------------------------------------------------------------
    # 1. ovrlpy v0.2.1 (Nature Biotechnology 2026) — official 3D VSI map
    # ------------------------------------------------------------------
    df_ov = pd.DataFrame({
        "x": tp["x_location"].values.astype(np.float32),
        "y": tp["y_location"].values.astype(np.float32),
        "z": tp["z_location"].values.astype(np.float32),
        "gene": pd.Categorical(tp["feature_name"].astype(str).values, categories=real_genes),
    })
    x_min = float(df_ov["x"].min())
    y_min = float(df_ov["y"].min())

    tracemalloc.start()
    t0 = time.perf_counter()
    vsi_map, sig_map, _ = ovrlpy.run(df_ov, cell_diameter=10, fit_umap=False, n_workers=4)
    t_ov = time.perf_counter() - t0
    _, pk_ov = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ny, nx = vsi_map.shape
    cx_px = np.clip(np.floor(coords[:, 0] - x_min).astype(int), 0, nx - 1)
    cy_px = np.clip(np.floor(coords[:, 1] - y_min).astype(int), 0, ny - 1)
    cell_vsi = vsi_map[cy_px, cx_px]
    # Treat NaN pixels (sparse areas with no vertical overlap) as non-overlapping (1.0)
    cell_vsi_clean = np.where(np.isfinite(cell_vsi), cell_vsi, 1.0)

    # Also transcript-level VSI filtering (drop assigned mRNAs at VSI < 0.7)
    tx_x = np.clip(np.floor(tp_assigned["x_location"].values[ok] - x_min).astype(int), 0, nx - 1)
    tx_y = np.clip(np.floor(tp_assigned["y_location"].values[ok] - y_min).astype(int), 0, ny - 1)
    tx_vsi = vsi_map[tx_y, tx_x]
    tx_keep = (~np.isfinite(tx_vsi)) | (tx_vsi >= 0.7)
    X_ov_tx, _ = build_log1p(ci[tx_keep], gi[tx_keep])

    frac_flag07 = float(np.mean(cell_vsi_clean[pi] < 0.7))
    frac_flag08 = float(np.mean(cell_vsi_clean[pi] < 0.8))
    frac_tx_drop = float(np.mean(~tx_keep))

    # VSI >= 0.7 cell-level filter (official ovrlpy default integrity_threshold=0.7)
    keep07 = cell_vsi_clean[pi] >= 0.7
    keep08 = cell_vsi_clean[pi] >= 0.8
    if (nm & keep07).sum() >= 10 and (fm & keep07).sum() >= 10:
        methods_acc["ovrlpy_VSI07_CellFilter"][0].append(X_full[pi[nm & keep07]].mean(axis=0))
        methods_acc["ovrlpy_VSI07_CellFilter"][1].append(X_full[pi[fm & keep07]].mean(axis=0))
        methods_acc["ovrlpy_VSI07_CellFilter"][2].append(X_full[pi[keep07]].mean(axis=0))
        methods_acc["ovrlpy_VSI07_CellFilter"][3].append(ff_full)

    if (nm & keep08).sum() >= 10 and (fm & keep08).sum() >= 10:
        methods_acc["ovrlpy_VSI08_CellFilter"][0].append(X_full[pi[nm & keep08]].mean(axis=0))
        methods_acc["ovrlpy_VSI08_CellFilter"][1].append(X_full[pi[fm & keep08]].mean(axis=0))
        methods_acc["ovrlpy_VSI08_CellFilter"][2].append(X_full[pi[keep08]].mean(axis=0))
        methods_acc["ovrlpy_VSI08_CellFilter"][3].append(ff_full)

    methods_acc["ovrlpy_VSI07_TxFilter"][0].append(X_ov_tx[pi[nm]].mean(axis=0))
    methods_acc["ovrlpy_VSI07_TxFilter"][1].append(X_ov_tx[pi[fm]].mean(axis=0))
    methods_acc["ovrlpy_VSI07_TxFilter"][2].append(X_ov_tx[pi].mean(axis=0))
    methods_acc["ovrlpy_VSI07_TxFilter"][3].append(X_ov_tx[fi].mean(axis=0))

    # ------------------------------------------------------------------
    # 2. 15 um Spatial-Lag Neighbor OLS Residualization (exact cKDTree radius=15 um)
    # ------------------------------------------------------------------
    tracemalloc.start()
    t1 = time.perf_counter()
    kc_idx = np.where(keep_c)[0]
    tree_qc = spatial.cKDTree(coords[kc_idx])
    W_dist = tree_qc.sparse_distance_matrix(tree_qc, max_distance=15.0, output_type="coo_matrix")
    nz = W_dist.row != W_dist.col
    W = sparse.csr_matrix(
        (np.ones(int(nz.sum()), dtype=np.float32), (W_dist.row[nz], W_dist.col[nz])),
        shape=(len(kc_idx), len(kc_idx)),
    )
    row_deg = np.asarray(W.sum(axis=1)).ravel()
    inv_deg = np.where(row_deg > 0, 1.0 / np.maximum(row_deg, 1.0), 0.0)
    X_lag = (W @ X_full[kc_idx]) * inv_deg[:, None]
    # Gene-wise OLS regression: remove linear spatial neighbor spillover X_resid = X - beta * X_lag
    X_qc = X_full[kc_idx]
    X_resid_qc = np.empty_like(X_qc)
    for g_idx in range(N_G):
        y = X_qc[:, g_idx]
        x = X_lag[:, g_idx]
        vx = np.var(x)
        if vx > 1e-8:
            beta = np.cov(x, y, ddof=0)[0, 1] / vx
            beta = max(0.0, min(beta, 1.0))
            X_resid_qc[:, g_idx] = y - beta * x
        else:
            X_resid_qc[:, g_idx] = y
    t_sq = time.perf_counter() - t1
    _, pk_sq = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    kc_map = np.full(n_c, -1, dtype=np.int32)
    kc_map[kc_idx] = np.arange(len(kc_idx), dtype=np.int32)
    pi_qc = kc_map[pi]
    fi_qc = kc_map[fi]
    methods_acc["Squidpy_15um_LagResid"][0].append(X_resid_qc[pi_qc[nm]].mean(axis=0))
    methods_acc["Squidpy_15um_LagResid"][1].append(X_resid_qc[pi_qc[fm]].mean(axis=0))
    methods_acc["Squidpy_15um_LagResid"][2].append(ef_full)
    methods_acc["Squidpy_15um_LagResid"][3].append(ff_full)

    rt_rows.append({
        "biopsy_id": bid,
        "n_qc_cells": int(keep_c.sum()),
        "n_mols_qv20": int(ok.sum()),
        "ovrlpy_sec": round(t_ov, 3),
        "ovrlpy_peak_mb": round(pk_ov / 1e6, 2),
        "ovrlpy_pt_flagged_vsi07_pct": round(frac_flag07 * 100, 2),
        "ovrlpy_pt_flagged_vsi08_pct": round(frac_flag08 * 100, 2),
        "ovrlpy_tx_dropped_vsi07_pct": round(frac_tx_drop * 100, 2),
        "squidpy_lag_sec": round(t_sq, 3),
        "squidpy_peak_mb": round(pk_sq / 1e6, 2),
    })
    print(f"[{len(used_bids):2d}/18] {bid}: ovrlpy={t_ov:.2f}s (VSI<0.7 PT={frac_flag07*100:.1f}%, tx={frac_tx_drop*100:.1f}%) | squidpy={t_sq:.2f}s", flush=True)

pd.DataFrame(rt_rows).to_csv(os.path.join(OUT, "v44_ovrlpy_squidpy_runtimes.csv"), index=False)

summary_rows = []
gene_rows = []
for mname, (n_list, f_list, e_list, fb_list) in methods_acc.items():
    N_arr, F_arr = np.vstack(n_list), np.vstack(f_list)
    E_m, FB_m = np.vstack(e_list).mean(axis=0), np.vstack(fb_list).mean(axis=0)
    lr = np.log2((E_m + 1e-4) / (FB_m + 1e-4))
    pvals, deltas = [], []
    for i in range(N_G):
        d = N_arr[:, i] - F_arr[:, i]
        deltas.append(float(np.median(d)))
        pvals.append(float(stats.wilcoxon(d).pvalue) if np.sum(d != 0) >= 5 else 1.0)
    qvals = stats.false_discovery_control(np.array(pvals), method="bh")
    for i, g in enumerate(real_genes):
        cls = "Canonical_Stromal_ECM" if g in CANON_STR else ("Canonical_Immune_Endo" if g in CANON_IMM else ("Canonical_Epi_Injury" if g in CANON_INJ7 else "Other_Tubule_Panel"))
        gene_rows.append({"method": mname, "gene": g, "bio_class": cls, "n_biopsies": len(n_list), "med_delta": deltas[i], "p": pvals[i], "q": qvals[i], "log2_ef": float(lr[i])})
    for suffix, use_gate in [("", False), ("_plus_LISGate", True)]:
        ecm_fp = neg_fp = tp6 = tp7 = 0
        for i, g in enumerate(real_genes):
            called = (deltas[i] > 0) and (qvals[i] < 0.05) and (lr[i] > 0.0 if use_gate else True)
            if called:
                if g in CANON_STR:
                    ecm_fp += 1; neg_fp += 1
                elif g in CANON_IMM:
                    neg_fp += 1
                elif g in CANON_INJ6:
                    tp6 += 1; tp7 += 1
                elif g in CANON_INJ7:
                    tp7 += 1
        prec6 = tp6 / max(tp6 + neg_fp, 1); rec6 = tp6 / 6.0
        f1_6 = 2 * prec6 * rec6 / max(prec6 + rec6, 1e-9)
        prec7 = tp7 / max(tp7 + neg_fp, 1); rec7 = tp7 / 7.0
        f1_7 = 2 * prec7 * rec7 / max(prec7 + rec7, 1e-9)
        summary_rows.append({
            "method": mname + suffix,
            "n_biopsies": len(n_list),
            "ECM_5_FP": ecm_fp, "ECM_FPR_pct": round(ecm_fp / 5 * 100, 1),
            "AllNeg17_FP": neg_fp, "AllNeg17_FPR_pct": round(neg_fp / 17 * 100, 1),
            "Active6_TP": tp6, "All7_TP": tp7,
            "Precision_active6": round(prec6, 3), "Recall_active6": round(rec6, 3),
            "F1_active6": round(f1_6, 3), "F1_all7": round(f1_7, 3),
        })

sdf = pd.DataFrame(summary_rows)
sdf.to_csv(os.path.join(OUT, "v44_ovrlpy_squidpy_summary.csv"), index=False)
pd.DataFrame(gene_rows).to_csv(os.path.join(OUT, "v44_ovrlpy_squidpy_50genes.csv"), index=False)
print("\n=== OVRLPY & SQUIDPY 18-BIOPSY BENCHMARK SUMMARY ===")
print(sdf.to_string(index=False))
