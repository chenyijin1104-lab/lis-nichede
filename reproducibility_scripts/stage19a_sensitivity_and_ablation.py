import glob, gzip, os, sys, time, tracemalloc
import numpy as np
import pandas as pd
from scipy import stats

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

# Load deduplicated 18 biopsies once into RAM + measure per-biopsy in-RAM scaling
biopsies = []
seen_sig = set()
runtime_rows = []

for pf in pfiles:
    pref = pf.replace("_transcripts.parquet.gz", "")
    bid = os.path.basename(pref)
    cells = pd.read_csv(pref + "_cells.csv.gz")
    sig = (len(cells), round(float(cells["x_centroid"].sum()), 1), round(float(cells["y_centroid"].sum()), 1))
    if sig in seen_sig:
        continue
    seen_sig.add(sig)

    t_io0 = time.perf_counter()
    tp = pd.read_parquet(gzip.open(pf, "rb"), columns=["cell_id", "overlaps_nucleus", "feature_name", "qv", "nucleus_distance"])
    tp = tp[(tp["qv"] >= 20.0) & (tp["cell_id"] != "UNASSIGNED") & (tp["feature_name"].isin(g2i))]
    cids = cells["cell_id"].astype(str).values
    c2i = {c: i for i, c in enumerate(cids)}
    tp_ci = tp["cell_id"].astype(str).map(c2i)
    ok = tp_ci.notna().values
    ci = tp_ci.values[ok].astype(np.int32)
    gi = tp["feature_name"].map(g2i).values[ok].astype(np.int32)
    is_nuc = (tp["overlaps_nucleus"].values[ok] == 1)
    is_trim = is_nuc | (tp["nucleus_distance"].values[ok] <= 2.0)
    n_c = len(cids)
    t_io = time.perf_counter() - t_io0

    def build_dense(mask=None):
        mat = np.zeros((n_c, N_G), dtype=np.float32)
        if mask is None:
            np.add.at(mat, (ci, gi), 1.0)
        else:
            np.add.at(mat, (ci[mask], gi[mask]), 1.0)
        tot = mat.sum(axis=1)
        x = np.log1p(mat / np.maximum(tot[:, None], 1.0) * 1e4)
        return x, tot

    tracemalloc.start()
    t0 = time.perf_counter()
    X_nuc, cnt_nuc = build_dense(is_nuc)
    t_nuc = time.perf_counter() - t0
    _, peak_nuc = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    X_full, cnt_full = build_dense(None)
    X_trim, _ = build_dense(is_trim)

    keep_c = (cnt_full >= 15) & (cnt_nuc >= 5)
    pt_s = X_nuc[:, [g2i[g] for g in PT_M]].mean(axis=1)
    fb_s = X_nuc[:, [g2i[g] for g in FB_M]].mean(axis=1)
    im_s = X_nuc[:, [g2i[g] for g in IM_M]].mean(axis=1)
    pi = np.where(keep_c & (pt_s > 0.5) & (pt_s > fb_s * 1.5) & (pt_s > im_s * 1.5))[0]
    fi = np.where(keep_c & (fb_s > 0.5) & (fb_s > pt_s * 1.5) & (fb_s > im_s * 1.2))[0]
    if len(pi) < 40 or len(fi) < 20:
        continue

    coords = np.column_stack([cells["x_centroid"].values, cells["y_centroid"].values])
    tracemalloc.start()
    t1 = time.perf_counter()
    dfb = compute_nearest_distances(coords[pi], coords[fi])
    nm15, fm60 = (dfb <= 15.0), (dfb >= 60.0)
    _ef = X_full[pi].mean(axis=0)
    _ff = X_full[fi].mean(axis=0)
    _lr = np.log2((_ef + 1e-4) / (_ff + 1e-4))
    t_lis = time.perf_counter() - t1
    _, peak_lis = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if nm15.sum() < 15 or fm60.sum() < 15:
        continue

    biopsies.append({
        "bid": bid,
        "n_qc_cells": int(keep_c.sum()),
        "n_mols": int(ok.sum()),
        "n_pt": len(pi),
        "n_fib": len(fi),
        "dfb": dfb,
        "X_full_pt": X_full[pi],
        "X_nuc_pt": X_nuc[pi],
        "X_full_fib": X_full[fi],
        "ef_full": _ef,
        "ff_full": _ff,
    })
    runtime_rows.append({
        "biopsy_id": bid,
        "n_qc_cells": int(keep_c.sum()),
        "n_mols_qv20": int(ok.sum()),
        "parquet_io_sec": round(t_io, 4),
        "nuc_matrix_build_sec": round(t_nuc, 4),
        "nuc_peak_mb": round(peak_nuc / 1e6, 2),
        "lis_kdtree_gate_sec": round(t_lis, 5),
        "lis_peak_mb": round(peak_lis / 1e6, 2),
    })

print(f"Loaded {len(biopsies)} unique deduplicated GSE286184 biopsies.")
rt_df = pd.DataFrame(runtime_rows)
rt_df.to_csv(os.path.join(OUT, "v44_per_biopsy_runtime_scaling.csv"), index=False)

def eval_config(r_near, r_far, gate_thresh, use_nuc=False):
    nf, ff, ef, ffm = [], [], [], []
    n_near_list, n_far_list = [], []
    for b in biopsies:
        nm = b["dfb"] <= r_near
        fm = b["dfb"] >= r_far
        if nm.sum() < 15 or fm.sum() < 15:
            continue
        Xpt = b["X_nuc_pt"] if use_nuc else b["X_full_pt"]
        nf.append(Xpt[nm].mean(axis=0))
        ff.append(Xpt[fm].mean(axis=0))
        ef.append(b["ef_full"])
        ffm.append(b["ff_full"])
        n_near_list.append(int(nm.sum()))
        n_far_list.append(int(fm.sum()))
    n_b = len(nf)
    NF, FF = np.vstack(nf), np.vstack(ff)
    EF, FFM = np.vstack(ef).mean(axis=0), np.vstack(ffm).mean(axis=0)
    lr = np.log2((EF + 1e-4) / (FFM + 1e-4))
    pvals, deltas = [], []
    for i in range(N_G):
        d = NF[:, i] - FF[:, i]
        deltas.append(float(np.median(d)))
        pvals.append(float(stats.wilcoxon(d).pvalue) if np.sum(d != 0) >= 5 else 1.0)
    qvals = stats.false_discovery_control(np.array(pvals), method="bh")

    ecm_fp = neg_fp = tp6 = tp7 = 0
    for i, g in enumerate(real_genes):
        gate_ok = True if gate_thresh is None else (lr[i] > gate_thresh)
        called = (deltas[i] > 0) and (qvals[i] < 0.05) and gate_ok
        if called:
            if g in CANON_STR:
                ecm_fp += 1
                neg_fp += 1
            elif g in CANON_IMM:
                neg_fp += 1
            elif g in CANON_INJ6:
                tp6 += 1
                tp7 += 1
            elif g in CANON_INJ7:
                tp7 += 1

    prec6 = tp6 / max(tp6 + neg_fp, 1)
    rec6 = tp6 / len(CANON_INJ6)
    f1_6 = 2 * prec6 * rec6 / max(prec6 + rec6, 1e-9)
    prec7 = tp7 / max(tp7 + neg_fp, 1)
    rec7 = tp7 / len(CANON_INJ7)
    f1_7 = 2 * prec7 * rec7 / max(prec7 + rec7, 1e-9)
    return {
        "n_biopsies": n_b,
        "med_near_cells": int(np.median(n_near_list)),
        "med_far_cells": int(np.median(n_far_list)),
        "ECM_5_FP": ecm_fp,
        "ECM_FPR_pct": round(ecm_fp / 5 * 100, 1),
        "AllNeg17_FP": neg_fp,
        "AllNeg17_FPR_pct": round(neg_fp / 17 * 100, 1),
        "Active6_TP": tp6,
        "All7_TP": tp7,
        "Precision_active6": round(prec6, 3),
        "Recall_active6": round(rec6, 3),
        "F1_active6": round(f1_6, 3),
        "F1_all7": round(f1_7, 3),
    }

# 1. Spatial proximity radius grid (default gate=0.0 vs unfiltered)
rad_grid = [(10, 40), (10, 60), (15, 45), (15, 60), (20, 60), (20, 80), (25, 80), (30, 100)]
rad_rows = []
for rn, rf in rad_grid:
    for mode, gth, unuc in [("Raw_FullCell", None, False), ("NucleusOnly", None, True), ("LIS_NicheDE", 0.0, False)]:
        res = eval_config(rn, rf, gth, use_nuc=unuc)
        res.update({"r_near_um": rn, "r_far_um": rf, "mode": mode})
        rad_rows.append(res)
rad_df = pd.DataFrame(rad_rows)
rad_df.to_csv(os.path.join(OUT, "v44_sensitivity_radius_grid.csv"), index=False)

# 2. Compartment specificity gate threshold sweep at default (15, 60) um
gate_grid = [None, -1.5, -1.0, -0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5, 1.0, 1.5]
gate_rows = []
for gth in gate_grid:
    for mode, unuc in [("LIS_MatrixOnly", False), ("NucleusOnly_plus_LIS", True)]:
        res = eval_config(15.0, 60.0, gth, use_nuc=unuc)
        res.update({"gate_log2_ef": "Unfiltered" if gth is None else str(gth), "gate_linear_ef": "None" if gth is None else round(2.0 ** gth, 2), "mode": mode})
        gate_rows.append(res)
gate_df = pd.DataFrame(gate_rows)
gate_df.to_csv(os.path.join(OUT, "v44_sensitivity_gate_threshold.csv"), index=False)

print("\n=== RADIUS SENSITIVITY (LIS_NicheDE vs Raw vs NucOnly) ===")
print(rad_df[rad_df["mode"] == "LIS_NicheDE"][["r_near_um", "r_far_um", "n_biopsies", "ECM_5_FP", "AllNeg17_FP", "Active6_TP", "F1_active6", "F1_all7"]].to_string(index=False))
print("\n=== GATE THRESHOLD SWEEP (LIS_MatrixOnly at 15/60 um) ===")
print(gate_df[gate_df["mode"] == "LIS_MatrixOnly"][["gate_log2_ef", "gate_linear_ef", "ECM_5_FP", "AllNeg17_FP", "Active6_TP", "Precision_active6", "Recall_active6", "F1_active6", "F1_all7"]].to_string(index=False))
print(f"\nTOTAL IN-RAM RUNTIME (18 biopsies): LIS_KDTree+Gate={rt_df['lis_kdtree_gate_sec'].sum():.3f}s | NucBuild={rt_df['nuc_matrix_build_sec'].sum():.2f}s | ParquetIO={rt_df['parquet_io_sec'].sum():.2f}s")
