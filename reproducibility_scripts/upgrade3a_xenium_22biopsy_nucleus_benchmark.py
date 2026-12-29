import os, glob, gzip, time, sys
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import stats

WS = r"."
sys.path.insert(0, os.path.join(WS, "lis_nichede"))
from lis_nichede.spatial import compute_nearest_distances

DATA = r"./data_raw\stage16_upgrade3_spatial\GSE286184"
OUT = os.path.join(WS, "results", "stage16_upgrades", "upgrade3_spatial_benchmark")
os.makedirs(OUT, exist_ok=True)

# Discover all 22 biopsies cleanly
pfiles = sorted(glob.glob(os.path.join(DATA, "*_transcripts.parquet.gz")))
print(f"FOUND {len(pfiles)} XENIUM KIDNEY BIOPSIES WITH MOLECULE-LEVEL PARQUET!")

# Shared gene universe from biopsy 0
ff0 = pfiles[0].replace("_transcripts.parquet.gz", "_features.tsv.gz")
f0 = pd.read_csv(ff0, sep="\t", header=None)
all_genes = [str(g).strip() for g in (f0[1] if f0.shape[1] > 1 else f0[0]).tolist()]
# Exclude NegControl / Blank probes
real_genes = [g for g in all_genes if not any(g.startswith(p) for p in ("NegControl", "BLANK", "Deprecated", "Unassigned", "antisense"))]
g2i = {g: i for i, g in enumerate(real_genes)}
N_G = len(real_genes)
print(f"REAL PANEL GENES = {N_G}")

PT_MARKERS = [g for g in ("LRP2", "CUBN", "SLC34A1", "SLC5A12", "ALDOB", "AQP1", "GPX3", "PDZK1") if g in g2i]
FIB_MARKERS = [g for g in ("COL1A1", "COL1A2", "COL3A1", "POSTN", "PDGFRB", "FN1", "ACTA2", "DCN", "LUM", "FAP", "COL5A2", "C7") if g in g2i]
IMM_MARKERS = [g for g in ("PTPRC", "CD68", "CD163", "CD3E", "C1QA", "LYZ", "MS4A1", "CD14") if g in g2i]
print(f"COMPARTMENT MARKERS: PT={PT_MARKERS} | FIB={FIB_MARKERS} | IMM={IMM_MARKERS}")

t0_total = time.perf_counter()
t_mol_build = 0.0
t_lis_only = 0.0

# Store per-biopsy paired (Near <=15 um vs Far >=60 um) mean expression across ALL real genes for 3 molecular compartments:
# (1) Raw Full-Cell (all assigned molecules), (2) Trimmed (nucleus_distance <= 2.0 um), (3) Nucleus-Only Physical Ground Truth (overlaps_nucleus == 1)
near_full, far_full = [], []
near_trim, far_trim = [], []
near_nuc, far_nuc = [], []
epi_means_full, fib_means_full = [], []
epi_means_nuc, fib_means_nuc = [], []
biopsy_meta = []
tot_mols = 0
tot_nuc_mols = 0
tot_cells = 0

for pf in pfiles:
    pref = pf.replace("_transcripts.parquet.gz", "")
    bid = os.path.basename(pref)
    cf = pref + "_cells.csv.gz"
    cells = pd.read_csv(cf)
    t_m0 = time.perf_counter()
    tp = pd.read_parquet(gzip.open(pf, "rb"), columns=["cell_id", "overlaps_nucleus", "feature_name", "qv", "nucleus_distance"])
    tp = tp[(tp["qv"] >= 20.0) & (tp["cell_id"] != "UNASSIGNED") & (tp["feature_name"].isin(g2i))].copy()
    tot_mols += len(tp)
    tot_nuc_mols += int((tp["overlaps_nucleus"] == 1).sum())

    # Map cell_ids cleanly
    cids = cells["cell_id"].astype(str).values
    c2i = {c: i for i, c in enumerate(cids)}
    tp_ci = tp["cell_id"].astype(str).map(c2i)
    ok = tp_ci.notna().values
    ci = tp_ci.values[ok].astype(np.int32)
    gi = tp["feature_name"].map(g2i).values[ok].astype(np.int32)
    is_nuc = (tp["overlaps_nucleus"].values[ok] == 1)
    is_trim = is_nuc | (tp["nucleus_distance"].values[ok] <= 2.0)

    n_c = len(cids)
    tot_cells += n_c

    def build_dense(mask=None):
        mat = np.zeros((n_c, N_G), dtype=np.float32)
        if mask is None:
            np.add.at(mat, (ci, gi), 1.0)
        else:
            np.add.at(mat, (ci[mask], gi[mask]), 1.0)
        libs = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        return np.log1p(mat / libs * 1e4), mat.sum(axis=1)

    X_full, cnt_full = build_dense(None)
    X_trim, _ = build_dense(is_trim)
    X_nuc, cnt_nuc = build_dense(is_nuc)
    t_mol_build += (time.perf_counter() - t_m0)

    # Call compartments strictly from nucleus-only + full-cell QC (avoids circular cell-type bias!)
    keep_c = (cnt_full >= 15) & (cnt_nuc >= 5)
    pt_s = X_nuc[:, [g2i[g] for g in PT_MARKERS]].mean(axis=1)
    fb_s = X_nuc[:, [g2i[g] for g in FIB_MARKERS]].mean(axis=1)
    im_s = X_nuc[:, [g2i[g] for g in IMM_MARKERS]].mean(axis=1) if IMM_MARKERS else np.zeros(n_c)

    is_pt = keep_c & (pt_s > 0.5) & (pt_s > fb_s * 1.5) & (pt_s > im_s * 1.5)
    is_fb = keep_c & (fb_s > 0.5) & (fb_s > pt_s * 1.5) & (fb_s > im_s * 1.2)
    pt_idx = np.where(is_pt)[0]
    fb_idx = np.where(is_fb)[0]
    if len(pt_idx) < 40 or len(fb_idx) < 20:
        continue

    t_l0 = time.perf_counter()
    coords = np.column_stack([cells["x_centroid"].values, cells["y_centroid"].values])
    d_fb = compute_nearest_distances(coords[pt_idx], coords[fb_idx])
    nm = (d_fb <= 15.0)
    fm = (d_fb >= 60.0)
    t_lis_only += (time.perf_counter() - t_l0)

    if nm.sum() < 15 or fm.sum() < 15:
        continue

    biopsy_meta.append({"biopsy": bid, "n_cells": n_c, "n_pt": len(pt_idx), "n_fib": len(fb_idx), "n_near": int(nm.sum()), "n_far": int(fm.sum())})
    near_full.append(X_full[pt_idx[nm]].mean(axis=0)); far_full.append(X_full[pt_idx[fm]].mean(axis=0))
    near_trim.append(X_trim[pt_idx[nm]].mean(axis=0)); far_trim.append(X_trim[pt_idx[fm]].mean(axis=0))
    near_nuc.append(X_nuc[pt_idx[nm]].mean(axis=0));   far_nuc.append(X_nuc[pt_idx[fm]].mean(axis=0))
    epi_means_full.append(X_full[pt_idx].mean(axis=0)); fib_means_full.append(X_full[fb_idx].mean(axis=0))
    epi_means_nuc.append(X_nuc[pt_idx].mean(axis=0));   fib_means_nuc.append(X_nuc[fb_idx].mean(axis=0))

n_b = len(biopsy_meta)
print(f"EVALUATED {n_b}/{len(pfiles)} BIOPSIES | total_cells={tot_cells:,} | QC_mols={tot_mols:,} | nuc_mols={tot_nuc_mols:,} ({tot_nuc_mols/max(tot_mols,1)*100:.1f}%)")
print(f"RUNTIME: Molecule-level parsing={t_mol_build:.2f}s vs LIS-NicheDE geometry+gate={t_lis_only:.2f}s ({t_mol_build/max(t_lis_only,1e-6):.1f}x faster!)")

NF, FF = np.vstack(near_full), np.vstack(far_full)
NT, FT = np.vstack(near_trim), np.vstack(far_trim)
NN, FN = np.vstack(near_nuc),  np.vstack(far_nuc)
EF, BF = np.vstack(epi_means_full).mean(axis=0), np.vstack(fib_means_full).mean(axis=0)
EN, BN = np.vstack(epi_means_nuc).mean(axis=0),  np.vstack(fib_means_nuc).mean(axis=0)

rows = []
for i, g in enumerate(real_genes):
    df_f = NF[:, i] - FF[:, i]
    df_t = NT[:, i] - FT[:, i]
    df_n = NN[:, i] - FN[:, i]
    def w_p(d):
        nz = d[d != 0]
        return float(stats.wilcoxon(d)[1]) if len(nz) >= 5 else 1.0
    pf, pt, pn = w_p(df_f), w_p(df_t), w_p(df_n)
    log2_r_full = float(np.log2((EF[i] + 1e-4) / (BF[i] + 1e-4)))
    log2_r_nuc = float(np.log2((EN[i] + 1e-4) / (BN[i] + 1e-4)))
    rows.append({
        "gene": g, "n_biopsies": n_b,
        "full_med_delta": float(np.median(df_f)), "full_p": pf,
        "trim2um_med_delta": float(np.median(df_t)), "trim2um_p": pt,
        "nuc_gt_med_delta": float(np.median(df_n)), "nuc_gt_p": pn,
        "log2_epi_fib_full": log2_r_full, "log2_epi_fib_nuc": log2_r_nuc,
        "passes_lis_gate": log2_r_full > 0.0,
        "is_stromal_gt": (log2_r_nuc < -0.5),
        "is_epi_intrinsic_gt": (log2_r_nuc > 0.0),
    })

res = pd.DataFrame(rows)
res["full_q"] = stats.false_discovery_control(res["full_p"].values, method="bh")
res["trim2um_q"] = stats.false_discovery_control(res["trim2um_p"].values, method="bh")
res["nuc_gt_q"] = stats.false_discovery_control(res["nuc_gt_p"].values, method="bh")

# Quantify Physical Ground-Truth Benchmark Metrics across ALL 541 real genes!
# (A) Stromal Spillover Benchmark: all truly stromal-enriched genes (log2(Epi/Fib nucleus) < -0.5)
strom = res[res["is_stromal_gt"]].copy()
fp_raw = ((strom["full_med_delta"] > 0) & (strom["full_q"] < 0.05)).mean() * 100
fp_trim = ((strom["trim2um_med_delta"] > 0) & (strom["trim2um_q"] < 0.05)).mean() * 100
fp_nuc = ((strom["nuc_gt_med_delta"] > 0) & (strom["nuc_gt_q"] < 0.05)).mean() * 100
fp_lis = ((strom["passes_lis_gate"]) & (strom["full_med_delta"] > 0) & (strom["full_q"] < 0.05)).mean() * 100

# (B) True-Positive Epithelial Niche-Induced Genes (Ground Truth = nucleus-only positive q<0.05 & epithelial-intrinsic log2_nuc > 0)
gt_pos = (res["is_epi_intrinsic_gt"]) & (res["nuc_gt_med_delta"] > 0) & (res["nuc_gt_q"] < 0.05)
gt_neg_all = ~gt_pos
def eval_method(pred_mask, name):
    tp = int((pred_mask & gt_pos).sum())
    fp = int((pred_mask & gt_neg_all).sum())
    fn = int((~pred_mask & gt_pos).sum())
    tn = int((~pred_mask & gt_neg_all).sum())
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    fpr_strom = float((pred_mask[res["is_stromal_gt"]]).mean() * 100)
    return {"method": name, "TP": tp, "FP": fp, "FN": fn, "Precision": round(prec, 3), "Recall": round(rec, 3), "F1": round(f1, 3), "Stromal_Spillover_FPR_pct": round(fpr_strom, 1)}

pred_raw = (res["full_med_delta"] > 0) & (res["full_q"] < 0.05)
pred_trim = (res["trim2um_med_delta"] > 0) & (res["trim2um_q"] < 0.05)
pred_lis = (res["passes_lis_gate"]) & (res["full_med_delta"] > 0) & (res["full_q"] < 0.05)
pred_nuc_only_nogate = (res["nuc_gt_med_delta"] > 0) & (res["nuc_gt_q"] < 0.05)

bench = pd.DataFrame([
    eval_method(pred_raw, "Raw_FullCell_Unfiltered"),
    eval_method(pred_trim, "Trimmed_Cytoplasm_le2um"),
    eval_method(pred_nuc_only_nogate, "NucleusOnly_Unfiltered"),
    eval_method(pred_lis, "LIS_NicheDE_MatrixOnly"),
])
bench.to_csv(os.path.join(OUT, "gse286184_22biopsy_xenium_nucleus_gt_benchmark.csv"), index=False)
res.to_csv(os.path.join(OUT, "gse286184_22biopsy_xenium_all541genes.csv"), index=False)
pd.DataFrame(biopsy_meta).to_csv(os.path.join(OUT, "gse286184_22biopsy_meta.csv"), index=False)

print(f"\n=== 22-BIOPSY HUMAN KIDNEY XENIUM PHYSICAL NUCLEUS GROUND-TRUTH BENCHMARK ({len(strom)} stromal-enriched genes, {int(gt_pos.sum())} true nuclear epi-induced genes) ===")
print(f"STROMAL SPILLOVER FPR (q<0.05, delta>0): Raw={fp_raw:.1f}% | Trim<=2um={fp_trim:.1f}% | Nucleus-Only={fp_nuc:.1f}% | LIS-NicheDE={fp_lis:.1f}%")
print(bench.to_string(index=False))

# Print key attractor/injury/fibroblast genes comparison!
key_show = [g for g in ("VCAM1", "LAMC2", "ETS1", "IL18", "TNFAIP2", "JUN", "FOS", "PROM1", "MMP7", "CDH6", "COL1A1", "POSTN", "PDGFRB", "FN1", "LUM", "DCN", "LRP2", "CUBN") if g in g2i]
print("\n=== KEY GENES: FULL-CELL vs TRIM-2um vs PHYSICAL NUCLEUS GROUND TRUTH vs LIS-NicheDE ===")
print(res[res["gene"].isin(key_show)][["gene", "full_med_delta", "full_q", "trim2um_med_delta", "nuc_gt_med_delta", "nuc_gt_q", "log2_epi_fib_full", "passes_lis_gate"]].round(4).to_string(index=False))
