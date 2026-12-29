import glob, gzip, os, sys, time, tracemalloc
import anndata as ad
import numpy as np
import pandas as pd
from scipy import spatial, stats
import torch
import scvi
from scvi.external import RESOLVI

WS = r"."
sys.path.insert(0, os.path.join(WS, "lis_nichede"))
from lis_nichede.spatial import compute_nearest_distances

OUT = os.path.join(WS, "results", "stage19_v44_spatial_benchmark")
os.makedirs(OUT, exist_ok=True)

scvi.settings.seed = 42
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("medium")
print(f"PyTorch {torch.__version__} | CUDA={torch.cuda.is_available()} | Device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)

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
X_counts_list, coords_list, obs_list = [], [], []

for pf in pfiles:
    pref = pf.replace("_transcripts.parquet.gz", "")
    bid = os.path.basename(pref)
    cells = pd.read_csv(pref + "_cells.csv.gz")
    sig = (len(cells), round(float(cells["x_centroid"].sum()), 1), round(float(cells["y_centroid"].sum()), 1))
    if sig in seen_sig:
        continue
    seen_sig.add(sig)

    tp = pd.read_parquet(gzip.open(pf, "rb"), columns=["cell_id", "overlaps_nucleus", "feature_name", "qv"])
    tp = tp[(tp["qv"] >= 20.0) & (tp["feature_name"].isin(real_genes)) & (tp["cell_id"] != "UNASSIGNED")]

    cids = cells["cell_id"].astype(str).values
    c2i = {c: i for i, c in enumerate(cids)}
    tp_ci = tp["cell_id"].astype(str).map(c2i)
    ok = tp_ci.notna().values
    ci = tp_ci.values[ok].astype(np.int32)
    gi = tp["feature_name"].map(g2i).values[ok].astype(np.int32)
    is_nuc = (tp["overlaps_nucleus"].values[ok] == 1)
    n_c = len(cids)

    mat_full = np.zeros((n_c, N_G), dtype=np.float32)
    np.add.at(mat_full, (ci, gi), 1.0)
    mat_nuc = np.zeros((n_c, N_G), dtype=np.float32)
    np.add.at(mat_nuc, (ci[is_nuc], gi[is_nuc]), 1.0)

    cnt_full = mat_full.sum(axis=1)
    cnt_nuc = mat_nuc.sum(axis=1)
    X_nuc = np.log1p(mat_nuc / np.maximum(cnt_nuc[:, None], 1.0) * 1e4)
    keep_c = (cnt_full >= 15) & (cnt_nuc >= 5)

    pt_s = X_nuc[:, [g2i[g] for g in PT_M]].mean(axis=1)
    fb_s = X_nuc[:, [g2i[g] for g in FB_M]].mean(axis=1)
    im_s = X_nuc[:, [g2i[g] for g in IM_M]].mean(axis=1)
    is_pt = keep_c & (pt_s > 0.5) & (pt_s > fb_s * 1.5) & (pt_s > im_s * 1.5)
    is_fb = keep_c & (fb_s > 0.5) & (fb_s > pt_s * 1.5) & (fb_s > im_s * 1.2)
    pi, fi = np.where(is_pt)[0], np.where(is_fb)[0]
    if len(pi) < 40 or len(fi) < 20:
        continue

    coords = np.column_stack([cells["x_centroid"].values, cells["y_centroid"].values]).astype(np.float32)
    dfb = compute_nearest_distances(coords[pi], coords[fi])
    nm, fm = (dfb <= 15.0), (dfb >= 60.0)
    if nm.sum() < 15 or fm.sum() < 15:
        continue

    kc = np.where(keep_c)[0]
    arm = np.full(n_c, "Other", dtype=object)
    arm[fi] = "Fibroblast"
    arm[pi] = "PT_Mid"
    arm[pi[nm]] = "PT_Near"
    arm[pi[fm]] = "PT_Far"

    lineage = np.full(n_c, "Other", dtype=object)
    lineage[is_pt] = "PT"
    lineage[is_fb] = "Fibroblast"

    X_counts_list.append(mat_full[kc])
    coords_list.append(coords[kc])
    obs_list.append(pd.DataFrame({
        "biopsy_id": bid,
        "cell_id": [f"{bid}_{cids[idx]}" for idx in kc],
        "is_pt": is_pt[kc],
        "is_fb": is_fb[kc],
        "arm": arm[kc],
        "lineage": lineage[kc],
    }))

X_all = np.vstack(X_counts_list).astype(np.float32)
coords_all = np.vstack(coords_list).astype(np.float32)
obs_all = pd.concat(obs_list, ignore_index=True)
obs_all.index = obs_all["cell_id"].astype(str)
print(f"Loaded {X_all.shape}", flush=True)

def evaluate_matrix(X_log1p, mname):
    nf, ff, ef, ffm = [], [], [], []
    bids = obs_all["biopsy_id"].unique()
    for bid in bids:
        bm = (obs_all["biopsy_id"].values == bid)
        nf.append(X_log1p[bm & (obs_all["arm"].values == "PT_Near")].mean(axis=0))
        ff.append(X_log1p[bm & (obs_all["arm"].values == "PT_Far")].mean(axis=0))
        ef.append(X_log1p[bm & obs_all["is_pt"].values].mean(axis=0))
        ffm.append(X_log1p[bm & obs_all["is_fb"].values].mean(axis=0))
    NF, FF = np.vstack(nf), np.vstack(ff)
    EF, FFM = np.vstack(ef).mean(axis=0), np.vstack(ffm).mean(axis=0)
    lr = np.log2((EF + 1e-4) / (FFM + 1e-4))
    pvals, deltas = [], []
    for i in range(N_G):
        d = NF[:, i] - FF[:, i]
        deltas.append(float(np.median(d)))
        pvals.append(float(stats.wilcoxon(d).pvalue) if np.sum(d != 0) >= 5 else 1.0)
    qvals = stats.false_discovery_control(np.array(pvals), method="bh")
    g_rows = []
    for i, g in enumerate(real_genes):
        cls = "Canonical_Stromal_ECM" if g in CANON_STR else ("Canonical_Immune_Endo" if g in CANON_IMM else ("Canonical_Epi_Injury" if g in CANON_INJ7 else "Other_Tubule_Panel"))
        g_rows.append({"method": mname, "gene": g, "bio_class": cls, "n_biopsies": len(bids), "med_delta": deltas[i], "p": pvals[i], "q": qvals[i], "log2_ef": float(lr[i])})
    s_rows = []
    for suffix, use_gate in [("", False), ("_plus_LISGate", True)]:
        ecm_fp = neg_fp = tp6 = tp7 = 0
        for i, g in enumerate(real_genes):
            called = (deltas[i] > 0) and (qvals[i] < 0.05) and (lr[i] > 0.0 if use_gate else True)
            if called:
                if g in CANON_STR: ecm_fp += 1; neg_fp += 1
                elif g in CANON_IMM: neg_fp += 1
                elif g in CANON_INJ6: tp6 += 1; tp7 += 1
                elif g in CANON_INJ7: tp7 += 1
        prec6 = tp6 / max(tp6 + neg_fp, 1); rec6 = tp6 / 6.0; f1_6 = 2 * prec6 * rec6 / max(prec6 + rec6, 1e-9)
        prec7 = tp7 / max(tp7 + neg_fp, 1); rec7 = tp7 / 7.0; f1_7 = 2 * prec7 * rec7 / max(prec7 + rec7, 1e-9)
        s_rows.append({
            "method": mname + suffix, "n_biopsies": len(bids),
            "ECM_5_FP": ecm_fp, "ECM_FPR_pct": round(ecm_fp / 5 * 100, 1),
            "AllNeg17_FP": neg_fp, "AllNeg17_FPR_pct": round(neg_fp / 17 * 100, 1),
            "Active6_TP": tp6, "All7_TP": tp7,
            "Precision_active6": round(prec6, 3), "Recall_active6": round(rec6, 3),
            "F1_active6": round(f1_6, 3), "F1_all7": round(f1_7, 3),
        })
    return s_rows, g_rows

accel = "gpu" if torch.cuda.is_available() else "cpu"
n_neigh = 10
idx_neigh = np.zeros((X_all.shape[0], n_neigh), dtype=np.int64)
dist_neigh = np.full((X_all.shape[0], n_neigh), 1e6, dtype=np.float64)
t_knn = time.perf_counter()
for bid in obs_all["biopsy_id"].unique():
    b_idx = np.where(obs_all["biopsy_id"].values == bid)[0]
    tree_b = spatial.cKDTree(coords_all[b_idx])
    d_b, i_b = tree_b.query(coords_all[b_idx], k=n_neigh + 1)
    idx_neigh[b_idx, :] = b_idx[i_b[:, 1:]]
    dist_neigh[b_idx, :] = (d_b[:, 1:] ** 2)
t_knn = time.perf_counter() - t_knn
print(f"Built exact 10-NN graph in {t_knn:.2f}s", flush=True)

adata_rv = ad.AnnData(X=X_all.copy(), obs=obs_all.copy(), var=pd.DataFrame(index=real_genes))
adata_rv.obsm["X_spatial"] = coords_all.copy()
adata_rv.obsm["index_neighbor"] = idx_neigh
adata_rv.obsm["distance_neighbor"] = dist_neigh

tracemalloc.start()
t0 = time.perf_counter()
RESOLVI.setup_anndata(adata_rv, batch_key="biopsy_id", prepare_data=False)
model_rv = RESOLVI(adata_rv)
model_rv.train(max_epochs=50, batch_size=2048, accelerator=accel)
X_rv_norm = model_rv.get_normalized_expression(library_size=1e4, n_samples=5, batch_size=4096, return_mean=True, return_numpy=True)
X_rv_log = np.log1p(np.maximum(np.asarray(X_rv_norm, dtype=np.float32), 0.0))
t_rv = (time.perf_counter() - t0) + t_knn
_, pk_rv = tracemalloc.get_traced_memory()
tracemalloc.stop()

sr, gr = evaluate_matrix(X_rv_log, "ResolVI_NatureMethods2026")
rt_df = pd.DataFrame([{"method": "ResolVI", "accelerator": accel, "total_18biopsies_sec": round(t_rv, 2), "sec_per_biopsy_mean": round(t_rv / 18.0, 2), "peak_py_mb": round(pk_rv / 1e6, 2)}])
pd.DataFrame(sr).to_csv(os.path.join(OUT, "v44_resolvi_summary.csv"), index=False)
pd.DataFrame(gr).to_csv(os.path.join(OUT, "v44_resolvi_50genes.csv"), index=False)
rt_df.to_csv(os.path.join(OUT, "v44_resolvi_runtimes.csv"), index=False)
print(f"\n[DONE] ResolVI: {t_rv:.1f}s ({accel}) | peak_py_mb={pk_rv/1e6:.1f}")
print(pd.DataFrame(sr).to_string(index=False))
