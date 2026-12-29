import os, sys, time
import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
sys.path.insert(0, os.path.join(WS, "lis_nichede"))
from lis_nichede.spatial import compute_nearest_distances

OUT = os.path.join(WS, "results", "stage19_v44_spatial_benchmark")
os.makedirs(OUT, exist_ok=True)

attr_df = pd.read_csv(os.path.join(WS, "results", "stage15_v31_repairs", "universal_4organ_epi_attractor_74genes.csv"))
UP58 = set(attr_df[attr_df["direction"] == "UP_58"].iloc[:, 0].astype(str).str.strip())
STROMAL_NEG = ["COL1A1", "COL1A2", "COL3A1", "ACTA2", "TIMP1", "LUM", "DCN", "FN1", "VIM", "TAGLN", "COL6A1", "COL6A2", "COL4A1", "COL5A1"]

H5AD = r"./data_raw\stage16_upgrade3_spatial\GSE325587\GSE325587_ALL_SLIDES_processed_object.h5ad"
adata = ad.read_h5ad(H5AD)
obs = adata.obs.copy()
um_per_unit = 0.12028 if float(obs["x"].max() - obs["x"].min()) > 20000 else 1.0
g2i = {g: i for i, g in enumerate(adata.var_names)}
targets = sorted(UP58 & set(g2i)) + (["IL32"] if "IL32" in g2i else [])
neg_ctrls = [g for g in STROMAL_NEG if g in g2i]
test_genes = targets + neg_ctrls

obs["donor"] = obs["NANOSTRING_fovAnnotation"].astype(str)
valid_d = ~obs["donor"].isin(["Unassigned", "-1", "nan", "None"])
cnts = pd.to_numeric(obs["Number of mRNA transcripts"], errors="coerce").fillna(0.0).values
qc_cell = valid_d & (cnts >= 20)

X_sub = adata[:, [g2i[g] for g in test_genes]].X
if hasattr(X_sub, "toarray"):
    X_sub = X_sub.toarray()
X_sub = np.asarray(X_sub, dtype=np.float32)
if float(adata.X[:500].max()) > 25.0:
    X_sub = np.log1p(X_sub / np.maximum(cnts, 1.0)[:, None] * 1e4)

pt_all = qc_cell & obs["Cell annotation tubules combined"].astype(str).isin(["Proximal Tubule", "proliferate proximal tubule (from NanoString)"])
pt_neg = qc_cell & (obs["Resident_cell_annotation"].astype(str) == "Proximal tubule HAVCR1-")
pt_pos = qc_cell & (obs["Resident_cell_annotation"].astype(str) == "Injured Proximal Tubule HAVCR1+")
fib_m = qc_cell & obs["Cell annotation tubules combined"].astype(str).isin(["Fibroblast", "Myofibroblast"])
imm_m = qc_cell & obs["Cell annotation tubules combined"].astype(str).str.contains("Macrophage|T cell|B cell|Immune|Monocyte|NK|Plasma|Dendritic|Mast|Neutrophil", case=False, na=False)

# Precompute donor distances once
don_data = []
for don in sorted(obs.loc[valid_d, "donor"].unique()):
    dm = (obs["donor"].values == don)
    pi = np.where(dm & pt_all.values)[0]
    pni = np.where(dm & pt_neg.values)[0]
    ppi = np.where(dm & pt_pos.values)[0]
    fi = np.where(dm & fib_m.values)[0]
    imi = np.where(dm & imm_m.values)[0]
    if len(pni) < 50 or len(fi) < 25:
        continue
    c_pni = np.column_stack([obs["x"].values[pni] * um_per_unit, obs["y"].values[pni] * um_per_unit])
    c_fi = np.column_stack([obs["x"].values[fi] * um_per_unit, obs["y"].values[fi] * um_per_unit])
    d_fb = compute_nearest_distances(c_pni, c_fi)
    d_les = compute_nearest_distances(c_pni, np.column_stack([obs["x"].values[ppi]*um_per_unit, obs["y"].values[ppi]*um_per_unit])) if len(ppi) else np.full(len(pni), np.inf)
    d_imm = compute_nearest_distances(c_pni, np.column_stack([obs["x"].values[imi]*um_per_unit, obs["y"].values[imi]*um_per_unit])) if len(imi) else np.full(len(pni), np.inf)
    don_data.append({
        "donor": don, "pni": pni, "d_fb": d_fb, "d_les": d_les, "d_imm": d_imm,
        "ep_m": X_sub[pi].mean(axis=0), "fb_m": X_sub[fi].mean(axis=0),
    })

EP_m = np.vstack([d["ep_m"] for d in don_data]).mean(axis=0)
FB_m = np.vstack([d["fb_m"] for d in don_data]).mean(axis=0)
lr = np.log2((EP_m + 1e-4) / (FB_m + 1e-4))
is_neg = np.array([g in neg_ctrls for g in test_genes])
is_tgt_pass = (~is_neg) & (lr > 0.0)

sweep_rows = []
for r_les, r_imm in [(0, 0), (10, 10), (20, 15), (30, 20), (40, 25), (50, 30)]:
    deltas = []
    retained_fracs = []
    for d in don_data:
        ok = (d["d_les"] > r_les) & (d["d_imm"] > r_imm)
        retained_fracs.append(float(np.mean(ok)))
        nm = ok & (d["d_fb"] <= 15.0)
        fm = ok & (d["d_fb"] >= 60.0)
        if nm.sum() >= 15 and fm.sum() >= 15:
            deltas.append(X_sub[d["pni"][nm]].mean(axis=0) - X_sub[d["pni"][fm]].mean(axis=0))
    arr = np.vstack(deltas)
    pvals = np.array([float(stats.wilcoxon(arr[:, i]).pvalue) if np.sum(arr[:, i] != 0) >= 5 else 1.0 for i in range(len(test_genes))])
    meds = np.median(arr, axis=0)
    q_tgt = stats.false_discovery_control(pvals[is_tgt_pass], method="bh")
    n_neg_raw = int(((meds[is_neg] > 0) & (pvals[is_neg] < 0.05)).sum())
    n_neg_lis = int(((meds[is_neg] > 0) & (pvals[is_neg] < 0.05) & (lr[is_neg] > 0.0)).sum())
    n_tgt_q05 = int(((meds[is_tgt_pass] > 0) & (q_tgt < 0.05)).sum())
    n_tgt_p05 = int(((meds[is_tgt_pass] > 0) & (pvals[is_tgt_pass] < 0.05)).sum())
    tpm1_i = test_genes.index("TPM1")
    tpm1_q = float(q_tgt[list(np.where(is_tgt_pass)[0]).index(tpm1_i)])
    sweep_rows.append({
        "r_lesion_excl_um": r_les,
        "r_immune_excl_um": r_imm,
        "n_donors": len(deltas),
        "med_pt_retained_pct": round(float(np.median(retained_fracs)) * 100, 1),
        "pre_gate_stromal_FP": n_neg_raw,
        "post_LIS_stromal_FP": n_neg_lis,
        "targets_p_lt_005": n_tgt_p05,
        "targets_q_lt_005": n_tgt_q05,
        "TPM1_med_delta": round(float(meds[tpm1_i]), 4),
        "TPM1_p": round(float(pvals[tpm1_i]), 5),
        "TPM1_q": round(tpm1_q, 5),
    })

sdf = pd.DataFrame(sweep_rows)
sdf.to_csv(os.path.join(OUT, "v44_cosmx17_isolation_buffer_sweep.csv"), index=False)
print("=== GSE325587 17-DONOR COSMX LATERAL ISOLATION BUFFER SWEEP ===")
print(sdf.to_string(index=False))
