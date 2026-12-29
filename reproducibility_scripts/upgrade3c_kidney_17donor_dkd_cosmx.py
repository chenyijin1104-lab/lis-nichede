import os, sys
import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
sys.path.insert(0, os.path.join(WS, "lis_nichede"))
from lis_nichede.spatial import compute_nearest_distances

H5AD = r"./data_raw\stage16_upgrade3_spatial\GSE325587\GSE325587_ALL_SLIDES_processed_object.h5ad"
OUT = os.path.join(WS, "results", "stage16_upgrades", "upgrade3_spatial_benchmark")
os.makedirs(OUT, exist_ok=True)

attr_df = pd.read_excel(os.path.join(WS, "manuscript", "Source_Data_Nature_v3.xlsx"), sheet_name="Fig1_Attractor_74Genes")
UP58 = set(attr_df[attr_df["direction"] == "UP_58"][attr_df.columns[0]].astype(str).str.strip())
STROMAL_NEG_CTRL = ["COL1A1", "COL1A2", "COL3A1", "ACTA2", "TIMP1", "LUM", "DCN", "FN1", "VIM", "TAGLN", "COL6A1", "COL6A2", "COL4A1", "COL5A1"]

print("LOADING GSE325587 (17-DONOR HUMAN KIDNEY DKD COSMX, 383K CELLS)...")
adata = ad.read_h5ad(H5AD)
obs = adata.obs.copy()

# Determine coordinate scale: CosMx pixel -> micron (check x/y range and NANOSTRING_Area)
# In CosMx, global pixel is 0.12028 um/px (if x range ~ 30,000-150,000 px -> ~3.6-18 mm tissue!)
x_span = float(obs["x"].max() - obs["x"].min())
um_per_unit = 0.12028 if x_span > 20000 else 1.0
print(f"X_SPAN={x_span:.1f} -> using um_per_unit={um_per_unit}")

# Check if X is raw counts or log-normalized
x_max = float(adata.X[:500].max())
print(f"X_SAMPLE_MAX={x_max:.2f}")

genes_avail = list(adata.var_names)
g2i = {g: i for i, g in enumerate(genes_avail)}
targets = sorted(UP58 & set(genes_avail)) + (["IL32"] if "IL32" in g2i else [])
neg_ctrls = [g for g in STROMAL_NEG_CTRL if g in g2i]
test_genes = targets + neg_ctrls

# Extract clean donor IDs (17 unique donors: Ctrl_1..3 + DKD_1-1..DKD_4-4)
obs["donor"] = obs["NANOSTRING_fovAnnotation"].astype(str)
valid_d = ~obs["donor"].isin(["Unassigned", "-1", "nan", "None"])
obs["ct"] = obs["Cell annotation tubules combined"].astype(str)
obs["res_ct"] = obs["Resident_cell_annotation"].astype(str)

# Clean log1p-CP10k matrix for ONLY test_genes (fast & memory-safe!)
X_sub = adata[:, [g2i[g] for g in test_genes]].X
if hasattr(X_sub, "toarray"):
    X_sub = X_sub.toarray()
X_sub = np.asarray(X_sub, dtype=np.float32)
if x_max > 25.0:
    tot_c = np.maximum(pd.to_numeric(obs["Number of mRNA transcripts"], errors="coerce").fillna(100.0).values, 1.0)[:, None]
    X_sub = np.log1p(X_sub / tot_c * 1e4)

# 1. Donor-level DKD vs Control & HAVCR1+ Injured PT vs HAVCR1- Healthy PT validation!
up_idx = [i for i, g in enumerate(test_genes) if g in UP58]
obs["UP18_score"] = X_sub[:, up_idx].mean(axis=1)
if "IL32" in test_genes:
    obs["IL32_expr"] = X_sub[:, test_genes.index("IL32")]

pt_mask = valid_d & obs["ct"].isin(["Proximal Tubule", "proliferate proximal tubule (from NanoString)"])
fib_mask = valid_d & obs["ct"].isin(["Fibroblast", "Myofibroblast"])
print(f"VALID DONORS={obs.loc[valid_d, 'donor'].nunique()} | PT_CELLS={int(pt_mask.sum()):,} | FIB_CELLS={int(fib_mask.sum()):,}")

# Donor-level progression across Control -> DKD_I -> DKD_II -> DKD_III -> DKD_IV
don_stage = obs[pt_mask].groupby(["donor", "Treatment_expanded"], observed=True).agg(
    n_pt=("UP18_score", "size"),
    mean_UP18=("UP18_score", "mean"),
    frac_HAVCR1_pos=("res_ct", lambda s: (s == "Injured Proximal Tubule HAVCR1+").mean()),
).reset_index()
stage_ord = {"Control": 0, "DKD_I": 1, "DKD_II": 2, "DKD_III": 3, "DKD_IV": 4}
don_stage["stage_num"] = don_stage["Treatment_expanded"].map(stage_ord)
don_stage = don_stage.dropna(subset=["stage_num"]).sort_values(["stage_num", "donor"])
r_st, p_st = stats.spearmanr(don_stage["stage_num"], don_stage["mean_UP18"])
dkd_v = don_stage[don_stage["stage_num"] > 0]["mean_UP18"]
ctl_v = don_stage[don_stage["stage_num"] == 0]["mean_UP18"]
_, p_dkd_ctl = stats.mannwhitneyu(dkd_v, ctl_v, alternative="two-sided")
don_stage.to_csv(os.path.join(OUT, "gse325587_17donor_kidney_dkd_staging.csv"), index=False)
print(f"\n=== 17-DONOR KIDNEY COSMX PT ATTRACTOR STAGING (Control n={len(ctl_v)} vs DKD n={len(dkd_v)}) ===")
print(f"  Stage 0->4 Spearman rho={r_st:+.4f}, p={p_st:.4g} | DKD vs Ctrl med={dkd_v.median():.4f} vs {ctl_v.median():.4f}, MW p={p_dkd_ctl:.4g}")

# Within-donor paired HAVCR1+ Injured PT vs HAVCR1- Healthy PT (paired Wilcoxon across all 17 donors!)
h_pos = obs[valid_d & (obs["res_ct"] == "Injured Proximal Tubule HAVCR1+")].groupby("donor")["UP18_score"].mean()
h_neg = obs[valid_d & (obs["res_ct"] == "Proximal tubule HAVCR1-")].groupby("donor")["UP18_score"].mean()
common_d = sorted(set(h_pos.index) & set(h_neg.index))
d_hav = h_pos.loc[common_d].values - h_neg.loc[common_d].values
_, p_hav = stats.wilcoxon(d_hav)
print(f"  Paired HAVCR1+ vs HAVCR1- PT across n={len(common_d)} donors: {(d_hav > 0).sum()}/{len(common_d)} positive, med_delta={np.median(d_hav):+.4f}, Wilcoxon p={p_hav:.3e}")

# 2. TRUE DONOR-LEVEL PAIRED LIS-NicheDE across ALL 14 DKD donors (Near <=15 um vs Far >=60 um from Fibroblast/Myofibroblast!)
near_rows, far_rows = [], []
pt_means_all, fib_means_all = [], []
used_donors = []

for don in sorted(obs.loc[valid_d, "donor"].unique()):
    dm = (obs["donor"].values == don)
    pi = np.where(dm & pt_mask.values)[0]
    fi = np.where(dm & fib_mask.values)[0]
    if len(pi) < 50 or len(fi) < 25:
        continue
    # Compute nearest distance strictly within same slide/FOV-coordinate space
    c_pt = np.column_stack([obs["x"].values[pi] * um_per_unit, obs["y"].values[pi] * um_per_unit])
    c_fb = np.column_stack([obs["x"].values[fi] * um_per_unit, obs["y"].values[fi] * um_per_unit])
    dists = compute_nearest_distances(c_pt, c_fb)
    nm = (dists <= 15.0)
    fm = (dists >= 60.0)
    if nm.sum() < 20 or fm.sum() < 20:
        continue
    used_donors.append((don, len(pi), len(fi), int(nm.sum()), int(fm.sum())))
    near_rows.append(X_sub[pi[nm]].mean(axis=0))
    far_rows.append(X_sub[pi[fm]].mean(axis=0))
    pt_means_all.append(X_sub[pi].mean(axis=0))
    fib_means_all.append(X_sub[fi].mean(axis=0))

N_arr, F_arr = np.vstack(near_rows), np.vstack(far_rows)
EP_m, FB_m = np.vstack(pt_means_all).mean(axis=0), np.vstack(fib_means_all).mean(axis=0)
print(f"\nDONOR-LEVEL LIS-NicheDE EVALUATED ON n={len(used_donors)} INDEPENDENT HUMAN KIDNEY DONORS!")

lis_rows = []
for i, g in enumerate(test_genes):
    is_neg = g in neg_ctrls
    diffs = N_arr[:, i] - F_arr[:, i]
    nz = diffs[diffs != 0]
    _, pw = stats.wilcoxon(diffs) if len(nz) >= 5 else (np.nan, 1.0)
    log2_r = float(np.log2((EP_m[i] + 1e-4) / (FB_m[i] + 1e-4)))
    lis_rows.append({
        "gene": g, "gene_class": "Stromal_NegCtrl" if is_neg else "Attractor_Target",
        "n_donors": len(used_donors), "median_delta": float(np.median(diffs)),
        "pct_donors_pos": float((diffs > 0).mean() * 100),
        "raw_wilcoxon_p": float(pw), "log2_pt_fib_ratio": log2_r, "passes_lis_gate": log2_r > 0.0,
    })

ldf = pd.DataFrame(lis_rows)
m_gt = (ldf["gene_class"] == "Attractor_Target") & (ldf["passes_lis_gate"])
ldf["q_bh_gated_targets"] = np.nan
if m_gt.sum() > 0:
    ldf.loc[m_gt, "q_bh_gated_targets"] = stats.false_discovery_control(ldf.loc[m_gt, "raw_wilcoxon_p"].values, method="bh")
ldf = ldf.sort_values(["gene_class", "passes_lis_gate", "raw_wilcoxon_p"], ascending=[True, False, True])
ldf.to_csv(os.path.join(OUT, "gse325587_17donor_kidney_cosmx_lis_nichede.csv"), index=False)

neg_sub = ldf[ldf["gene_class"] == "Stromal_NegCtrl"]
raw_fp = ((neg_sub["raw_wilcoxon_p"] < 0.05) & (neg_sub["median_delta"] > 0)).mean() * 100
gated_fp = ((neg_sub["passes_lis_gate"]) & (neg_sub["raw_wilcoxon_p"] < 0.05) & (neg_sub["median_delta"] > 0)).mean() * 100
print(f"STROMAL SPILLOVER FPR ({len(neg_sub)} stromal controls): Raw={raw_fp:.1f}% -> LIS-NicheDE Gated={gated_fp:.1f}%")
print(ldf.round(4).to_string(index=False))
