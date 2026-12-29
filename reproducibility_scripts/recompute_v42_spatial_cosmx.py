import os, sys
import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
sys.path.insert(0, os.path.join(WS, "lis_nichede"))
from lis_nichede.spatial import compute_nearest_distances

OUT = os.path.join(WS, "results", "stage17_v42_verified_repairs")
os.makedirs(OUT, exist_ok=True)
attr_df = pd.read_csv(os.path.join(WS, "results", "stage15_v31_repairs", "universal_4organ_epi_attractor_74genes.csv"))
UP58 = set(attr_df[attr_df["direction"] == "UP_58"].iloc[:, 0].astype(str).str.strip())
STROMAL_NEG = ["COL1A1", "COL1A2", "COL3A1", "ACTA2", "TIMP1", "LUM", "DCN", "FN1", "VIM", "TAGLN", "COL6A1", "COL6A2", "COL4A1", "COL5A1"]

# =========================================================================
# 2. GSE325587: Exact assigned QC cells + Unisolated vs Strictly Isolated HAVCR1- PT!
# =========================================================================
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
print(f"[2] GSE325587: raw={len(obs):,} | assigned_17donors={int(valid_d.sum()):,} | assigned_QC_ge20={int(qc_cell.sum()):,}")

X_sub = adata[:, [g2i[g] for g in test_genes]].X
if hasattr(X_sub, "toarray"): X_sub = X_sub.toarray()
X_sub = np.asarray(X_sub, dtype=np.float32)
if float(adata.X[:500].max()) > 25.0:
    X_sub = np.log1p(X_sub / np.maximum(cnts, 1.0)[:, None] * 1e4)

pt_all = qc_cell & obs["Cell annotation tubules combined"].astype(str).isin(["Proximal Tubule", "proliferate proximal tubule (from NanoString)"])
pt_neg = qc_cell & (obs["Resident_cell_annotation"].astype(str) == "Proximal tubule HAVCR1-")
pt_pos = qc_cell & (obs["Resident_cell_annotation"].astype(str) == "Injured Proximal Tubule HAVCR1+")
fib_m = qc_cell & obs["Cell annotation tubules combined"].astype(str).isin(["Fibroblast", "Myofibroblast"])
imm_m = qc_cell & (~obs["Immune_cell_annotation"].astype(str).isin(["nan", "None", "Unassigned", "Not immune", "Resident", ""]))

# Check Immune_cell_annotation values cleanly
print("  Immune_cell_annotation values:", obs["Immune_cell_annotation"].astype(str).value_counts().head(6).to_dict())
imm_m = qc_cell & obs["Cell annotation tubules combined"].astype(str).str.contains("Macrophage|T cell|B cell|Immune|Monocyte|NK|Plasma|Dendritic|Mast|Neutrophil", case=False, na=False)
print(f"  PT_all={int(pt_all.sum()):,} | PT_HAVCR1-={int(pt_neg.sum()):,} | PT_HAVCR1+={int(pt_pos.sum()):,} | Fib={int(fib_m.sum()):,} | Imm={int(imm_m.sum()):,}")

uniso_d, iso_d, ep_all, fb_all = [], [], [], []
don_long = []
for don in sorted(obs.loc[valid_d, "donor"].unique()):
    dm = (obs["donor"].values == don)
    pi, fi = np.where(dm & pt_all.values)[0], np.where(dm & fib_m.values)[0]
    if len(pi) < 50 or len(fi) < 25: continue
    c_pi = np.column_stack([obs["x"].values[pi] * um_per_unit, obs["y"].values[pi] * um_per_unit])
    c_fi = np.column_stack([obs["x"].values[fi] * um_per_unit, obs["y"].values[fi] * um_per_unit])
    d_fb = compute_nearest_distances(c_pi, c_fi)
    nm, fm = (d_fb <= 15.0), (d_fb >= 60.0)
    if nm.sum() >= 20 and fm.sum() >= 20:
        dd = X_sub[pi[nm]].mean(axis=0) - X_sub[pi[fm]].mean(axis=0)
        uniso_d.append(dd); ep_all.append(X_sub[pi].mean(axis=0)); fb_all.append(X_sub[fi].mean(axis=0))
        for gi, g in enumerate(test_genes):
            don_long.append({"donor": don, "mode": "Unisolated_AllPT", "gene": g, "delta": float(dd[gi])})

    # Strictly laterally isolated HAVCR1- PT (>30 um from HAVCR1+ PT & >20 um from immune)
    pni = np.where(dm & pt_neg.values)[0]
    ppi = np.where(dm & pt_pos.values)[0]
    imi = np.where(dm & imm_m.values)[0]
    if len(pni) >= 50:
        c_pni = np.column_stack([obs["x"].values[pni] * um_per_unit, obs["y"].values[pni] * um_per_unit])
        ok_iso = np.ones(len(pni), dtype=bool)
        if len(ppi) > 0:
            ok_iso &= (compute_nearest_distances(c_pni, np.column_stack([obs["x"].values[ppi]*um_per_unit, obs["y"].values[ppi]*um_per_unit])) > 30.0)
        if len(imi) > 0:
            ok_iso &= (compute_nearest_distances(c_pni, np.column_stack([obs["x"].values[imi]*um_per_unit, obs["y"].values[imi]*um_per_unit])) > 20.0)
        pni_iso = pni[ok_iso]
        if len(pni_iso) >= 40:
            c_iso = np.column_stack([obs["x"].values[pni_iso] * um_per_unit, obs["y"].values[pni_iso] * um_per_unit])
            d_fb2 = compute_nearest_distances(c_iso, c_fi)
            nm2, fm2 = (d_fb2 <= 15.0), (d_fb2 >= 60.0)
            if nm2.sum() >= 15 and fm2.sum() >= 15:
                dd2 = X_sub[pni_iso[nm2]].mean(axis=0) - X_sub[pni_iso[fm2]].mean(axis=0)
                iso_d.append(dd2)
                for gi, g in enumerate(test_genes):
                    don_long.append({"donor": don, "mode": "Isolated_HAVCR1neg_PT", "gene": g, "delta": float(dd2[gi])})

U_arr, I_arr = np.vstack(uniso_d), np.vstack(iso_d)
EP_m, FB_m = np.vstack(ep_all).mean(axis=0), np.vstack(fb_all).mean(axis=0)
rows_k = []
for i, g in enumerate(test_genes):
    is_neg = g in neg_ctrls
    lr = float(np.log2((EP_m[i] + 1e-4) / (FB_m[i] + 1e-4)))
    du, di = U_arr[:, i], I_arr[:, i]
    pu = float(stats.wilcoxon(du).pvalue) if np.sum(du != 0) >= 5 else 1.0
    pi_ = float(stats.wilcoxon(di).pvalue) if np.sum(di != 0) >= 5 else 1.0
    rows_k.append({"gene": g, "gene_class": "Stromal_NegCtrl" if is_neg else "Attractor_Target",
                   "n_donors_uniso": len(U_arr), "uniso_med": float(np.median(du)), "uniso_p": pu,
                   "n_donors_iso": len(I_arr), "iso_med": float(np.median(di)), "iso_p": pi_,
                   "log2_pt_fib": lr, "passes_lis_gate": lr > 0.0})
kdf = pd.DataFrame(rows_k)
mg = (kdf["gene_class"] == "Attractor_Target") & (kdf["passes_lis_gate"])
kdf["uniso_q_bh"] = np.nan; kdf["iso_q_bh"] = np.nan
kdf.loc[mg, "uniso_q_bh"] = stats.false_discovery_control(kdf.loc[mg, "uniso_p"].values, method="bh")
kdf.loc[mg, "iso_q_bh"] = stats.false_discovery_control(kdf.loc[mg, "iso_p"].values, method="bh")
kdf.to_csv(os.path.join(OUT, "gse325587_v42_17donor_unisolated_vs_isolated.csv"), index=False)
pd.DataFrame(don_long).to_csv(os.path.join(OUT, "gse325587_v42_donor_deltas_long.csv"), index=False)
print(f"  Unisolated n={len(U_arr)} donors -> {(kdf.loc[mg,'uniso_q_bh']<0.05).sum()}/{mg.sum()} q<0.05 | Isolated HAVCR1- PT n={len(I_arr)} donors -> {(kdf.loc[mg,'iso_q_bh']<0.05).sum()}/{mg.sum()} q<0.05 (top: {kdf.loc[mg].sort_values('iso_p')[['gene','iso_med','iso_p','iso_q_bh']].head(4).to_dict('records')})")

# =========================================================================
# 3. GSE312698: 4-Slide Pure Hepatocytes (PureHep, excl. cholangiocytes!) vs Pooled
# =========================================================================
D31 = r"./data_raw\stage16_upgrade3_spatial\GSE312698_Liver_MASLD_CosMx"
HEP_M = ["APOA1", "TTR", "SERPINA1", "APOE", "GLUL", "ASS1", "CYP3A4", "CYP2E1", "ALB", "FGA", "FGB", "HP"]
CHOL_M = ["KRT7", "KRT19", "EPCAM", "SOX9", "SPP1"]
FIB_M = ["COL1A1", "COL1A2", "COL3A1", "ACTA2", "DCN", "LUM", "TIMP1", "PDGFRB"]
IMM_M = ["PTPRC", "CD68", "CD163", "C1QA", "C1QB", "LYZ", "CD3E", "CD3D", "CD14"]
slide_rows = []
tot_liv_qc = 0
for sp in ["GSM9351704_Leuven_1", "GSM9351705_Leuven_2", "GSM9351706_Leuven_3", "GSM9351707_Leuven_4"]:
    meta = pd.read_csv(os.path.join(D31, f"{sp}_metadata_file.csv.gz"))
    va = (meta["Area"] > 0) & (meta["Area.um2"] > 0)
    upp = float(np.median(np.sqrt(meta.loc[va, "Area.um2"] / meta.loc[va, "Area"])))
    expr = pd.read_csv(os.path.join(D31, f"{sp}_exprMat_file.csv.gz"))
    df = meta[["fov", "cell_ID", "CenterX_global_px", "CenterY_global_px", "nCount_RNA"]].merge(expr, on=["fov", "cell_ID"])
    df = df[df["nCount_RNA"] >= 20].reset_index(drop=True)
    tot_liv_qc += len(df)
    gcols = [c for c in expr.columns if c not in ("fov", "cell_ID") and not c.startswith(("NegPrb", "SystemControl", "FalseCode"))]
    X = df[gcols].values.astype(np.float32)
    X = np.log1p(X / np.maximum(X.sum(axis=1, keepdims=True), 1.0) * 1e4)
    g2j = {g: i for i, g in enumerate(gcols)}
    sc = lambda gs: X[:, [g2j[g] for g in gs if g in g2j]].mean(axis=1)
    sh, sf, si, sch = sc(HEP_M), sc(FIB_M), sc(IMM_M), sc(CHOL_M)
    is_fib = (sf >= np.quantile(sf, 0.90)) & (sf > sh) & (sf > si) & (sf > 0.8)
    is_pure_hep = (sh >= np.quantile(sh, 0.35)) & (sch < np.quantile(sch, 0.92)) & (sf < np.quantile(sf, 0.70)) & (si < np.quantile(si, 0.75)) & (~is_fib)
    coords = np.column_stack([df["CenterX_global_px"].values * upp, df["CenterY_global_px"].values * upp])
    hi, fi = np.where(is_pure_hep)[0], np.where(is_fib)[0]
    dfb = compute_nearest_distances(coords[hi], coords[fi])
    nm, fm = (dfb <= 15.0), (dfb >= 60.0)
    for g in ["ITGB8", "IL32", "MMP7", "GDF15", "KRT7", "COL1A1", "TIMP1"]:
        if g not in g2j: continue
        gi = g2j[g]
        slide_rows.append({"slide": sp, "gene": g, "n_purehep_near": int(nm.sum()), "n_purehep_far": int(fm.sum()),
                           "purehep_delta": float(X[hi[nm], gi].mean() - X[hi[fm], gi].mean()),
                           "log2_hep_fib": float(np.log2((X[hi, gi].mean() + 1e-4) / (X[fi, gi].mean() + 1e-4)))})
sdf = pd.DataFrame(slide_rows)
sdf.to_csv(os.path.join(OUT, "gse312698_v42_purehep_4slides.csv"), index=False)
print(f"\n[3] GSE312698 PURE HEPATOCYTES (4 slides, {tot_liv_qc:,} QC cells, cholangiocytes strictly excluded):")
for g, grp in sdf.groupby("gene"):
    vals = [round(v, 4) for v in grp["purehep_delta"].values]
    print(f"  {g:8s}: slides_pos={(grp['purehep_delta']>0).sum()}/4 | med={grp['purehep_delta'].median():+.4f} | log2_r={grp['log2_hep_fib'].mean():+.3f} | per_slide={vals}")
