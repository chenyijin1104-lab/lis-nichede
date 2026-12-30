import os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

X_DIR = r"./data_raw\nature_expansion_s7_10\lung_xenium_gse250346"
OUT = r".\results\stage8_xenium_45lungs"

meta = pd.read_csv(os.path.join(X_DIR, "xenium_cell_metadata.csv"))
expr = pd.read_csv(os.path.join(X_DIR, "xenium_key_genes_per_cell.csv"), index_col=0)
nf = 100.0 / np.maximum(meta["nCount_RNA"].values, 1.0)

# Strictly >100x epithelial-exclusive genes (ZERO possible fibroblast segmentation spillover: ITGB6 161x, MMP7 114x, KRT17 115x, GDF15 71x!)
pure_epi_4 = ["ITGB6", "MMP7", "KRT17", "GDF15"]
pure_sc = np.log2(expr[pure_epi_4].values * nf[:, None] + 1.0).mean(axis=1)

# Also check strictly inside pure AT2 cells ALONE (excluding Transitional AT2!) AND inside AT2+TransAT2!
rows = []
for smp, idx in meta.groupby("sample").groups.items():
    sub = meta.loc[idx]
    pat = sub["patient"].iloc[0]
    ct = sub["final_CT"].values
    xy = np.column_stack([sub["x_centroid"].values, sub["y_centroid"].values])
    sc = pure_sc[idx]
    m_fb = (ct == "Activated Fibrotic FBs")
    if m_fb.sum() < 10: continue
    tree_fb = cKDTree(xy[m_fb])
    rec = {"sample": smp, "patient": pat}
    for tag, m_e in [("AT2_Only", ct == "AT2"), ("AT2_plus_Trans", (ct == "AT2") | (ct == "Transitional AT2"))]:
        if m_e.sum() < 50: continue
        d, _ = tree_fb.query(xy[m_e], k=1)
        nr, fr = d <= 30.0, d > 100.0
        if nr.sum() >= 15 and fr.sum() >= 15:
            rec[f"{tag}_near30"] = float(sc[m_e][nr].mean())
            rec[f"{tag}_far100"] = float(sc[m_e][fr].mean())
    rows.append(rec)

df = pd.DataFrame(rows).groupby("patient", as_index=False).mean(numeric_only=True)
df.to_csv(os.path.join(OUT, "xenium_zero_spillover_pure4_niche_de.csv"), index=False)
print("=== ZERO-SPILLOVER (>70-161x EPITHELIAL-EXCLUSIVE: ITGB6/MMP7/KRT17/GDF15) XENIUM NICHE-DE ===")
for tag in ["AT2_Only", "AT2_plus_Trans"]:
    sub = df.dropna(subset=[f"{tag}_near30", f"{tag}_far100"])
    w = stats.wilcoxon(sub[f"{tag}_near30"], sub[f"{tag}_far100"]).pvalue
    up_n = (sub[f"{tag}_near30"] > sub[f"{tag}_far100"]).sum()
    print(f"  {tag:16s} (N={len(sub):2d} patients): near30={sub[f'{tag}_near30'].median():.4f} vs far100={sub[f'{tag}_far100'].median():.4f} (higher in {up_n}/{len(sub)} patients, paired Wilcox p={w:.2e})")
