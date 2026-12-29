import os, glob
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
DATA = r"./data_raw\stage16_upgrade3_spatial"
OUT = os.path.join(WS, "results", "stage17_v42_verified_repairs")
os.makedirs(OUT, exist_ok=True)

# 1. Check GSE286184 GSM8720418 vs GSM8720419 exact cell counts & deduplication
m22 = pd.read_csv(os.path.join(WS, "results", "stage16_upgrades", "upgrade3_spatial_benchmark", "gse286184_22biopsy_meta.csv"))
dup_check = m22[m22["biopsy"].str.contains("8720418|8720419")]
print("=== GSE286184 duplicate biopsy check ===")
print(dup_check.to_string(index=False))
# Check file sizes on disk for GSM8720418 vs GSM8720419
x_dir = os.path.join(DATA, "gse286184_kidney_xenium")
if os.path.exists(x_dir):
    for fn in sorted(os.listdir(x_dir)):
        if "8720418" in fn or "8720419" in fn:
            p = os.path.join(x_dir, fn)
            print("  DISK:", fn, os.path.getsize(p))
m18 = m22.drop_duplicates(subset=["n_cells", "n_pt", "n_fib", "n_near", "n_far"])
print(f"Unique QC-passing biopsies: {len(m18)} (total QC cells = {m18['n_cells'].sum():,}; raw 19-row sum = {m22['n_cells'].sum():,})")

# 2. Check GSE325587 exact QC-passing cell count (assigned donors only) & verify donor-level isolated vs unisolated
import anndata as ad
dkd_h5 = glob.glob(os.path.join(DATA, "gse325587*", "*.h5ad"))
print("\n=== GSE325587 h5ad check ===", dkd_h5)
if dkd_h5:
    a = ad.read_h5ad(dkd_h5[0], backed="r")
    obs = a.obs.copy()
    print("Total obs rows:", len(obs))
    for col in obs.columns:
        if any(k in col.lower() for k in ("donor", "sample", "treat", "qc", "celltype", "annot", "cluster")):
            print(f"  col {col}: nunique={obs[col].nunique()}, nulls={obs[col].isna().sum()}")
    # Count exact cells in the 17 assigned donors
    dcol = [c for c in obs.columns if "donor" in c.lower() or "sample" in c.lower()][0]
    dkd_st = pd.read_csv(os.path.join(WS, "results", "stage16_upgrades", "upgrade3_spatial_benchmark", "gse325587_17donor_kidney_dkd_staging.csv"))
    d17 = set(dkd_st["donor"].astype(str))
    m17 = obs[dcol].astype(str).isin(d17)
    print(f"Cells in 17 assigned donors ({dcol}): {m17.sum():,} (unassigned/other: {(~m17).sum():,})")
    a.file.close()

# 3. Check GSE312698 exact 4-slide pure hepatocyte vs pooled summary from disk
liv_h5 = glob.glob(os.path.join(DATA, "gse312698*", "*.h5ad")) + glob.glob(os.path.join(DATA, "gse312698*", "*.csv*"))
print("\n=== GSE312698 files ===", [os.path.basename(x) for x in liv_h5[:10]])
b_liv = pd.read_csv(os.path.join(WS, "results", "stage16_upgrades", "upgrade3_spatial_benchmark", "gse312698_liver_masld_cosmx_blocks.csv"))
for g in ("ITGB8", "IL32", "MMP7", "GDF15"):
    if f"{g}_near" in b_liv.columns:
        s_med = b_liv.groupby("slide").apply(lambda d: float(np.median(d[f"{g}_near"] - d[f"{g}_far"])))
        print(f"  Pooled 4-slide median delta {g}:", {k: round(v, 4) for k, v in s_med.items()})
