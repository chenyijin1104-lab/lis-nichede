import os
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
S16 = os.path.join(WS, "results", "stage16_upgrades")
OUT = os.path.join(WS, "results", "stage17_v42_verified_repairs")
os.makedirs(OUT, exist_ok=True)

# 1. Inspect GSE286184 exact 50 panel genes & design NON-CIRCULAR canonical biological ground truth!
g50 = pd.read_csv(os.path.join(S16, "upgrade3_spatial_benchmark", "gse286184_22biopsy_xenium_all541genes.csv"))
print("=== GSE286184 50 real genes ===")
print(sorted(g50["gene"].tolist()))

# 2. Inspect GSE325587 & GSE312698 scripts/results
m22 = pd.read_csv(os.path.join(S16, "upgrade3_spatial_benchmark", "gse286184_22biopsy_meta.csv"))
print("\n=== GSE286184 biopsy meta ===")
print(m22.to_string(index=False))

b_liv = pd.read_csv(os.path.join(S16, "upgrade3_spatial_benchmark", "gse312698_liver_masld_cosmx_blocks.csv"))
print("\n=== GSE312698 liver blocks summary ===")
print("Cols:", list(b_liv.columns)[:15])
if "slide" in b_liv.columns:
    print(b_liv["slide"].value_counts())
