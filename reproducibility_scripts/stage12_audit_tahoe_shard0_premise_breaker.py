import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

BASE_RES = r".\results"
u4_up = set(pd.read_csv(os.path.join(BASE_RES, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index)
u4_dn = set(pd.read_csv(os.path.join(BASE_RES, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index)
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
u4_up -= ECM_BAN; u4_dn -= ECM_BAN
CC = {"MKI67", "TOP2A", "CDK1", "CCNB1", "PCNA", "BIRC5"}
ISR = {"DDIT3", "ATF4", "CHAC1", "TRIB3", "ASNS", "HSPA5"}

df = pq.read_table(r"./data_raw\stage12_nature_upgrade_pilot\tahoe_shard0.parquet").to_pandas()
print(f"Tahoe shard0: rows={len(df):,} | cell={df['Cell_Name_Vevo'].unique()} | drugs={df['drug'].nunique()} | conc={df['concentration'].unique()}")

# Strict Premise-Breaker filter: baseMean >= 5.0 (eliminates sparse single-cell zero-count LFC explosions!) & n_cells_trt >= 100!
df_ok = df[(df["baseMean"] >= 5.0) & (df["n_cells_trt"] >= 100) & df["log2FoldChange"].notna() & df["stat"].notna()].copy()
rows = []
for (cell, drug, conc), g in df_ok.groupby(["Cell_Name_Vevo", "drug", "concentration"]):
    up = g[g["gene_name"].isin(u4_up)]
    dn = g[g["gene_name"].isin(u4_dn)]
    bg = g[~g["gene_name"].isin(u4_up | u4_dn)]
    cc = g[g["gene_name"].isin(CC)]
    isr = g[g["gene_name"].isin(ISR)]
    if len(up) < 15: continue
    p_u = stats.mannwhitneyu(up["stat"], bg["stat"]).pvalue
    p_d = stats.mannwhitneyu(dn["stat"], bg["stat"]).pvalue if len(dn) >= 3 else 1.0
    rows.append({
        "cell": cell, "drug": drug, "conc": conc, "n_trt": int(g["n_cells_trt"].iloc[0]),
        "n_up": len(up), "med_up_lfc": up["log2FoldChange"].median(), "med_up_stat": up["stat"].median(), "p_up": p_u,
        "n_dn": len(dn), "med_dn_lfc": dn["log2FoldChange"].median() if len(dn) else np.nan, "p_dn": p_d,
        "cc_lfc": cc["log2FoldChange"].median() if len(cc) else np.nan,
        "isr_lfc": isr["log2FoldChange"].median() if len(isr) else np.nan,
        "bg_lfc": bg["log2FoldChange"].median(),
    })
res = pd.DataFrame(rows)
print(f"\nSTRICT PREMISE-BREAKER (baseMean>=5, n_trt>=100): {len(res)}/64 drugs passed (filtered out low-cell/sparse artifacts!)")
print("\nTOP 12 TRUE UP-SUPPRESSORS IN A549 (sorted by med_up_stat, baseMean>=5, n_trt>=100):")
print(res.sort_values("med_up_stat").head(12)[["drug", "n_trt", "n_up", "med_up_lfc", "med_up_stat", "p_up", "n_dn", "med_dn_lfc", "cc_lfc", "isr_lfc"]].to_string(index=False))
print("\nTOP 8 TRUE UP-INDUCERS IN A549:")
print(res.sort_values("med_up_stat", ascending=False).head(8)[["drug", "n_trt", "n_up", "med_up_lfc", "med_up_stat", "p_up", "cc_lfc", "isr_lfc"]].to_string(index=False))
