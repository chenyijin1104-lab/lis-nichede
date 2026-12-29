import os
import numpy as np
import pandas as pd
from scipy import stats

D = r"./data_raw\nature_expansion_s7_10\crown_jewels"
BASE = r".\results"
OUT = os.path.join(BASE, "stage9c_gastric_and_swisnf")

u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()

print("=== STAGE 7D: REAL HUMAN EPITHELIAL (RPE1) SWI/SNF (BAF) CRISPR KNOCKOUTS (GSE301318, 2026-11) ===")
rows = []
specs = [
    ("GSE301318_SMARCA4_KO.csv.gz", "SMARCA4_KO (BAF ATPase)", ["SMARCA4_KO1_I", "SMARCA4_KO1_II", "SMARCA4_KO2_I", "SMARCA4_KO2_II"], ["RPE1_PAR_I", "RPE1_PAR_II", "RPE1_PAR_III"]),
    ("GSE301318_ARID1A_KO.csv.gz", "ARID1A_KO (cBAF)", ["A27_UT1", "A27_UT2", "A32_UT1", "A32_UT2"], ["PAR_UT1", "PAR_UT2", "PAR_UT3"]),
    ("GSE301318_ARID2_SMARCD2_KO.csv.gz", "ARID2_KO (PBAF)", ["ARID2_KO1_I", "ARID2_KO1_II", "ARID2_KO2_I", "ARID2_KO2_II"], ["RPE1_PAR_I", "RPE1_PAR_II", "RPE1_PAR_III"]),
    ("GSE301318_ARID2_SMARCD2_KO.csv.gz", "SMARCD2_KO (BAF core)", ["SMARCD2_KO1_I", "SMARCD2_KO1_II", "SMARCD2_KO2_I", "SMARCD2_KO2_II"], ["RPE1_PAR_I", "RPE1_PAR_II", "RPE1_PAR_III"]),
]
for fn, lbl, ko_c, wt_c in specs:
    df = pd.read_csv(os.path.join(D, fn))
    df = df.dropna(subset=["Gene"]).set_index("Gene")[ko_c + wt_c].groupby(level=0).mean()
    # Filter expressed genes (mean >= 5 normalized reads in WT or KO)
    df = df[df.max(axis=1) >= 5.0]
    ldf = np.log2(np.maximum(df, 0) + 1.0)
    lfc = ldf[ko_c].mean(axis=1) - ldf[wt_c].mean(axis=1)
    iu, ou = lfc.index.intersection(u4_up), lfc.index.difference(u4_up)
    idn, odn = lfc.index.intersection(u4_dn), lfc.index.difference(u4_dn)
    pu = stats.mannwhitneyu(lfc.loc[iu], lfc.loc[ou]).pvalue
    pdn = stats.mannwhitneyu(lfc.loc[idn], lfc.loc[odn]).pvalue if len(idn) >= 5 else np.nan
    pct_down = (lfc.loc[iu] < 0).mean() * 100
    print(f"  {lbl:24s} | 4-Org UP(n={len(iu):2d}): med={lfc.loc[iu].median():+.3f} (bg={lfc.loc[ou].median():+.3f}, <0:{pct_down:4.1f}%, MW p={pu:.2e}) | DN(n={len(idn):2d}): med={lfc.loc[idn].median():+.3f} (p={pdn:.2e})")
    chk = [g for g in ["ITGAV", "ITGB6", "LAMC2", "KRT7", "MMP7", "PMEPA1", "SOX4", "ANXA1", "ANXA2", "TNFRSF12A", "SERPINE1", "CLDN1", "MYOF", "SELENBP1"] if g in lfc.index]
    print("    Flagship LFC:", {g: round(float(lfc[g]), 2) for g in chk})
    rows.append({"ko": lbl, "n_up": len(iu), "med_up": round(float(lfc.loc[iu].median()), 4), "pct_down": round(pct_down, 1), "p_up": pu, "med_dn": round(float(lfc.loc[idn].median()), 4), "p_dn": pdn})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "swisnf_crispr_ko_summary.csv"), index=False)
