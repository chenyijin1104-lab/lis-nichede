import os
import numpy as np
import pandas as pd
from scipy import stats

BASE = r".\results"
mal = pd.read_csv(os.path.join(BASE, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
col_df = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "colon_ibd_state_lfcs.csv"), index_col=0)
print("mal columns:", list(mal.columns))

comb = mal.join(col_df, how="inner")
ref_cols = [c for c in ["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos", "Lung_TransAT2", "Heart_CM_Fail", "Heart_CM"] if c in comb.columns]

print("\n=== 4TH EPITHELIAL ORGAN (COLON IBD GSE214695, n=18 DONORS) CONVERGENCE MATRIX ===")
for c_col in ["Colon_InflamCol_vs_Mature", "Colon_LamininCol_vs_Mature", "Colon_AllCol_IBD_vs_HC", "Colon_Fib_IBD_vs_HC", "Colon_Mac_IBD_vs_HC"]:
    print(f"\n  --- {c_col} ---")
    for ref_col in ref_cols:
        sub = comb[[c_col, ref_col]].dropna()
        r_all, p_all = stats.spearmanr(sub[c_col], sub[ref_col])
        sub_hi = sub[(sub[c_col].abs() > 1.0) & (sub[ref_col].abs() > 1.0)]
        r_hi = stats.spearmanr(sub_hi[c_col], sub_hi[ref_col]).statistic if len(sub_hi) >= 15 else np.nan
        sm = (sub_hi[c_col] * sub_hi[ref_col] > 0).mean() * 100 if len(sub_hi) >= 15 else np.nan
        print(f"    vs {ref_col:16s} | ALL (n={len(sub):5d}): rho={r_all:+.4f} (p={p_all:.1e}) | |LFC|>1 (n={len(sub_hi):4d}): rho={r_hi:+.4f}, same-sign={sm:5.1f}%")

# 3-Organ Attractor Validation in Colon IBD (strictly out-of-sample 4th organ!)
core3 = mal[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos"]].dropna()
a_up = core3[(core3["Liver_HepC6"] > 1.0) & (core3["Kidney_aPT"] > 1.0) & (core3["Lung_KRT17pos"] > 0.2)].index
a_dn = core3[(core3["Liver_HepC6"] < -0.5) & (core3["Kidney_aPT"] < -0.5) & (core3["Lung_KRT17pos"] < -0.1)].index

print("\n=== OUT-OF-SAMPLE 3-ORGAN EPITHELIAL ATTRACTOR VALIDATION IN 4TH ORGAN (COLON IBD) ===")
for c_col in ["Colon_InflamCol_vs_Mature", "Colon_LamininCol_vs_Mature", "Colon_AllCol_IBD_vs_HC", "Colon_Fib_IBD_vs_HC", "Colon_Mac_IBD_vs_HC"]:
    iu, ou = col_df.index.intersection(a_up), col_df.index.difference(a_up)
    idn, odn = col_df.index.intersection(a_dn), col_df.index.difference(a_dn)
    pu = stats.mannwhitneyu(col_df.loc[iu, c_col], col_df.loc[ou, c_col]).pvalue
    pdn = stats.mannwhitneyu(col_df.loc[idn, c_col], col_df.loc[odn, c_col]).pvalue
    up_pos = (col_df.loc[iu, c_col] > 0).mean() * 100
    dn_neg = (col_df.loc[idn, c_col] < 0).mean() * 100
    print(f"  {c_col:27s} | UP (n={len(iu):2d}): med={col_df.loc[iu, c_col].median():+.3f} ({up_pos:4.1f}%>0, p={pu:.2e}) | DN (n={len(idn):2d}): med={col_df.loc[idn, c_col].median():+.3f} ({dn_neg:4.1f}%<0, p={pdn:.2e})")

# Identify Universal 4-Organ Epithelial Failed-Repair Attractor Genes (Liver + Kidney + Lung + Colon!)
c4 = comb[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos", "Colon_InflamCol_vs_Mature", "Colon_LamininCol_vs_Mature"]].dropna().copy()
c4["Colon_max_FR"] = c4[["Colon_InflamCol_vs_Mature", "Colon_LamininCol_vs_Mature"]].max(axis=1)
c4["Colon_min_FR"] = c4[["Colon_InflamCol_vs_Mature", "Colon_LamininCol_vs_Mature"]].min(axis=1)
u4_up = c4[(c4["Liver_HepC6"] > 1.0) & (c4["Kidney_aPT"] > 1.0) & (c4["Lung_KRT17pos"] > 0.2) & (c4["Colon_max_FR"] > 0.5)]
u4_dn = c4[(c4["Liver_HepC6"] < -0.5) & (c4["Kidney_aPT"] < -0.5) & (c4["Lung_KRT17pos"] < -0.1) & (c4["Colon_min_FR"] < -0.3)]
u4_up.to_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"))
u4_dn.to_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"))
print(f"\n=== UNIVERSAL 4-ORGAN EPITHELIAL ATTRACTOR (LIVER + KIDNEY + LUNG + COLON) ===")
print(f"  Conserved 4-Organ UP: n={len(u4_up)} genes | Top 20:")
u4_up = u4_up.copy(); u4_up["min4"] = u4_up[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos", "Colon_max_FR"]].min(axis=1)
print(u4_up.sort_values("min4", ascending=False)[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos", "Colon_InflamCol_vs_Mature", "Colon_LamininCol_vs_Mature"]].head(20).round(2).to_string())
print(f"  Conserved 4-Organ DN: n={len(u4_dn)} genes:")
print(u4_dn[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos", "Colon_InflamCol_vs_Mature", "Colon_LamininCol_vs_Mature"]].head(15).round(2).to_string())
