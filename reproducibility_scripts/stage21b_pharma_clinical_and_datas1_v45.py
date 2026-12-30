import glob, os, re
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

WS = r"."
RES = os.path.join(WS, "results")
S18 = os.path.join(RES, "stage18_v43_surgical_fixes")
S19 = os.path.join(RES, "stage19_v44_spatial_benchmark")
OUT = os.path.join(RES, "stage21_cell_genomics_v45")
os.makedirs(OUT, exist_ok=True)

def calc_hedges_g(d_val, n1, n2):
    df_ = n1 + n2 - 2
    if df_ <= 1 or not np.isfinite(d_val): return np.nan
    return float(d_val * (1.0 - 3.0 / (4.0 * df_ - 1.0)))

# 1. EXACT FIGURE 1A (9x9 |log2FC|>0.5 AND 9x9 ALL-GENE) + FIGURE 1D TOP (80-UP DISCOVERY)
mal = pd.read_csv(os.path.join(RES, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
col = pd.read_csv(os.path.join(RES, "colon_ibd_gse214695", "colon_ibd_state_lfcs.csv"), index_col=0)
psc = pd.read_csv(os.path.join(RES, "liver_psc_pbc_gse247128", "liver_psc_pbc_lfcs.csv"), index_col=0)
skn = pd.read_csv(os.path.join(RES, "organ5_skin_gse325137", "skin_keloid_lfcs.csv"), index_col=0)
comb9 = pd.DataFrame({
    "Liver_MASH_HepC6": mal["Liver_HepC6"], "Liver_ALD_ACHep": mal["Liver_ALD_AC"],
    "Liver_PSC_PureHep": psc["Liver_PSC_Hep"], "Kidney_CKD_aPT": mal["Kidney_aPT"],
    "Lung_IPF_TransAT2": mal["Lung_TransAT2"], "Lung_IPF_KRT17pos": mal["Lung_KRT17pos"],
    "Colon_IBD_AllCol": col["Colon_AllCol_IBD_vs_HC"], "Heart_Fail_CM": mal["Heart_FailCM"],
    "Skin_Keloid_Kerat": skn["Skin_Keloid_vs_Ctrl_Ker"],
})
cols9 = list(comb9.columns); n9 = len(cols9)
mat_lfc05 = np.eye(n9); mat_all = comb9.corr(method="spearman").round(4)
for i in range(n9):
    for j in range(n9):
        if i == j: continue
        sub = comb9[[cols9[i], cols9[j]]].dropna()
        sh = sub[(sub.iloc[:, 0].abs() > 0.5) & (sub.iloc[:, 1].abs() > 0.5)]
        mat_lfc05[i, j] = round(float(stats.spearmanr(sh.iloc[:, 0], sh.iloc[:, 1]).statistic if len(sh) >= 20 else stats.spearmanr(sub.iloc[:, 0], sub.iloc[:, 1]).statistic), 4)
pd.DataFrame(mat_lfc05, index=cols9, columns=cols9).reset_index().rename(columns={"index": "Arm"}).to_csv(os.path.join(OUT, "fig1a_9arms_lfc05_plotted.csv"), index=False)
mat_all.reset_index().rename(columns={"index": "Arm"}).to_csv(os.path.join(OUT, "fig1a_9arms_allgenes.csv"), index=False)

core3 = mal[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos"]].dropna()
u3_up80 = core3[(core3["Liver_HepC6"] > 1.0) & (core3["Kidney_aPT"] > 1.0) & (core3["Lung_KRT17pos"] > 0.2)].index.tolist()
f1d_80 = pd.DataFrame({
    "gene": u3_up80, "Liver_PSC_PureHep": psc["Liver_PSC_Hep"].reindex(u3_up80).values,
    "Colon_IBD_AllCol": col["Colon_AllCol_IBD_vs_HC"].reindex(u3_up80).values,
    "Heart_Fail_CM": mal["Heart_FailCM"].reindex(u3_up80).values,
    "Skin_Keloid_Kerat": skn["Skin_Keloid_vs_Ctrl_Ker"].reindex(u3_up80).values,
})
f1d_80.to_csv(os.path.join(OUT, "fig1d_top_80up_4organs_exact.csv"), index=False)
print(f"[1] Fig1a 9x9 lfc05 & all-gene saved; Fig1d 80-UP saved (n={len(f1d_80)} genes). PSC all-gene vs HepC6={mat_all.loc['Liver_PSC_PureHep','Liver_MASH_HepC6']:.3f}, lfc05={pd.DataFrame(mat_lfc05,index=cols9,columns=cols9).loc['Liver_PSC_PureHep','Liver_MASH_HepC6']:.3f}")

# 2. LUNG XENIUM 35 PATIENTS INTEGER CELL COUNTS (Fixing fractional .5 cells in Sheet 16)
s45 = pd.read_csv(os.path.join(RES, "stage8_xenium_45lungs", "xenium_45samples_micron_contact.csv"))
cnt_cols = [c for c in s45.columns if c.startswith("n_")]
mean_cols = [c for c in s45.columns if c not in ("sample", "patient", "disease", "affect") and c not in cnt_cols]
agg_dict = {c: "sum" for c in cnt_cols}
agg_dict.update({c: "mean" for c in mean_cols})
p35 = s45.groupby(["patient", "disease"], as_index=False).agg(agg_dict)
for c in cnt_cols: p35[c] = p35[c].astype(int)
p35.to_csv(os.path.join(OUT, "fig4a_lung_xenium_35pts_clean.csv"), index=False)
print(f"[2] Lung Xenium 35 pts clean integer sum: total n_cells={p35['n_cells'].sum():,} across {len(s45)} sections / {len(p35)} patients")

# 3. TAHOE-100M EXACT PER-DOSE COUNTS (50 nM, 500 nM, 5 uM) + CARBAMAZEPINE MoA CHECK
t1 = pd.read_csv(os.path.join(RES, "stage13_autodl_results", "tahoe_part1_0_512.csv"))
t2 = pd.read_csv(os.path.join(RES, "stage13_autodl_results", "tahoe_part2_513_1025.csv"))
tall = pd.concat([t1, t2], ignore_index=True).drop_duplicates(subset=["plate", "cell_name", "drug", "conc"])
tah_c = pd.read_csv(os.path.join(RES, "stage13_autodl_results", "tahoe100m_cell_drug_collapsed.csv"))
tall["organ"] = tall["cell_name"].map(tah_c[["cell_name", "organ"]].drop_duplicates().set_index("cell_name")["organ"])
vis_t = tall[tall["organ"].isin({"Bowel", "Pancreas", "Liver", "Kidney", "Lung", "Esophagus/Stomach"}) & (~tall["cell_name"].isin({"SHP-77", "SW 1271", "SW 900"}))].copy()
vis_t["conc_num"] = pd.to_numeric(vis_t["conc"].astype(str).str.extract(r"([0-9\.]+)")[0], errors="coerce")
print("[3A Tahoe HDAC concs]:", sorted(vis_t[vis_t["drug"].isin(["Panobinostat", "Belinostat", "Tucidinostat"])]["conc_num"].dropna().unique().tolist()))
for conc in [0.05, 0.5, 5.0]:
    sub = vis_t[(np.isclose(vis_t["conc_num"], conc)) & (vis_t["drug"].isin(["Panobinostat", "Belinostat", "Tucidinostat"]))].groupby(["cell_name", "drug"], as_index=False).agg(up=("med_up_stat", "median"), attr=("attr_lfc", "median"))
    if sub.empty: continue
    p_u = sub.pivot(index="cell_name", columns="drug", values="up")
    print(f"[3A Tahoe {conc} uM] Pano<0: {(p_u['Panobinostat'].dropna()<0).sum()}/{p_u['Panobinostat'].notna().sum()} | Beli<0: {(p_u['Belinostat'].dropna()<0).sum()}/{p_u['Belinostat'].notna().sum()} | Tucid>0: {(p_u['Tucidinostat'].dropna()>0).sum()}/{p_u['Tucidinostat'].notna().sum()} | Paired Pano<Tucid: {((p_u['Panobinostat']-p_u['Tucidinostat']).dropna()<0).sum()}/{p_u[['Panobinostat','Tucidinostat']].dropna().shape[0]} | Beli<Tucid: {((p_u['Belinostat']-p_u['Tucidinostat']).dropna()<0).sum()}/{p_u[['Belinostat','Tucidinostat']].dropna().shape[0]}")

# 4. GSE302383 ALL 6 ARMS INCLUDING DNTTIP1 (MiDAC) + MASK n<=3 P-VALUES
xl_p = r"./data_raw\stage16_geo_hdac\GSE302383\GSE302383_Normalised_counts.xlsx"
xl = pd.ExcelFile(xl_p)
print("[4 GSE302383 Excel sheets]:", xl.sheet_names)
attr_df = pd.read_csv(os.path.join(RES, "stage15_v31_repairs", "universal_4organ_epi_attractor_74genes.csv"))
UP58 = attr_df[attr_df["direction"] == "UP_58"].iloc[:, 0].astype(str).str.strip().tolist()
DN16 = attr_df[attr_df["direction"] == "DN_16"].iloc[:, 0].astype(str).str.strip().tolist()
CC9 = ["MKI67", "TOP2A", "CDK1", "CCNB1", "PCNA", "BIRC5", "UBE2C", "NUSAP1", "AURKB"]
ISR6 = ["DDIT3", "ATF4", "CHAC1", "TRIB3", "ASNS", "HSPA5"]
dtag_rows = []
for sh in [s for s in xl.sheet_names if not s.endswith(" filt")]:
    df = pd.read_excel(xl_p, sheet_name=sh).dropna(subset=["Genename"]).copy()
    df["Genename"] = df["Genename"].astype(str).str.strip()
    tcols = [c for c in df.columns if "6hv1" in c.lower()]
    ccols = [c for c in df.columns if "control" in c.lower()]
    if not tcols or not ccols: continue
    logm = np.log2(df.groupby("Genename")[tcols + ccols].sum() + 1.0)
    tm, cm = logm[tcols].mean(axis=1), logm[ccols].mean(axis=1)
    lfc = tm - cm; ok = (tm > 0.5) | (cm > 0.5)
    uv = lfc.reindex([g for g in UP58 if g in lfc.index and ok.loc[g]]).dropna()
    dv = lfc.reindex([g for g in DN16 if g in lfc.index and ok.loc[g]]).dropna()
    s_at = logm.loc[uv.index].mean(axis=0) - logm.loc[dv.index].mean(axis=0)
    t_s, c_s = s_at[tcols].values, s_at[ccols].values
    sp = np.sqrt(((len(t_s)-1)*np.var(t_s, ddof=1) + (len(c_s)-1)*np.var(c_s, ddof=1)) / max(len(t_s)+len(c_s)-2, 1))
    d_s = (t_s.mean() - c_s.mean()) / sp if sp > 0 else 0.0
    dtag_rows.append({
        "dataset": "GSE302383", "complex_target": sh, "genetic_background": "MTA1/MTA3_dKO_HCT116" if sh == "MTA2" else "HCT116",
        "n_treat": len(tcols), "n_ctrl": len(ccols),
        "n_up_expr": len(uv), "up_med_lfc": round(float(uv.median()), 4), "up_mean_lfc": round(float(uv.mean()), 4),
        "up_pct_pos": round(float((uv > 0).mean() * 100), 1), "n_dn_expr": len(dv), "dn_med_lfc": round(float(dv.median()), 4),
        "attr4_delta_mean": round(float(uv.mean() - dv.mean()), 4), "sample_hedges_g": round(calc_hedges_g(d_s, len(tcols), len(ccols)), 3),
        "cc_med_lfc": round(float(lfc.reindex([g for g in CC9 if g in lfc.index]).dropna().median()), 4),
        "isr_med_lfc": round(float(lfc.reindex([g for g in ISR6 if g in lfc.index]).dropna().median()), 4),
        "inferential_p_policy": "NA (descriptive n=3/arm)"
    })
dtag_df = pd.DataFrame(dtag_rows)
dtag_df.to_csv(os.path.join(OUT, "sf5c_gse302383_hct116_dtag_clean_v45.csv"), index=False)
print(dtag_df.to_string(index=False))

# 5. MASK n<=3 P-VALUES + ADD HEDGES_G IN KANG 30 CANCERS & GEO 6 COHORTS
k30 = pd.read_csv(os.path.join(RES, "stage13_kang2024_30cancers", "kang2024_30cancers_CNVmalig_vs_normal_summary.csv"))
k30["hedges_g_attr"] = [round(calc_hedges_g(r["cohens_d_attr"], int(r["n_malig_donors"]), int(r["n_normal_donors"])), 4) for _, r in k30.iterrows()]
small_k = (k30["n_malig_donors"] <= 3) | (k30["n_normal_donors"] <= 3)
for pc in ["mwu_p_attr", "paired_wilcoxon_p"]:
    if pc in k30.columns:
        k30[pc] = k30[pc].astype(object)
        k30.loc[small_k, pc] = "NA (descriptive n<=3)"
k30.to_csv(os.path.join(OUT, "fig6a_kang_30cancers_clean_v45.csv"), index=False)

g6 = pd.read_csv(os.path.join(RES, "stage13_pancancer_scrna", "stage13_pancan_6cohort_master_summary.csv"))
n1_c = [c for c in g6.columns if "malig" in c or "tumor" in c][0]
n2_c = [c for c in g6.columns if "norm" in c][0]
d_c = [c for c in g6.columns if c.startswith("d_") or "cohen" in c][0]
g6["hedges_g_attr"] = [round(calc_hedges_g(r[d_c], int(r[n1_c]), int(r[n2_c])), 4) for _, r in g6.iterrows()]
small_g = (g6[n1_c] <= 3) | (g6[n2_c] <= 3)
for pc in [c for c in g6.columns if c.startswith("p_") or "mwu" in c or "fdr" in c]:
    g6[pc] = g6[pc].astype(object)
    g6.loc[small_g, pc] = "NA (descriptive n<=3)"
g6.to_csv(os.path.join(OUT, "fig6b_geo_6cohorts_clean_v45.csv"), index=False)
print("[5] Masked n<=3 p-values & added Hedges g in Kang 30 cancers & GEO 6 cohorts:")
print(g6[[g6.columns[0], n1_c, n2_c, d_c, "hedges_g_attr"]].to_string(index=False))

# 6. CLINICAL GSE73661 EXACT ARM COUNTS + UPDATED STAGE 19 MASTER BENCHMARK TABLE
u73 = pd.read_csv(os.path.join(RES, "stage10_clinical_expansion", "ibd_gse73661_vdz_ifx.csv"))
print(f"[6A GSE73661] shape={u73.shape} cols={list(u73.columns)}")
for c in u73.columns[:10]:
    if u73[c].nunique() < 20: print(f"  {c}: {u73[c].value_counts().to_dict()}")
