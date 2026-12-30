"""Stage 14 Deep-Dive Part 2:
1. Tahoe-100M (60,095 records, 48 lines x 379 drugs): gene-by-gene hallmark response of
   Panobinostat/Belinostat vs Tucidinostat + Visceral (32) vs Non-Visceral (16) selectivity
2. Kang 2024 (104 cohorts, 904 patients, 2.42M cells): single-cell HDAC7, WDR5, XPO1, ESCRT
   in CNV-verified Malignant vs Normal Epithelium + donor correlation with Attractor
3. 4-Line CRISPRi Perturb-seq (all_delta.parquet 6.5 GB): HDAC family KOs, HDAC7 expression
   response, exact gene-level drivers of ESCRT/WDR5/XPO1/Proteasome, and CC/ISR-residualized checks
"""
import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

WS = r"."
RES = os.path.join(WS, "results")
OUT = os.path.join(RES, "stage14_hdac7_wdr5_escrt_deepdive")
os.makedirs(OUT, exist_ok=True)

U4_UP = sorted(pd.read_csv(os.path.join(RES, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index)
U4_DN = sorted(pd.read_csv(os.path.join(RES, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index)
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
U4_UP = [g for g in U4_UP if g not in ECM_BAN]
U4_DN = [g for g in U4_DN if g not in ECM_BAN]

print("=== 1. TAHOE-100M HALLMARK GENE-BY-GENE CONTRAST: Panobinostat/Belinostat vs Tucidinostat & VISCERAL SELECTIVITY ===", flush=True)
cd = pd.read_csv(os.path.join(RES, "stage13_autodl_results", "tahoe100m_cell_drug_collapsed.csv"))
KEY_DRUGS = ["Panobinostat", "Belinostat", "Tucidinostat", "Cobimetinib", "Trametinib (DMSO_TF solvate)", "Dexamethasone", "Clobetasol propionate", "GSK1059615", "Bortezomib", "Selinexor", "Rapamycin"]
rows_t = []
for drg in KEY_DRUGS:
    sub = cd[cd["drug"].str.strip().str.lower() == drg.strip().lower()]
    sv = sub[sub["lineage_group"] == "Visceral_SimpleEpi"]
    sn = sub[sub["lineage_group"] != "Visceral_SimpleEpi"]
    if len(sv) < 5:
        continue
    p_vn = float(stats.mannwhitneyu(sv["med_up_stat"].dropna(), sn["med_up_stat"].dropna()).pvalue) if len(sn) >= 5 else np.nan
    rec = {
        "drug": drg, "n_vis": len(sv), "n_nonvis": len(sn),
        "vis_med_up_stat": float(sv["med_up_stat"].median()),
        "nonvis_med_up_stat": float(sn["med_up_stat"].median()) if len(sn) else np.nan,
        "p_vis_vs_nonvis": p_vn,
        "vis_attr_lfc": float(sv["attr_lfc"].median()),
        "vis_ap1_lfc": float(sv["ap1_lfc"].median()),
        "vis_cc_lfc": float(sv["cc_lfc"].median()),
        "vis_isr_lfc": float(sv["isr_lfc"].median()),
    }
    for g in ["ITGB6", "ITGAV", "LAMC2", "SOX4", "FOSL1", "SERPINE1"]:
        c = f"lfc_{g}"
        if c in sv.columns:
            rec[c] = float(sv[c].median())
    rows_t.append(rec)
tdf = pd.DataFrame(rows_t)
tdf.to_csv(os.path.join(OUT, "layer5_tahoe_hallmark_genes_and_lineage_selectivity.csv"), index=False)
print(tdf[["drug", "vis_med_up_stat", "nonvis_med_up_stat", "p_vis_vs_nonvis", "vis_ap1_lfc", "lfc_ITGB6", "lfc_ITGAV", "lfc_LAMC2", "lfc_SOX4", "lfc_FOSL1", "lfc_SERPINE1"]].round(3).to_string(index=False))

# Paired cell-line comparison: Panobinostat & Belinostat vs Tucidinostat across the SAME 31 visceral cell lines!
vis = cd[cd["lineage_group"] == "Visceral_SimpleEpi"]
piv_h = vis[vis["drug"].isin(["Panobinostat", "Belinostat", "Tucidinostat"])].pivot(index="cell_name", columns="drug", values="med_up_stat").dropna()
print(f"\n  PAIRED SAME-CELL-LINE HDAC BIFURCATION (n={len(piv_h)} visceral cell lines):")
for d_pan in ["Panobinostat", "Belinostat"]:
    diff = piv_h[d_pan] - piv_h["Tucidinostat"]
    p = stats.wilcoxon(diff).pvalue
    print(f"    {d_pan:14s} vs Tucidinostat: med_diff={diff.median():+.3f} | pct_more_neg={100*(diff<0).mean():.1f}% ({(diff<0).sum()}/{len(diff)}) | Wilcoxon p={p:.3e}")

print("\n=== 2. KANG 2024 (904 PATIENTS, 2.42M CELLS): SINGLE-CELL HDAC7, WDR5, XPO1, ESCRT ===", flush=True)
kang = pd.read_csv(os.path.join(RES, "stage13_kang2024_30cancers", "kang2024_104cohorts_donor_pseudobulk.csv"))
mal = kang[kang["state_arm"] == "Malignant_CNVpos_Epi"]
nor = kang[kang["state_arm"] == "Normal_Epi"]
k_rows = []
for org, ctype in [("Bile Duct", "CHOL"), ("Pancreas", "PAAD"), ("Colon", "CRC"), ("Kidney", "RCC"), ("Lung", "LC"), ("Stomach", "STAD"), ("Ovary", "OV"), ("Liver", "HCC"), ("Breast", "BRCA"), ("Prostate", "PRAD"), ("Brain", "GBM")]:
    gm = mal[(mal["organ_origin"] == org) & (mal["cancer_type"] == ctype)]
    gn = nor[nor["organ_origin"] == org]
    if len(gm) < 3 or len(gn) < 3:
        continue
    rec = {"organ": org, "cancer": ctype, "n_malig": len(gm), "n_norm": len(gn)}
    for feat in ["expr_HDAC7", "expr_WDR5", "expr_XPO1", "escrt_score"]:
        mv, nv = gm[feat].dropna().values, gn[feat].dropna().values
        rec[f"{feat}_delta"] = float(np.median(mv) - np.median(nv))
        rec[f"{feat}_p"] = float(stats.mannwhitneyu(mv, nv).pvalue)
    k_rows.append(rec)
kdf = pd.DataFrame(k_rows)
kdf.to_csv(os.path.join(OUT, "layer6_kang2024_hdac7_wdr5_xpo1_escrt.csv"), index=False)
print(kdf[["cancer", "n_malig", "n_norm", "expr_HDAC7_delta", "expr_HDAC7_p", "expr_WDR5_delta", "expr_WDR5_p", "expr_XPO1_delta", "expr_XPO1_p", "escrt_score_delta", "escrt_score_p"]].to_string(index=False))

# Across all visceral malignant epithelial donors, correlate HDAC7, WDR5, XPO1, ESCRT with Attractor (excluding HDAC7 from attractor to prevent circularity!)
vis_mal = mal[mal["cancer_type"].isin(["CHOL", "PAAD", "CRC", "RCC", "LC", "STAD", "OV"])]
print(f"\n  Donor-level correlations inside Visceral Malignant Epithelium (n={len(vis_mal)} donors):")
for feat in ["expr_HDAC7", "expr_WDR5", "expr_XPO1", "escrt_score", "ap1_score"]:
    ok = vis_mal[[feat, "attr_score", "up_score"]].dropna()
    r, p = stats.spearmanr(ok[feat], ok["attr_score"])
    print(f"    {feat:14s} vs attr_score: rho={r:+.4f}, p={p:.3e} (n={len(ok)})")

print("\n=== 3. 4-LINE CRISPRi PERTURB-SEQ (all_delta.parquet 6.5 GB) DIRECT GENE-BY-GENE AUDIT ===", flush=True)
pq_path = r"./data_raw\stage12_nature_upgrade_pilot\replogle_nadig_hf\all_delta.parquet"
pf = pq.ParquetFile(pq_path)
all_cols = pf.schema_arrow.names
up_in = [g for g in U4_UP if g in all_cols]
dn_in = [g for g in U4_DN if g in all_cols]
extra_in = [g for g in ["HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC7", "HDAC9", "WDR5", "CHMP6", "UBAP1", "VPS28", "TSG101", "XPO1", "SRF", "FOSL1", "JUN", "FOS", "ATF3", "MKI67", "TOP2A", "DDIT3", "ATF4"] if g in all_cols]
print(f"  Parquet total cols={len(all_cols)} | U4_UP present={len(up_in)} ({up_in}) | U4_DN present={len(dn_in)} ({dn_in})")
print(f"  Key regulators present as measured features: {extra_in}")

# Read only metadata cols + up_in + dn_in + extra_in -> ultra fast (<5s)!
meta_c = [c for c in all_cols[:6] if c not in up_in and c not in dn_in and c not in extra_in]
read_cols = list(dict.fromkeys(meta_c + up_in + dn_in + extra_in))
df_p = pq.read_table(pq_path, columns=read_cols).to_pandas()
cl_col = [c for c in meta_c if "cell" in c.lower()][0]
tg_col = [c for c in meta_c if "target" in c.lower() or "gene" in c.lower() or "pert" in c.lower()][0]
print(f"  Loaded {len(df_p):,} CRISPRi rows | cl_col={cl_col}, tg_col={tg_col}")

# Check ALL HDAC KOs present in any of the 4 cell lines!
hdac_kos = df_p[df_p[tg_col].astype(str).str.upper().str.startswith("HDAC")]
print(f"  HDAC-family CRISPRi knockdowns present in essential-gene library: {len(hdac_kos)}")
if len(hdac_kos):
    hdac_kos = hdac_kos.copy()
    hdac_kos["up_mean"] = hdac_kos[up_in].mean(axis=1)
    hdac_kos["dn_mean"] = hdac_kos[dn_in].mean(axis=1)
    hdac_kos["attr_raw"] = hdac_kos["up_mean"] - hdac_kos["dn_mean"]
    print(hdac_kos[[cl_col, tg_col, "up_mean", "dn_mean", "attr_raw"]].to_string(index=False))

# Exact gene-by-gene response matrix for our top 10 switches in HepG2 & RPE1 vs K562!
SWITCHES = ["CHMP6", "UBAP1", "VPS28", "TSG101", "CCT2", "CCT6A", "WDR5", "ELOB", "PSMD14", "PSMC1", "PSMB5", "XPO1", "SRF", "SRP68"]
sub_sw = df_p[df_p[tg_col].astype(str).str.upper().isin(SWITCHES)].copy()
sub_sw["up_mean"] = sub_sw[up_in].mean(axis=1)
sub_sw["dn_mean"] = sub_sw[dn_in].mean(axis=1)
sub_sw["n_up_pos"] = (sub_sw[up_in] > 0).sum(axis=1)
sub_sw["n_up_neg"] = (sub_sw[up_in] < 0).sum(axis=1)
sub_sw["n_dn_pos"] = (sub_sw[dn_in] > 0).sum(axis=1)
sub_sw["n_dn_neg"] = (sub_sw[dn_in] < 0).sum(axis=1)
# Leave-one-gene-out stability: recompute up_mean after dropping the single strongest UP gene!
up_mat = sub_sw[up_in].values
loo_min_abs = []
for row_v in up_mat:
    # Drop the gene with largest absolute value to prove effect is multi-gene, NOT 1-gene outlier!
    drop_i = int(np.argmax(np.abs(row_v)))
    loo_min_abs.append(float(np.mean(np.delete(row_v, drop_i))))
sub_sw["up_mean_drop_top1_gene"] = loo_min_abs
sub_sw.to_csv(os.path.join(OUT, "layer7_crispri_switches_gene_level_audit.csv"), index=False)

show_c = [cl_col, tg_col, "up_mean", "up_mean_drop_top1_gene", "n_up_pos", "n_up_neg", "dn_mean"] + [g for g in ["HDAC7", "HDAC1", "FOSL1", "JUN", "MKI67", "DDIT3"] if g in sub_sw.columns]
print("\n  GENE-LEVEL MULTI-GENE BREADTH & LEAVE-TOP1-OUT AUDIT IN HepG2 & RPE1:")
epi_sw = sub_sw[sub_sw[cl_col].astype(str).str.lower().isin(["hepg2", "rpe1"])].sort_values([tg_col, cl_col])
print(epi_sw[show_c].round(3).to_string(index=False))

# Specifically show per-gene UP deltas for WDR5, CHMP6, UBAP1, XPO1, PSMD14, SRF in HepG2 vs K562!
print("\n  INDIVIDUAL 14-UP GENE DELTAS FOR WDR5, CHMP6, XPO1, PSMD14, SRF (HepG2 vs RPE1 vs K562):")
foc = sub_sw[sub_sw[tg_col].isin(["WDR5", "CHMP6", "XPO1", "PSMD14", "SRF"]) & sub_sw[cl_col].str.lower().isin(["hepg2", "rpe1", "k562"])]
print(foc[[cl_col, tg_col] + up_in].round(3).to_string(index=False))
