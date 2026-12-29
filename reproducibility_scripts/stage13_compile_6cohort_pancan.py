"""Compile unified 6-cohort pure-epithelial single-cell pan-cancer summary table
(PAAD, COAD, LUAD, KIRC_PT_matched, LIHC, BRCA) with paired Wilcoxon, Cohen's d,
and CAF-exclusion ratios."""
import os
import numpy as np
import pandas as pd
from scipy import stats

OUT = r".\results\stage13_pancancer_scrna"

COHORTS = [
    ("PAAD", "GSE155698", "Visceral_Pancreas", "GSE155698_PAAD_donor_scores.csv", "Epithelial"),
    ("COAD", "GSE178341", "Visceral_Colon", "GSE178341_COAD_donor_scores.csv", "Epithelial"),
    ("LUAD", "GSE131907", "Visceral_Lung", "GSE131907_LUAD_donor_scores.csv", "Epithelial"),
    ("KIRC_PT_matched", "GSE159115", "Visceral_Kidney_PT", "GSE159115_KIRC_PT_matched_donor_scores.csv", "Epithelial_PT_ccRCC"),
    ("LIHC", "GSE149614", "Visceral_Liver_CirrhoticBg", "GSE149614_LIHC_donor_scores.csv", "Epithelial"),
    ("BRCA", "GSE176078", "NonVisceral_Ectodermal_NegCtrl", "GSE176078_BRCA_donor_scores.csv", "Epithelial"),
]

rows = []
for cancer, gse, lineage, fn, comp in COHORTS:
    p = os.path.join(OUT, fn)
    df = pd.read_csv(p, index_col=0)
    epi = df[(df["cell_compartment"] == comp) & (df["n_cells"] >= 20)].copy()
    fb = df[(df["cell_compartment"] == "Fibroblast") & (df["n_cells"] >= 15)].copy()
    epi["pid_clean"] = epi["patient_id"].astype(str).str.replace("_T$", "", regex=True).str.replace("_N$", "", regex=True)
    tum = epi[epi["group"] == "Tumor"]
    nor = epi[epi["group"] == "Normal"]
    rec = {
        "cancer": cancer, "gse": gse, "lineage_class": lineage,
        "n_tumor_donors": len(tum), "n_normal_donors": len(nor),
        "n_tumor_cells": int(tum["n_cells"].sum()), "n_normal_cells": int(nor["n_cells"].sum()),
    }
    for col in ["up_score", "dn_score", "attr_score", "caf_score", "ap1_score"]:
        tv = tum[col].dropna().values
        nv = nor[col].dropna().values
        rec[f"T_{col}_med"] = float(np.median(tv))
        rec[f"N_{col}_med"] = float(np.median(nv))
        rec[f"delta_{col}"] = float(np.median(tv) - np.median(nv))
        rec[f"p_{col}"] = float(stats.mannwhitneyu(tv, nv).pvalue) if (len(tv) >= 3 and len(nv) >= 3) else np.nan
        psd = np.sqrt(((len(tv)-1)*np.var(tv, ddof=1) + (len(nv)-1)*np.var(nv, ddof=1)) / max(len(tv)+len(nv)-2, 1))
        rec[f"d_{col}"] = float((np.mean(tv) - np.mean(nv)) / psd) if psd > 1e-12 else np.nan
    pt = tum.groupby("pid_clean")["attr_score"].mean()
    pn = nor.groupby("pid_clean")["attr_score"].mean()
    cmn = sorted(set(pt.index) & set(pn.index))
    rec["n_paired"] = len(cmn)
    if len(cmn) >= 5:
        diffs = pt.loc[cmn].values - pn.loc[cmn].values
        rec["paired_pct_pos"] = float(100.0 * np.mean(diffs > 0))
        rec["paired_med_diff"] = float(np.median(diffs))
        rec["paired_wilcoxon_p"] = float(stats.wilcoxon(diffs).pvalue)
    else:
        rec["paired_pct_pos"] = np.nan
        rec["paired_med_diff"] = np.nan
        rec["paired_wilcoxon_p"] = np.nan
    rec["epi_to_fibro_caf_ratio"] = float(epi["caf_score"].median() / max(fb["caf_score"].median(), 1e-6)) if len(fb) else np.nan
    rows.append(rec)

master = pd.DataFrame(rows)
master.to_csv(os.path.join(OUT, "stage13_pancan_6cohort_master_summary.csv"), index=False)
cols_show = ["cancer", "gse", "n_tumor_donors", "n_normal_donors", "delta_attr_score", "d_attr_score", "p_attr_score", "n_paired", "paired_pct_pos", "paired_wilcoxon_p", "epi_to_fibro_caf_ratio"]
print(master[cols_show].to_string(index=False))
