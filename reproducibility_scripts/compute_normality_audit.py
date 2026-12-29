import os, gzip, tarfile
import numpy as np
import pandas as pd
from scipy import stats

BASE = r".\results"
OUT_CSV = r".\manuscript\supplementary_normality_audit.csv"

rows = []
def audit(fig_panel, contrast, unit, vals, chosen_test, fig_fmt):
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    n = len(v)
    if 3 <= n <= 5000:
        w, p = stats.shapiro(v)
        sw = f"W={w:.4f}, p={p:.2e}"
    elif n > 5000:
        w, p = stats.shapiro(v[:5000])
        sw = f"W={w:.4f}, p={p:.2e} (n>5000)"
    else:
        sw = "n<3 (descriptive only)"
    rows.append({
        "Figure_Panel": fig_panel, "Contrast": contrast, "Sample_Unit": unit,
        "N": n, "Shapiro_Wilk": sw, "Chosen_Test": chosen_test, "Figure_Format": fig_fmt
    })

# Fig 1d: Conserved 4-organ UP (n=58) in Liver PSC, Colon IBD, Heart CM, Skin Keloid
psc = pd.read_csv(os.path.join(BASE, "liver_psc_pbc_gse247128", "liver_psc_pbc_lfcs.csv"), index_col=0)
col = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "colon_ibd_state_lfcs.csv"), index_col=0)
mal = pd.read_csv(os.path.join(BASE, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
skn = pd.read_csv(os.path.join(BASE, "organ5_skin_gse325137", "skin_keloid_lfcs.csv"), index_col=0)
u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
audit("Fig. 1d", "Liver PSC conserved UP LFC", "Gene (pseudobulk n=12 donors)", psc["Liver_PSC_Hep"].reindex(u4_up).dropna(), "Two-sided Mann-Whitney U", "Box + individual points")
audit("Fig. 1d", "Colon IBD conserved UP LFC", "Gene (pseudobulk n=18 donors)", col["Colon_AllCol_IBD_vs_HC"].reindex(u4_up).dropna(), "Two-sided Mann-Whitney U", "Box + individual points")
audit("Fig. 1d", "Skin Keloid boundary UP LFC", "Gene (pseudobulk n=9 donors)", skn["Skin_Keloid_vs_Ctrl_Ker"].reindex(u4_up).dropna(), "Two-sided Mann-Whitney U", "Box + individual points")

# Fig 2a: Dual-organ snATAC gene enhancers
g_enh = pd.read_csv(os.path.join(BASE, "kidney_gse195460_snatac", "dual_organ_real_snatac_gene_enhancers.csv"), index_col=0)
core3 = mal[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos"]].dropna()
excl = {"VCAM1", "HAVCR1", "PROM1", "DCDC2", "CDH6", "CFH", "SPP1", "TPM1", "LRP2", "CUBN", "SLC34A1", "SLC5A12", "SLC13A3", "SLC22A6", "SLC22A8", "ALDOB", "MIOX", "GATM", "PCK1", "HNF4A"}
attr_up = [g for g in core3[(core3["Liver_HepC6"] > 1.0) & (core3["Kidney_aPT"] > 1.0) & (core3["Lung_KRT17pos"] > 0.2)].index if g not in excl]
audit("Fig. 2a", "Liver MASH snATAC enhancer LFC (UP)", "Gene (n=14 donors)", g_enh.reindex(attr_up)["Liv_MASH_Enh"].dropna(), "Two-sided Mann-Whitney U", "Box + individual points")
audit("Fig. 2a", "Kidney DN snATAC enhancer LFC (UP)", "Gene (n=13 donors)", g_enh.reindex(attr_up)["Kid_DN_Enh"].dropna(), "Two-sided Mann-Whitney U", "Box + individual points")

# Fig 3c: Counterfactual AP-1 motif ablation delta (motif - flank)
ism = pd.read_csv(os.path.join(BASE, "stage4_motif_grammar", "ag2_counterfactual_motif_ablation_ism.csv"))
ap1 = ism[ism["motif_family"] == "AP1_FOS_JUN"]
audit("Fig. 3c", "AP-1 ablation delta (Liv Hep_C6)", "Independent distal enhancer (n=10)", ap1["Liv_C6_motif_lfc"] - ap1["Liv_C6_flank_lfc"], "Paired Wilcoxon signed-rank", "Paired slope + points")
audit("Fig. 3c", "AP-1 ablation delta (Kid aPT)", "Independent distal enhancer (n=10)", ap1["Kid_aPT_motif_lfc"] - ap1["Kid_aPT_flank_lfc"], "Paired Wilcoxon signed-rank", "Paired slope + points")

# Fig 4a,b,c: Lung Xenium N=35 patients
x_pat = pd.read_csv(os.path.join(BASE, "stage8_xenium_45lungs", "xenium_35patients_micron_contact.csv"))
x_nde = pd.read_csv(os.path.join(BASE, "stage8_xenium_45lungs", "xenium_zero_spillover_pure4_niche_de.csv"))
pc = x_pat.dropna(subset=["pct_FR_within30um_ActFB", "pct_AT2_within30um_ActFB"])
sub_nd = x_nde.dropna(subset=["AT2_Only_near30", "AT2_Only_far100"])
audit("Fig. 4a", "Patient epithelial Attr6 expression", "Independent patient (N=35)", x_pat["Epi_mean_Attr6"], "Spearman rank correlation", "Individual patient scatter")
audit("Fig. 4b", "Paired <=30um ActFB contact diff (FR - AT2)", "Independent patient (N=25)", pc["pct_FR_within30um_ActFB"] - pc["pct_AT2_within30um_ActFB"], "Two-sided paired Wilcoxon", "Paired slope + boxplots")
audit("Fig. 4c", "Within-AT2 Niche-DE diff (<=30 vs >100um)", "Independent patient (N=31)", sub_nd["AT2_Only_near30"] - sub_nd["AT2_Only_far100"], "Two-sided paired Wilcoxon", "Paired slope + boxplots")

# Fig 5a,b,d: Clinical cohorts
liv = pd.read_csv(os.path.join(BASE, "stage6_clinical", "liver_gse135251_n216_scores.csv"), index_col=0).dropna(subset=["fibrosis", "Attr4_UP_DN"])
kid1 = pd.read_csv(os.path.join(BASE, "stage6_clinical", "kidney_gse137570_c1_n24_scores.csv"), index_col=0)
ibd = pd.read_csv(os.path.join(BASE, "stage10_clinical_expansion", "ibd_gse16879_colon_infliximab.csv"), index_col=0)
audit("Fig. 5a", "Liver MASH GSE135251 Attr4 score", "Independent patient biopsy (n=216)", liv["Attr4_UP_DN"], "Kruskal-Wallis + DeLong ROC", "Box + individual points")
audit("Fig. 5b", "Kidney CKD GSE137570 eGFR", "Independent patient biopsy (n=24)", kid1["GFR"], "Spearman + multivariable OLS", "Individual patient scatter")
audit("Fig. 5d", "Colon IBD GSE16879 Attr4 score", "Colonic mucosal biopsy (n=91)", ibd["Attr4"], "Two-sided Mann-Whitney U + AUROC", "Box + individual points")

out_df = pd.DataFrame(rows)
out_df.to_csv(OUT_CSV, index=False)
print(out_df.to_string(index=False))
