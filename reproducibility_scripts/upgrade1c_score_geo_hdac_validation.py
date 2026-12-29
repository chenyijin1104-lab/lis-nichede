import os, re
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
DATA = r"./data_raw\stage16_geo_hdac"
OUT = os.path.join(WS, "results", "stage16_upgrades", "geo_hdac_validation")
os.makedirs(OUT, exist_ok=True)

attr_df = pd.read_excel(os.path.join(WS, "manuscript", "Source_Data_Nature_v3.xlsx"), sheet_name="Fig1_Attractor_74Genes")
UP58 = attr_df[attr_df["direction"] == "UP_58"][attr_df.columns[0]].astype(str).str.strip().tolist()
DN16 = attr_df[attr_df["direction"] == "DN_16"][attr_df.columns[0]].astype(str).str.strip().tolist()
CC_GENES = ["MKI67", "TOP2A", "PCNA", "CDK1", "CCNB1", "BIRC5", "UBE2C", "CENPF"]
ISR_GENES = ["DDIT3", "ATF4", "CHAC1", "PPP1R15A", "ASNS", "TRIB3", "SESN2"]

def to_log2_cpm(df):
    vals = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    libs = vals.sum(axis=0).replace(0, np.nan)
    cpm = vals.div(libs, axis=1) * 1e6
    return np.log2(cpm + 1.0)

def score_contrast(log_mat, treat_cols, ctrl_cols, dataset, context, perturbation, hdac_class):
    # log_mat: genes x samples (log2 scale)
    t_mean = log_mat[treat_cols].mean(axis=1)
    c_mean = log_mat[ctrl_cols].mean(axis=1)
    lfc = t_mean - c_mean
    # Filter to expressed genes (mean > 0.5 in either arm) for fair gene-level shift test
    expr_ok = (t_mean > 0.5) | (c_mean > 0.5)
    up_g = [g for g in UP58 if g in lfc.index and expr_ok.loc[g]]
    dn_g = [g for g in DN16 if g in lfc.index and expr_ok.loc[g]]
    cc_g = [g for g in CC_GENES if g in lfc.index and expr_ok.loc[g]]
    isr_g = [g for g in ISR_GENES if g in lfc.index and expr_ok.loc[g]]
    bg_lfc = lfc[expr_ok].dropna()
    up_v = lfc.loc[up_g].dropna()
    dn_v = lfc.loc[dn_g].dropna()
    cc_v = lfc.loc[cc_g].dropna()
    isr_v = lfc.loc[isr_g].dropna()
    # Two-sided Wilcoxon vs 0 (and Mann-Whitney vs expressed genome background)
    _, p_up_w = stats.wilcoxon(up_v) if len(up_v) >= 6 else (np.nan, np.nan)
    _, p_up_bg = stats.mannwhitneyu(up_v, bg_lfc, alternative="two-sided") if len(up_v) >= 5 else (np.nan, np.nan)
    _, p_dn_w = stats.wilcoxon(dn_v) if len(dn_v) >= 5 else (np.nan, np.nan)
    # Sample-level Attr4 shift when n_treat>=3 and n_ctrl>=3
    p_samp = np.nan
    if len(treat_cols) >= 3 and len(ctrl_cols) >= 3 and len(up_g) >= 5:
        s_up = log_mat.loc[up_g].mean(axis=0)
        s_dn = log_mat.loc[dn_g].mean(axis=0) if len(dn_g) >= 3 else 0.0
        s_at = s_up - s_dn
        _, p_samp = stats.mannwhitneyu(s_at[treat_cols], s_at[ctrl_cols], alternative="two-sided")
    return {
        "dataset": dataset, "context": context, "perturbation": perturbation, "hdac_class": hdac_class,
        "n_treat": len(treat_cols), "n_ctrl": len(ctrl_cols),
        "n_up_expr": len(up_v), "up_med_lfc": float(up_v.median()) if len(up_v) else np.nan,
        "up_mean_lfc": float(up_v.mean()) if len(up_v) else np.nan,
        "up_pct_pos": float((up_v > 0).mean() * 100) if len(up_v) else np.nan,
        "p_up_wilcoxon0": float(p_up_w), "p_up_vs_bg": float(p_up_bg),
        "n_dn_expr": len(dn_v), "dn_med_lfc": float(dn_v.median()) if len(dn_v) else np.nan,
        "p_dn_wilcoxon0": float(p_dn_w),
        "attr4_delta_mean": float((up_v.mean() if len(up_v) else 0) - (dn_v.mean() if len(dn_v) else 0)),
        "p_sample_mw": float(p_samp) if pd.notna(p_samp) else np.nan,
        "cc_med_lfc": float(cc_v.median()) if len(cc_v) else np.nan,
        "isr_med_lfc": float(isr_v.median()) if len(isr_v) else np.nan,
    }

rows = []

# 1. GSE302383: HCT116 (human colon visceral epithelium!) 6h rapid dTAGv1 degradation of HDAC3, SIN3A, MTA2, LSD1, MIER1
xl_path = os.path.join(DATA, "GSE302383", "GSE302383_Normalised_counts.xlsx")
for sheet, hcls in [("HDAC3", "ClassI_HDAC3_dTAG6h"), ("SIN3A", "ClassI_HDAC1/2_Sin3A_dTAG6h"), ("MTA2", "ClassI_HDAC1/2_NuRD_dTAG6h"), ("LSD1", "ClassI_HDAC1/2_CoREST_dTAG6h"), ("MIER1", "ClassI_HDAC1/2_MIER_dTAG6h")]:
    df = pd.read_excel(xl_path, sheet_name=sheet)
    df = df.dropna(subset=["Genename"]).copy()
    df["Genename"] = df["Genename"].astype(str).str.strip()
    tcols = [c for c in df.columns if "6hv1" in c.lower()]
    ccols = [c for c in df.columns if "control" in c.lower()]
    mat = df.groupby("Genename")[tcols + ccols].sum()
    logm = np.log2(mat + 1.0)
    rows.append(score_contrast(logm, tcols, ccols, "GSE302383", "HCT116_Colon_VisceralEpi", f"{sheet}_dTAGv1_6h_vs_DMSO", hcls))

# 2. GSE84405: Human visceral ovarian epithelium (ARID1A-mut) shHDAC6, ACY1215 (Ricolinostat), CAY10603
g8 = pd.read_csv(os.path.join(DATA, "GSE84405", "GSE84405_Bitler_Zhang_gene_processed.txt.gz"), sep="\t")
g8 = g8.iloc[1:].dropna(subset=["Symbol"]).copy()
g8["Symbol"] = g8["Symbol"].astype(str).str.strip()
cnt_cols = ["shControl", "shHDAC6", "DMSO", "ACY1215", "CAY10603"]
for c in cnt_cols:
    g8[c] = pd.to_numeric(g8[c], errors="coerce").fillna(0.0)
m8 = to_log2_cpm(g8.groupby("Symbol")[cnt_cols].sum())
rows.append(score_contrast(m8, ["shHDAC6"], ["shControl"], "GSE84405", "Ovarian_VisceralEpi", "shHDAC6_vs_shCtrl", "HDAC6_GeneticKD"))
rows.append(score_contrast(m8, ["ACY1215"], ["DMSO"], "GSE84405", "Ovarian_VisceralEpi", "Ricolinostat_ACY1215_vs_DMSO", "HDAC6_SelectiveInh"))
rows.append(score_contrast(m8, ["CAY10603"], ["DMSO"], "GSE84405", "Ovarian_VisceralEpi", "CAY10603_vs_DMSO", "HDAC6_SelectiveInh"))

# 3. Matched Isogenic HT1080 KDAC series (GSE228549 WT + GSE251743 + GSE250542 + GSE302329)
k_wt = pd.read_csv(os.path.join(DATA, "GSE228549", "GSE228549_HT1080_KDAC_counts.txt.gz"), sep="\t")
k_b = pd.read_csv(os.path.join(DATA, "GSE250542", "GSE250542_HT1080_KDACb_counts.tsv.gz"), sep="\t")
k_c = pd.read_csv(os.path.join(DATA, "GSE251743", "GSE251743_HT1080_KDACc_counts.tsv.gz"), sep="\t")
k_f = pd.read_csv(os.path.join(DATA, "GSE302329", "GSE302329_HT1080_KDACf_counts.tsv.gz"), sep="\t")

def prep_kdac(df):
    d = df.dropna(subset=["Gene_name"]).copy()
    d["Gene_name"] = d["Gene_name"].astype(str).str.strip()
    num = [c for c in d.columns if c not in ("Gene_id", "Gene_name", "Uniprot_id")]
    return d.groupby("Gene_name")[num].sum()

kw, kb, kc, kf = prep_kdac(k_wt), prep_kdac(k_b), prep_kdac(k_c), prep_kdac(k_f)
km = pd.concat([kw, kb, kc, kf], axis=1, join="inner")
km_log = to_log2_cpm(km)
wt_cols = [c for c in kw.columns if c.startswith("WT")]
kdac_contrasts = [
    ("HDAC6_KO", [c for c in kf.columns if "6KO" in c], "HDAC6_KO"),
    ("HDAC6_H216A_CatDead_CD1", [c for c in kw.columns if c.startswith("6H216A")], "HDAC6_CatDead"),
    ("HDAC6_H611A_CatDead_CD2", [c for c in kw.columns if c.startswith("6H611A")], "HDAC6_CatDead"),
    ("TubastatinA_WT_2wk", [c for c in kc.columns if c.startswith("wttub")], "HDAC6_SelectiveInh"),
    ("HDAC7_H709A_CatDead", [c for c in kb.columns if c.startswith("7H709A")], "ClassIIa_HDAC7_CatDead"),
    ("HDAC4_H803A_CatDead", [c for c in kb.columns if c.startswith("4H803A")], "ClassIIa_HDAC4_CatDead"),
    ("TMP195_ClassIIa_Inh", [c for c in kb.columns if c.startswith("WT_TMP195")], "ClassIIa_SelectiveInh"),
    ("HDAC8_H143A_CatDead", [c for c in kw.columns if c.startswith("8H143A")], "ClassI_HDAC8_CatDead"),
    ("PCI34051_HDAC8_Inh", [c for c in kc.columns if c.startswith("wtpci")], "ClassI_HDAC8_SelectiveInh"),
]
for lbl, tcols, hcls in kdac_contrasts:
    if tcols:
        rows.append(score_contrast(km_log, tcols, wt_cols, "GSE228549/250542/251743/302329", "HT1080_Isogenic_KDAC", lbl, hcls))

# 4. GSE180248: Human iPSC-CM (pan-HDACi Givinostat vs selective HDAC6i Ricolinostat, Tubastatin A, TYA-018)
g18_soft = open(os.path.join(DATA, "GSE180248", "GSE180248_soft_quick.txt"), encoding="utf-8", errors="ignore").read()
g18_titles = re.findall(r"!Sample_title = (.*)", g18_soft)
g18 = pd.read_csv(os.path.join(DATA, "GSE180248", "GSE180248_HDAC6i_cardioprotection_in_BAG3_iPSC_model_Submission2_TPM_Transcript.txt.gz"), sep="\t")
g18_gcol = g18.columns[0]
g18[g18_gcol] = g18[g18_gcol].astype(str).str.strip()
g18_mat = np.log2(g18.groupby(g18_gcol).sum(numeric_only=True) + 1.0)
# Map TT_Xa -> TT-Xa
tmap = {}
for t in g18_titles:
    m = re.search(r"(TT[_-]\d+[ab])", t)
    if m:
        col = m.group(1).replace("_", "-")
        if col in g18_mat.columns:
            tmap[col] = t.strip()
dmso_24 = [c for c, t in tmap.items() if "DMSO" in t and "24_Hours" in t]
for drg, hcls in [("Givinostat (1uM)", "PanHDACi_Hydroxamate"), ("Givinostat (3uM)", "PanHDACi_Hydroxamate"),
                  ("Ricolinostat (1uM)", "HDAC6_SelectiveInh"), ("Ricolinostat (3uM)", "HDAC6_SelectiveInh"),
                  ("Tubastatin", "HDAC6_SelectiveInh"), ("TYA-018", "HDAC6_SelectiveInh")]:
    tc = [c for c, t in tmap.items() if drg in t and "24_Hours" in t]
    if tc and dmso_24:
        rows.append(score_contrast(g18_mat, tc, dmso_24, "GSE180248", "hiPSC_CM_NonVisceralCtrl", f"{drg}_24h_vs_DMSO", hcls))

# 5. GSE309350: Systematic individual HDAC1..11 knockdown in hiPSC-CM
g309 = pd.read_csv(os.path.join(DATA, "GSE309350", "GSE309350_Processed_TPM.csv.gz"))
g309 = g309.dropna(subset=["Gene.name"]).copy()
g309["Gene.name"] = g309["Gene.name"].astype(str).str.strip()
g309_mat = np.log2(g309.groupby("Gene.name").sum(numeric_only=True) + 1.0)
ctrl309 = [c for c in g309_mat.columns if re.match(r"^N2\.", c)]
if ctrl309:
    for i_h in range(1, 12):
        tc = [c for c in g309_mat.columns if re.match(rf"^H{i_h}\.", c)]
        if tc:
            rows.append(score_contrast(g309_mat, tc, ctrl309, "GSE309350", "hiPSC_CM_AllHDAC_KD", f"HDAC{i_h}_KD_vs_NT", f"HDAC{i_h}_KD"))
else:
    print("NOTE GSE309350 cols:", list(g309_mat.columns[-12:]))

# 6. GSE286177: siHDAC7 in 2 patient GSC lines
for fn, line in [("GSE286177_gb11_sictrl_sihdac7.txt.gz", "GB11"), ("GSE286177_gb2_sictrl_sihdac7.txt.gz", "GB2")]:
    df7 = pd.read_csv(os.path.join(DATA, "GSE286177", fn), sep="\t").dropna(subset=["genes"])
    df7["genes"] = df7["genes"].astype(str).str.strip()
    m7 = to_log2_cpm(df7.groupby("genes").sum(numeric_only=True))
    tc = [c for c in m7.columns if "hdac" in c.lower()]
    cc = [c for c in m7.columns if "ctrl" in c.lower()]
    rows.append(score_contrast(m7, tc, cc, "GSE286177", f"GBM_{line}_NonVisceral", "siHDAC7_vs_siCtrl", "HDAC7_KD"))

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "geo_independent_hdac_perturb_validation.csv"), index=False)
print("=== INDEPENDENT GEO HDAC PERTURBATION VALIDATION (58-UP / 16-DN / Attr4) ===")
cols_show = ["dataset", "context", "perturbation", "n_up_expr", "up_med_lfc", "up_pct_pos", "p_up_wilcoxon0", "dn_med_lfc", "attr4_delta_mean", "cc_med_lfc"]
print(res[cols_show].round(4).to_string(index=False))
