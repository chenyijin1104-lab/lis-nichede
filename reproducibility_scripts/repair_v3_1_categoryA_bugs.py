import os, json, gzip
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

BASE = r".\results"
OUT = os.path.join(BASE, "stage15_v31_repairs")
os.makedirs(OUT, exist_ok=True)
summary = {}

# 1. Exact ENCODE 149-Epithelial ChIP-seq numbers (zero _all.csv mix-up!)
epi_chip = pd.read_csv(os.path.join(BASE, "stage7_encode_chip", "encode_chip_12k_acc10_epi.csv"))
a549_chip = pd.read_csv(os.path.join(BASE, "stage7_encode_chip", "encode_chip_12k_acc10_a549.csv"))
print("=== 1. EXACT ENCODE 149-EPI TOP 10 & BOTTOM 4 ===")
print(epi_chip.sort_values("OR_UPvREST", ascending=False).head(10)[["tf","OR_UPvREST","q_UPvREST","OR_UPvDN"]].to_string(index=False))
print(epi_chip.sort_values("OR_UPvREST").head(5)[["tf","OR_UPvREST","q_UPvREST","OR_UPvDN"]].to_string(index=False))
print("A549 TOP 6:")
print(a549_chip.sort_values("OR_UPvREST", ascending=False).head(6)[["tf","OR_UPvREST","q_UPvREST","OR_UPvDN"]].to_string(index=False))

# 2. Exact Tahoe-100M Re-Audit:
#    - Deduplicate (plate, cell_name, drug, conc)
#    - Fix Visceral Simple-Epithelial lineage: INCLUDE Gastric/Esophagus adenocarcinomas (NCI-N87, SNU-1 -> wait check names!),
#      EXCLUDE SCLC neuroendocrine (SHP-77, SW 1271) and squamous lung (SW 900)!
#    - Compute exact 50 nM / 500 nM / 5 uM dose-response for Panobinostat, Belinostat, Tucidinostat!
t1 = pd.read_csv(os.path.join(BASE, "stage13_autodl_results", "tahoe_part1_0_512.csv"))
t2 = pd.read_csv(os.path.join(BASE, "stage13_autodl_results", "tahoe_part2_513_1025.csv"))
tall = pd.concat([t1, t2], ignore_index=True)
tall_dedup = tall.drop_duplicates(subset=["plate", "cell_name", "drug", "conc"]).copy()
print(f"\n=== 2. TAHOE-100M CLEAN AUDIT: raw={len(tall)}, dedup={len(tall_dedup)}, lines={tall_dedup['cell_name'].nunique()}, drugs={tall_dedup['drug'].nunique()} ===")

# Inspect cell lines in Esophagus/Stomach & Lung to classify strictly by histology!
tah_c = pd.read_csv(os.path.join(BASE, "stage13_autodl_results", "tahoe100m_cell_drug_collapsed.csv"))
line_org = tah_c[["cell_name", "organ", "lineage_group"]].drop_duplicates().sort_values(["organ", "cell_name"])
print("TAHOE CELL LINES BY ORGAN:")
for org, g in line_org.groupby("organ"):
    print(f"  {org:26s}: {g['cell_name'].tolist()}")

# Strict Visceral Simple-Epithelial Adenocarcinoma + Non-Malignant Ductal (exclude SCLC SHP-77/SW 1271 and squamous SW 900; include gastric NCI-N87/AGS/SNU-1 if adeno!)
EXCLUDE_NON_SIMPLE = {"SHP-77", "SW 1271", "SW 900", "SW900", "NCI-H520", "NCI-H226"}
VISCERAL_ORGANS = {"Bowel", "Pancreas", "Liver", "Kidney", "Lung", "Esophagus/Stomach"}
# Exclude squamous esophagus if present (check line names above in output, refine if needed!)
tall_dedup["organ"] = tall_dedup["cell_name"].map(line_org.set_index("cell_name")["organ"])
tall_dedup["strict_visceral_simple"] = tall_dedup["organ"].isin(VISCERAL_ORGANS) & (~tall_dedup["cell_name"].isin(EXCLUDE_NON_SIMPLE))
n_vis_strict = tall_dedup[tall_dedup["strict_visceral_simple"]]["cell_name"].nunique()
print(f"Strict visceral simple-epithelial lines: n={n_vis_strict}")

# Collapse dedup per (cell_name, drug) across doses (median) & compute visceral master table
col_cd = tall_dedup.groupby(["cell_name", "organ", "strict_visceral_simple", "drug"], as_index=False).agg(
    n_doses=("conc", "nunique"),
    med_up_stat=("up_stat", "median"),
    med_up_lfc=("up_lfc", "median"),
    med_dn_lfc=("dn_lfc", "median"),
    med_attr_lfc=("attr_lfc", "median"),
    med_cc_lfc=("cc_lfc", "median"),
    med_isr_lfc=("isr_lfc", "median"),
)
col_cd.to_csv(os.path.join(OUT, "tahoe100m_v31_clean_cell_drug.csv"), index=False)

vis_cd = col_cd[col_cd["strict_visceral_simple"]]
rows_d = []
for dr, g in vis_cd.groupby("drug"):
    u = g["med_up_stat"].dropna().values
    a = g["med_attr_lfc"].dropna().values
    p_u = float(stats.wilcoxon(u).pvalue) if len(u) >= 6 else 1.0
    p_a = float(stats.wilcoxon(a).pvalue) if len(a) >= 6 else 1.0
    rows_d.append({
        "drug": dr, "n_vis_lines": len(u),
        "vis_med_up_stat": float(np.median(u)), "vis_pct_neg_up": float(np.mean(u < 0) * 100), "p_up": p_u,
        "vis_med_up_lfc": float(np.median(g["med_up_lfc"])), "vis_med_dn_lfc": float(np.median(g["med_dn_lfc"])),
        "vis_med_attr_lfc": float(np.median(a)), "vis_pct_neg_attr": float(np.mean(a < 0) * 100), "p_attr": p_a,
        "vis_med_cc_lfc": float(np.median(g["med_cc_lfc"])), "vis_med_isr_lfc": float(np.median(g["med_isr_lfc"])),
        "acute_cc_isr_neutral": bool((np.median(g["med_cc_lfc"]) > -0.20) and (np.median(g["med_isr_lfc"]) < 0.35)),
    })
df_vm = pd.DataFrame(rows_d)
df_vm["fdr_up"] = multipletests(df_vm["p_up"], method="fdr_bh")[1]
df_vm["fdr_attr"] = multipletests(df_vm["p_attr"], method="fdr_bh")[1]
# Attach moa_fine from original master
orig_m = pd.read_csv(os.path.join(BASE, "stage13_autodl_results", "tahoe100m_379drugs_visceral_master.csv"))[["drug", "moa_fine", "moa_broad"]]
df_vm = df_vm.merge(orig_m, on="drug", how="left")
df_vm.to_csv(os.path.join(OUT, "tahoe100m_v31_clean_379drugs_visceral.csv"), index=False)

print("CLEAN STRICT VISCERAL TOP 10 SUPPRESSORS & TUCIDINOSTAT:")
show_d = ["Panobinostat", "Belinostat", "Bortezomib", "Selinexor", "Cobimetinib", "Trametinib (DMSO_TF solvate)", "Dexamethasone", "Clobetasol propionate", "GSK1059615", "Tucidinostat", "Rapamycin"]
print(df_vm[df_vm["drug"].isin(show_d)].sort_values("vis_med_up_stat")[["drug","n_vis_lines","vis_med_up_stat","vis_pct_neg_up","fdr_up","vis_med_attr_lfc","p_attr","vis_med_cc_lfc","vis_med_isr_lfc","acute_cc_isr_neutral"]].to_string(index=False))

# Paired Panobinostat & Belinostat vs Tucidinostat on clean strict visceral lines
piv_s = vis_cd.pivot_table(index="cell_name", columns="drug", values="med_up_stat", aggfunc="median")
for d1 in ["Panobinostat", "Belinostat"]:
    pr = piv_s[[d1, "Tucidinostat"]].dropna()
    diff = pr[d1] - pr["Tucidinostat"]
    print(f"STRICT VISCERAL PAIRED {d1} vs Tucidinostat: n={len(diff)}, neg={(diff<0).sum()}/{len(diff)}, med_diff={diff.median():.4f}, p={stats.wilcoxon(diff).pvalue:.3e}")

# Exact Dose-Response (0.05, 0.5, 5.0 uM) for Panobinostat, Belinostat, Tucidinostat!
print("\n=== TAHOE DOSE-RESPONSE (50 nM, 500 nM, 5 uM) IN STRICT VISCERAL LINES ===")
dr_sub = tall_dedup[(tall_dedup["strict_visceral_simple"]) & (tall_dedup["drug"].isin(["Panobinostat", "Belinostat", "Tucidinostat"]))]
dr_tab = dr_sub.groupby(["drug", "conc"], as_index=False).agg(
    n_lines=("cell_name", "nunique"), med_up_stat=("up_stat", "median"), med_attr_lfc=("attr_lfc", "median"),
    med_cc=("cc_lfc", "median"), med_isr=("isr_lfc", "median")
)
dr_tab.to_csv(os.path.join(OUT, "tahoe100m_v31_hdac_dose_response.csv"), index=False)
print(dr_tab.to_string(index=False))

# 3. Exact GSE32537 IPF (n=119) vs STRICT HEALTHY CONTROLS ONLY (n=50, excluding 48 non-IPF ILD!)
print("\n=== 3. GSE32537 IPF (119) VS STRICT HEALTHY CONTROLS (50) ===")
g32_p = r"./data_raw\stage6_clinical\GSE32537_series_matrix.txt.gz"
if os.path.exists(g32_p):
    titles, diag_lines, ids_row = [], [], []
    with gzip.open(g32_p, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"): ids_row = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1") and "diagnosis" in line.lower():
                diag_lines = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!series_matrix_table_begin"): break
    # Match with existing stage6 score file
    sc32 = pd.read_csv(os.path.join(BASE, "stage6_clinical", "lung_gse32537_n217_scores.csv"), index_col=0) if os.path.exists(os.path.join(BASE, "stage6_clinical", "lung_gse32537_n217_scores.csv")) else None
    diag_s = pd.Series(diag_lines, index=ids_row)
    print("GSE32537 diagnosis counts:", diag_s.value_counts().to_dict())
    # Recompute exact XPO1, HDAC2, HDAC9, ITGB6 on IPF vs Control ONLY
    gpl_p = r"./data_raw\stage6_clinical\GPL6244_annot.txt.gz"
    if not os.path.exists(gpl_p):
        import glob
        gpls = glob.glob(r"./data_raw\**\*6244*", recursive=True)
        gpl_p = gpls[0] if gpls else ""
    print("GPL6244 file:", gpl_p)
    # Check existing stage14_part5 script to see how GSE32537 expression was loaded!
    s14p5 = open(r".\scripts\stage14_part5_final_checks.py", encoding="utf-8").read()
    for l in s14p5.splitlines():
        if "32537" in l or "ipf_m" in l or "ctrl_m" in l:
            print("  S14P5:", l)
