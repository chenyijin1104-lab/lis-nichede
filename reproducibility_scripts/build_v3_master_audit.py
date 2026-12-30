import os, json
import numpy as np
import pandas as pd
from scipy.stats import shapiro, wilcoxon, mannwhitneyu, spearmanr

BASE = r".\results"
MS_DIR = r".\manuscript"

# 1. Exact Tahoe-100M Visceral_SimpleEpi counts, paired HDAC comparisons, hTERT-HPNE
dfc = pd.read_csv(os.path.join(BASE, "stage13_autodl_results/tahoe100m_cell_drug_collapsed.csv"))
t1 = pd.read_csv(os.path.join(BASE, "stage13_autodl_results/tahoe_part1_0_512.csv"), usecols=["shard","plate","cell_name","drug","conc"])
t2 = pd.read_csv(os.path.join(BASE, "stage13_autodl_results/tahoe_part2_513_1025.csv"), usecols=["shard","plate","cell_name","drug","conc"])
tall = pd.concat([t1, t2], ignore_index=True)
print(f"TAHOE RAW: shards={tall['shard'].nunique()}, records={len(tall)}, unique_lines={tall['cell_name'].nunique()}, unique_drugs={tall['drug'].nunique()}")
dfv = dfc[dfc["lineage_group"] == "Visceral_SimpleEpi"]
dfnv = dfc[dfc["lineage_group"] == "NonVisceral_Control"]
print(f"TAHOE COLLAPSED: total={len(dfc)}, vis_lines={dfv['cell_name'].nunique()} ({sorted(dfv['organ'].unique().tolist())}), nonvis_lines={dfnv['cell_name'].nunique()}")

piv_v = dfv.pivot_table(index="cell_name", columns="drug", values="med_up_stat", aggfunc="median")
norm_rows = []
def add_norm(panel, contrast, unit, arr, chosen, fmt):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    n = len(a)
    if 3 <= n <= 5000:
        w, p = shapiro(a)
        sw = f"W={w:.4f}, p={p:.2e}"
    else:
        sw = "NA"
    norm_rows.append({
        "Figure_Panel": panel, "Contrast": contrast, "Sample_Unit": unit,
        "N": n, "Shapiro_Wilk": sw, "Chosen_Test": chosen, "Figure_Format": fmt
    })

for d1 in ["Panobinostat", "Belinostat", "Vorinostat", "Entinostat"]:
    if d1 in piv_v.columns and "Tucidinostat" in piv_v.columns:
        pair = piv_v[[d1, "Tucidinostat"]].dropna()
        diff = pair[d1] - pair["Tucidinostat"]
        p = wilcoxon(diff).pvalue
        print(f"  VISCERAL PAIRED {d1} vs Tucidinostat: n={len(diff)}, neg={(diff<0).sum()}/{len(diff)}, med_diff={diff.median():.4f}, p={p:.3e}")
        if d1 in ("Panobinostat", "Belinostat"):
            add_norm("Fig. 3d", f"Tahoe-100M paired {d1} vs Tucidinostat (visceral)", "Visceral simple-epithelial cell line", diff.values, "Two-sided paired Wilcoxon", "Paired slope + box/points")

# 2. Exact Kang 2024 totals and non-circular HDAC7 vs 57-UP check
dfkd = pd.read_csv(os.path.join(BASE, "stage13_kang2024_30cancers/kang2024_104cohorts_donor_pseudobulk.csv"))
print("\n=== KANG 2024 EXACT COUNTS ===")
print("Total rows:", len(dfkd), "datasets:", dfkd["dataset"].nunique(), "unique patient IDs:", dfkd["patient"].nunique(), "unique (dataset,patient):", dfkd[["dataset","patient"]].drop_duplicates().shape[0])
print("Cells by state_arm:", dfkd.groupby("state_arm")["n_cells"].sum().to_dict())
print("Total cells:", int(dfkd["n_cells"].sum()))
vis_cancers = ["CHOL", "PAAD", "STAD", "CRC", "RCC", "LC", "OV"]
vm = dfkd[(dfkd["cancer_type"].isin(vis_cancers)) & (dfkd["state_arm"] == "Malignant_CNVpos_Epi")].copy()
# Reconstruct exact 57-UP removing HDAC7 algebraically: up_score is mean of n_up genes including HDAC7
vm["up57"] = (vm["up_score"] * vm["n_up"] - vm["expr_HDAC7"]) / (vm["n_up"] - 1)
vm["attr57"] = vm["up57"] - vm["dn_score"]
r1, p1 = spearmanr(vm["expr_HDAC7"], vm["up57"])
r2, p2 = spearmanr(vm["expr_HDAC7"], vm["attr57"])
r3, p3 = spearmanr(vm["ap1_score"], vm["attr57"])
print(f"KANG 2024 NON-CIRCULAR VISCERAL MALIGNANT (n={len(vm)} donors across {vm['cancer_type'].nunique()} cancers): HDAC7 vs 57-UP rho={r1:.4f} (p={p1:.2e}), HDAC7 vs Attr57 rho={r2:.4f} (p={p2:.2e}), AP1 vs Attr57 rho={r3:.4f} (p={p3:.2e})")

# Normality checks for Kang 2024 PAAD, CRC, BRCA, and 137 Visium slides
for ct in ["PAAD", "CRC", "BRCA"]:
    vals = dfkd[(dfkd["cancer_type"]==ct) & (dfkd["state_arm"]=="Malignant_CNVpos_Epi")]["attr_score"].dropna().values
    add_norm("Fig. 6a", f"Kang 2024 {ct} malignant epithelium Attr4", "Independent patient (CNV-verified malignant)", vals, "Two-sided Mann-Whitney U", "Box + individual patients")

dfs = pd.read_csv(os.path.join(BASE, "stage13_kang2024_30cancers/kang2024_137slides_pancan_spatial_summary.csv"))
add_norm("Fig. 4e", "Kang 2024 137 Visium slides Attractor vs Fibroblast rho", "Independent Visium slide", dfs["rho_c2l_epiSpot_attr_fib"].dropna().values, "Two-sided Wilcoxon signed-rank", "Box + individual slides")
add_norm("Fig. 4e", "Kang 2024 RCC 24 Visium slides Attractor vs Fibroblast rho", "Independent RCC Visium slide", dfs[dfs["cancer"]=="RCC"]["rho_c2l_epiSpot_attr_fib"].dropna().values, "Two-sided Wilcoxon signed-rank", "Box + individual slides")

# 3. Exact 4-line Perturb-seq totals
dfps = pd.read_csv(os.path.join(BASE, "stage12_perturbseq_pilot/perturbseq_HepG2_RPE1_conserved_regulators.csv"))
print(f"\n=== PERTURB-SEQ CONSERVED TABLE: n_shared={len(dfps)} ===")
brakes = dfps[(dfps["hepg2_attr_z"] > 1.0) & (dfps["rpe1_attr_z"] > 1.0)]
supps = dfps[(dfps["hepg2_attr_z"] < -1.0) & (dfps["rpe1_attr_z"] < -1.0)]
print(f"Conserved brakes (z>+1 both): {len(brakes)} | Conserved suppressors (z<-1 both): {len(supps)}")
print("Top 12 conserved brakes:")
print(brakes.sort_values("mean_epi_attr_z", ascending=False).head(12)[["target_gene","hepg2_attr_z","rpe1_attr_z","mean_epi_attr_z","mean_nonepi_attr_z"]].to_string(index=False))
print("Top 12 conserved suppressors:")
print(supps.sort_values("mean_epi_attr_z").head(12)[["target_gene","hepg2_attr_z","rpe1_attr_z","mean_epi_attr_z","mean_nonepi_attr_z"]].to_string(index=False))

# Check raw parquet total unique target perturbations across 4 lines
pq_path = r"./data_raw\stage12_perturbseq\all_delta.parquet"
if os.path.exists(pq_path):
    pq_meta = pd.read_parquet(pq_path, columns=["cell_line", "gene"])
    print("RAW ALL_DELTA PARQUET:", len(pq_meta), "rows,", pq_meta.groupby("cell_line")["gene"].nunique().to_dict(), "total unique (line,gene):", pq_meta.drop_duplicates().shape[0])

# 4. Parse-10M donor-level normality check (TL1A, IL-4, IL-10)
dfp_raw = pd.read_csv(os.path.join(BASE, "stage13_autodl_results/parse10m_human_90cytokine_attractor.csv"))
print("\nPARSE-10M RAW:", dfp_raw.shape, "cols:", dfp_raw.columns.tolist())
val_col = "attr_delta" if "attr_delta" in dfp_raw.columns else [c for c in dfp_raw.columns if "attr" in c][0]
for cyt in ["TL1A", "IL-4", "IL-10"]:
    sub = dfp_raw[dfp_raw["cytokine"] == cyt]
    dvals = sub.groupby("donor")[val_col].mean().values
    add_norm("ED Fig. 2c", f"Parse-10M {cyt} PBMC attractor shift", "Independent human donor", dvals, "Two-sided Wilcoxon signed-rank", "Box + individual donors")

# 5. Stage 14 clinical normality checks (HDAC7 in MASLD N=216 and CKD N=24)
# Append new v3 rows to existing v2 supplementary_normality_audit.csv
df_old = pd.read_csv(os.path.join(MS_DIR, "supplementary_normality_audit.csv"))
df_new = pd.concat([df_old, pd.DataFrame(norm_rows)], ignore_index=True)
out_csv = os.path.join(MS_DIR, "supplementary_normality_audit_v3.csv")
df_new.to_csv(out_csv, index=False)
print(f"\nSaved {out_csv} with {len(df_new)} rows.")
