import os, json
import numpy as np
import pandas as pd
from scipy.stats import shapiro, wilcoxon, mannwhitneyu, spearmanr

BASE = r".\results"
OUT = os.path.join(BASE, "v3_master_numbers_audit.json")

audit = {}

# 1. Stage 14 HDAC7 / WDR5 / CHMP6 / XPO1 deepdive exact dump (skip wide gene_level_audit)
s14 = os.path.join(BASE, "stage14_hdac7_wdr5_escrt_deepdive")
for fn in sorted(os.listdir(s14)):
    if fn.endswith(".csv") and "gene_level_audit" not in fn and "layer7_crispri_switches_collapsed_audit" not in fn:
        df = pd.read_csv(os.path.join(s14, fn))
        print(f"\n=== STAGE14: {fn} (shape={df.shape}) ===")
        print(df.to_string(index=False) if len(df) <= 30 else df.head(20).to_string(index=False))

# 2. LIS-NicheDE exact significant rows
dfl = pd.read_csv(os.path.join(BASE, "stage13_lis_nichede_benchmark/lis_nichede_2organ_subcellular_benchmark.csv"))
print("\n=== LIS-NICHEDE M3 SIGNIFICANT GENES ===")
sub_lis = dfl[(dfl["method"] == "M3_LIS_NicheDE") & (dfl["wilcoxon_p"] < 0.05) & (dfl["delta_med"] > 0)]
print(sub_lis.to_string(index=False))

# 3. Tahoe-100M paired HDAC-subtype exact test (Panobinostat / Belinostat vs Tucidinostat)
dfc = pd.read_csv(os.path.join(BASE, "stage13_autodl_results/tahoe100m_cell_drug_collapsed.csv"))
print("\n=== TAHOE CELL_DRUG_COLLAPSED COLS ===", dfc.columns.tolist(), "shape:", dfc.shape)
# Inspect visceral flag / hTERT-HPNE
if "organ" in dfc.columns:
    print("Organs in Tahoe:", dfc["organ"].value_counts().to_dict())
hpne = dfc[dfc["cell_name"].str.contains("HPNE", case=False, na=False)]
print("hTERT-HPNE top 10 suppressors:")
print(hpne.sort_values("med_up_stat").head(10)[["cell_name","drug","moa_fine","med_up_stat","attr_lfc","cc_lfc","isr_lfc"]].to_string(index=False))

# Paired Panobinostat/Belinostat vs Tucidinostat on visceral lines
dfv = dfc[dfc["lineage_group"].astype(str).str.contains("Visceral", case=False, na=False)] if "lineage_group" in dfc.columns else dfc
print("Lineage groups in Tahoe:", dfc["lineage_group"].value_counts().to_dict() if "lineage_group" in dfc.columns else "none")
piv = dfv.pivot_table(index="cell_name", columns="drug", values="med_up_stat", aggfunc="median")
for d1 in ["Panobinostat", "Belinostat", "Vorinostat", "Entinostat"]:
    if d1 in piv.columns and "Tucidinostat" in piv.columns:
        pair = piv[[d1, "Tucidinostat"]].dropna()
        diff = pair[d1] - pair["Tucidinostat"]
        w_p = wilcoxon(diff).pvalue if len(diff) >= 5 else np.nan
        sw_W, sw_p = shapiro(diff) if 3 <= len(diff) <= 5000 else (np.nan, np.nan)
        print(f"PAIRED {d1} vs Tucidinostat: n={len(diff)}, neg={(diff<0).sum()}/{len(diff)}, med_diff={diff.median():.4f}, wilcoxon_p={w_p:.3e}, shapiro_p={sw_p:.3e}")

# 4. CellGemma BOTH vote_attr_z and pred_attr_z
dfcg = pd.read_csv(os.path.join(BASE, "stage13_autodl_results/cellgemma_gene_kd_results.csv"))
print("\n=== CELLGEMMA GENE KD (k562) FULL ===")
print(dfcg[dfcg["context"]=="k562"][["perturbation","category","vote_attr_z","pred_attr_z","pred_attr_lfc","resid_over_ms_attr"]].sort_values("vote_attr_z", ascending=False).to_string(index=False))
dfcd = pd.read_csv(os.path.join(BASE, "stage13_autodl_results/cellgemma_drug_results.csv"))
print("\n=== CELLGEMMA DRUG (tahoe) FULL ===")
print(dfcd[dfcd["context"]=="tahoe"][["perturbation","category","vote_attr_z","pred_attr_z","pred_attr_lfc","resid_over_ms_attr"]].sort_values("vote_attr_z").to_string(index=False))

# 5. Parse-10M check TL1A exact row
dfp = pd.read_csv(os.path.join(BASE, "stage13_autodl_results/parse10m_90cytokines_donor_summary.csv"))
print("\n=== PARSE-10M TL1A / TGFB / IL4 / IL10 / IFNs ===")
print(dfp[dfp["cytokine"].str.contains("TL1A|TGF|IL-4$|IL-10$|IFN-beta|IFN-gamma|IFN-omega|IL-15$|TNF-alpha", case=False, regex=True)][["cytokine","n_donors","med_attr","pct_pos_donors","wilcoxon_p_attr","med_attr_resid","wilcoxon_p_resid"]].to_string(index=False))

# 6. Kang 2024 exact totals
dfkd = pd.read_csv(os.path.join(BASE, "stage13_kang2024_30cancers/kang2024_104cohorts_donor_pseudobulk.csv"))
print("\n=== KANG 2024 DONOR PSEUDOBULK EXACT TOTALS ===")
print("Cols:", dfkd.columns.tolist(), "rows:", len(dfkd))
if "donor_id" in dfkd.columns:
    print("Unique donors:", dfkd["donor_id"].nunique())
if "patient_id" in dfkd.columns:
    print("Unique patients:", dfkd["patient_id"].nunique())
if "dataset" in dfkd.columns:
    print("Unique datasets:", dfkd["dataset"].nunique())
if "n_cells" in dfkd.columns:
    print("Total cells:", int(dfkd["n_cells"].sum()))
if "cell_type" in dfkd.columns:
    print("Cell types:", dfkd.groupby("cell_type")["n_cells"].sum().to_dict())
