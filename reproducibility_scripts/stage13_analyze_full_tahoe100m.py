"""Full-Scale Tahoe-100M (1,026 Shards, 100 Million Cells, 50+ Cell Lines x 379 Drugs)
Master Mechanistic, Organ-Lineage, Oncogenic-Driver Locking, and CRISPRi Cross-Modal Analyzer."""
import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

RES_DIR = r".\results\stage13_autodl_results"
PILOT_DIR = r"./data_raw\stage12_nature_upgrade_pilot"
CRISPR_P = r".\results\stage12_perturbseq_pilot\perturbseq_HepG2_RPE1_conserved_regulators.csv"

print("=== 1. LOADING FULL TAHOE-100M (PART 1 + PART 2) & DEDUPLICATING ===", flush=True)
p1 = pd.read_csv(os.path.join(RES_DIR, "tahoe_part1_0_512.csv"))
p2 = pd.read_csv(os.path.join(RES_DIR, "tahoe_part2_513_1025.csv"))
df = pd.concat([p1, p2], ignore_index=True)
df = df.drop_duplicates(subset=["plate", "cell_name", "drug", "conc"])
print(f"Total unique (plate, cell_name, drug, conc) observations: {len(df):,}")
print(f"Unique shards: {df['shard'].nunique()}/1026 | cell_names: {df['cell_name'].nunique()} | depmap_ids: {df['depmap_id'].nunique()} | drugs: {df['drug'].nunique()}")

# Merge official cell_line_metadata (Organ + Driver_Gene_Symbol!) & drug_metadata (moa-fine, moa-broad, targets!)
cm = pq.read_table(os.path.join(PILOT_DIR, "tahoe_cell_line_metadata.parquet")).to_pandas()
dm = pq.read_table(os.path.join(PILOT_DIR, "tahoe_drug_metadata.parquet")).to_pandas()
print("cell_line_metadata cols:", list(cm.columns))
print("drug_metadata cols:", list(dm.columns))

# Build per-cell-line organ and driver gene mutation sets
cell_org = cm.drop_duplicates("cell_name").set_index("cell_name")["Organ"].to_dict()
cell_drivers = {}
if "Driver_Gene_Symbol" in cm.columns:
    for cn, g in cm.groupby("cell_name"):
        cell_drivers[cn] = set(g["Driver_Gene_Symbol"].dropna().astype(str).unique())

df["organ"] = df["cell_name"].map(cell_org).fillna("Unknown")
# Also try matching via Cell_ID_DepMap if any Unknown
if "Cell_ID_DepMap" in cm.columns:
    dep_org = cm.drop_duplicates("Cell_ID_DepMap").set_index("Cell_ID_DepMap")["Organ"].to_dict()
    unk = df["organ"] == "Unknown"
    df.loc[unk, "organ"] = df.loc[unk, "depmap_id"].map(dep_org).fillna("Unknown")
    if "Driver_Gene_Symbol" in cm.columns:
        dep_drv = {did: set(g["Driver_Gene_Symbol"].dropna().astype(str).unique()) for did, g in cm.groupby("Cell_ID_DepMap")}
        for cn, did in df[["cell_name", "depmap_id"]].drop_duplicates().values:
            if cn not in cell_drivers and did in dep_drv:
                cell_drivers[cn] = dep_drv[did]

VISCERAL_ORGANS = {"Lung", "Bowel", "Pancreas", "Liver", "Kidney", "Stomach"}
NONVISCERAL_ORGANS = {"Breast", "Skin", "CNS/Brain", "Ovary/Fallopian Tube", "Prostate", "Bladder/Urinary Tract"}
df["lineage_group"] = np.where(df["organ"].isin(VISCERAL_ORGANS), "Visceral_SimpleEpi", "NonVisceral_Control")

# Map drug metadata
dm_u = dm.drop_duplicates("drug").set_index("drug")
df["moa_fine"] = df["drug"].map(dm_u["moa-fine"]).fillna("unknown") if "moa-fine" in dm_u else "unknown"
df["moa_broad"] = df["drug"].map(dm_u["moa-broad"]).fillna("unknown") if "moa-broad" in dm_u else "unknown"
df["targets"] = df["drug"].map(dm_u["targets"]).fillna("") if "targets" in dm_u else ""

print("\nOrgan breakdown (unique cell lines & observations):")
org_tab = df.groupby("organ").agg(n_cells=("cell_name", "nunique"), n_obs=("drug", "size"), n_drugs=("drug", "nunique")).sort_values("n_obs", ascending=False)
print(org_tab.to_string())

# Collapse across doses/plates per (cell_name, drug) to avoid pseudoreplication!
cd = df.groupby(["cell_name", "organ", "lineage_group", "drug", "moa_fine", "moa_broad", "targets"], as_index=False).agg(
    n_doses=("conc", "size"),
    med_up_stat=("med_up_stat", "median"),
    med_up_lfc=("med_up_lfc", "median"),
    med_dn_lfc=("med_dn_lfc", "median"),
    attr_lfc=("attr_lfc", "median"),
    attr_stat=("attr_stat", "median"),
    cc_lfc=("cc_lfc", "median"),
    isr_lfc=("isr_lfc", "median"),
    ap1_lfc=("ap1_lfc", "median"),
    lfc_HDAC7=("lfc_HDAC7", "median") if "lfc_HDAC7" in df.columns else ("med_up_lfc", "median"),
    lfc_ITGB6=("lfc_ITGB6", "median"),
    lfc_ITGAV=("lfc_ITGAV", "median"),
    lfc_LAMC2=("lfc_LAMC2", "median"),
    lfc_SOX4=("lfc_SOX4", "median"),
    lfc_FOSL1=("lfc_FOSL1", "median"),
    lfc_SERPINE1=("lfc_SERPINE1", "median"),
)
cd.to_csv(os.path.join(RES_DIR, "tahoe100m_cell_drug_collapsed.csv"), index=False)

# 2. Pan-Cell-Line & Visceral-Specific Drug Ranking (Cell-line level Wilcoxon across all 50+ cell lines!)
drug_rows = []
for drug, g in cd.groupby("drug"):
    gv = g[g["lineage_group"] == "Visceral_SimpleEpi"]
    if len(g) < 10:
        continue
    v_all = g["med_up_stat"].dropna().values
    v_vis = gv["med_up_stat"].dropna().values
    a_vis = gv["attr_lfc"].dropna().values
    p_all = float(stats.wilcoxon(v_all).pvalue) if len(v_all) >= 10 else np.nan
    p_vis = float(stats.wilcoxon(v_vis).pvalue) if len(v_vis) >= 10 else np.nan
    p_attr = float(stats.wilcoxon(a_vis).pvalue) if len(a_vis) >= 10 else np.nan
    # Selectivity index: suppress attractor WITHOUT strong cell-cycle arrest or ISR elevation!
    cc_m = float(gv["cc_lfc"].median())
    isr_m = float(gv["isr_lfc"].median())
    up_m = float(np.median(v_vis))
    drug_rows.append({
        "drug": drug, "moa_fine": g["moa_fine"].iloc[0], "moa_broad": g["moa_broad"].iloc[0],
        "n_lines_all": len(g), "n_lines_visceral": len(gv), "n_visceral_organs": int(gv["organ"].nunique()),
        "vis_med_up_stat": up_m, "vis_pct_neg_up": float(100.0 * np.mean(v_vis < 0)), "vis_wilcoxon_p_up": p_vis,
        "vis_med_up_lfc": float(gv["med_up_lfc"].median()), "vis_med_dn_lfc": float(gv["med_dn_lfc"].median()),
        "vis_med_attr_lfc": float(np.median(a_vis)), "vis_pct_neg_attr": float(100.0 * np.mean(a_vis < 0)), "vis_wilcoxon_p_attr": p_attr,
        "vis_med_cc_lfc": cc_m, "vis_med_isr_lfc": isr_m, "vis_med_ap1_lfc": float(gv["ap1_lfc"].median()),
        "all_med_up_stat": float(np.median(v_all)), "all_wilcoxon_p_up": p_all,
        "non_cytotoxic_flag": bool((cc_m > -0.20) and (isr_m < 0.20)),
    })
dr = pd.DataFrame(drug_rows).sort_values("vis_med_up_stat")
# Benjamini-Hochberg FDR
from statsmodels.stats.multitest import multipletests
ok_p = dr["vis_wilcoxon_p_up"].notna()
dr.loc[ok_p, "vis_fdr_up"] = multipletests(dr.loc[ok_p, "vis_wilcoxon_p_up"], method="fdr_bh")[1]
dr.to_csv(os.path.join(RES_DIR, "tahoe100m_379drugs_visceral_master.csv"), index=False)

print("\n=== 2A. TOP 15 OVERALL VISCERAL ATTRACTOR SUPPRESSORS (ACROSS ALL 5 VISCERAL ORGANS) ===")
cols_s = ["drug", "moa_fine", "n_lines_visceral", "n_visceral_organs", "vis_med_up_stat", "vis_pct_neg_up", "vis_fdr_up", "vis_med_attr_lfc", "vis_med_cc_lfc", "vis_med_isr_lfc", "non_cytotoxic_flag"]
print(dr.head(15)[cols_s].to_string(index=False))

print("\n=== 2B. TOP 12 NON-CYTOTOXIC (cc_lfc > -0.20 & isr_lfc < +0.20) VISCERAL SUPPRESSORS ===")
print(dr[dr["non_cytotoxic_flag"]].head(12)[cols_s].to_string(index=False))

print("\n=== 2C. TOP 10 VISCERAL ATTRACTOR INDUCERS ===")
print(dr.tail(10).sort_values("vis_med_up_stat", ascending=False)[cols_s].to_string(index=False))

print("\n=== 2D. ALL HDAC INHIBITORS IN TAHOE-100M (CLASS IIa/PAN vs CLASS I SELECTIVE!) ===")
hdac = dr[dr["moa_fine"].str.contains("HDAC", case=False, na=False) | dr["drug"].str.contains("stat$", case=False, na=False)]
print(hdac[cols_s].to_string(index=False))

# 3. Non-Malignant Human Pancreatic Ductal Epithelial Line hTERT-HPNE check!
print("\n=== 3. NON-MALIGNANT HUMAN EPITHELIAL LINE (hTERT-HPNE) CHECK ===")
hpne = cd[cd["cell_name"].str.contains("HPNE", case=False, na=False)]
print(f"hTERT-HPNE drug profiles: {len(hpne)}")
if len(hpne):
    print("  Top 10 suppressors in non-malignant hTERT-HPNE:")
    print(hpne.sort_values("med_up_stat").head(10)[["drug", "moa_fine", "med_up_stat", "med_up_lfc", "attr_lfc", "cc_lfc", "isr_lfc"]].to_string(index=False))

# 4. Oncogenic Driver Mutation Locking Map (KRAS, TP53, SMARCA4, BRAF, PIK3CA, APC, CTNNB1, STK11, KEAP1)
print("\n=== 4. ONCOGENIC DRIVER MUTATION LOCKING ANALYSIS (TOP SUPPRESSORS: MUT vs WT VISCERAL LINES) ===")
TOP_SUPP = dr.head(10)["drug"].tolist()
vis_cd = cd[cd["lineage_group"] == "Visceral_SimpleEpi"].copy()
drv_rows = []
for gene in ["KRAS", "TP53", "SMARCA4", "BRAF", "PIK3CA", "APC", "CTNNB1", "STK11", "KEAP1", "EGFR", "CDKN2A", "ARID1A"]:
    vis_cd["mut"] = vis_cd["cell_name"].map(lambda c: gene in cell_drivers.get(c, set()))
    n_mut = vis_cd.loc[vis_cd["mut"], "cell_name"].nunique()
    n_wt = vis_cd.loc[~vis_cd["mut"], "cell_name"].nunique()
    if n_mut < 3 or n_wt < 3:
        continue
    # Test across top 10 suppressors pooled per cell line (line-level mean pharmacologic reversibility!)
    sub_top = vis_cd[vis_cd["drug"].isin(TOP_SUPP)].groupby(["cell_name", "mut"], as_index=False)["med_up_stat"].mean()
    m_v = sub_top.loc[sub_top["mut"], "med_up_stat"].values
    w_v = sub_top.loc[~sub_top["mut"], "med_up_stat"].values
    p_top = float(stats.mannwhitneyu(m_v, w_v).pvalue)
    # Also test specifically for Panobinostat, Selinexor, Trametinib, Afatinib
    rec = {"driver": gene, "n_mut_lines": n_mut, "n_wt_lines": n_wt,
           "top10_mut_med": float(np.median(m_v)), "top10_wt_med": float(np.median(w_v)),
           "delta_mut_minus_wt": float(np.median(m_v) - np.median(w_v)), "mwu_p_top10": p_top}
    for sp_drug in ["Panobinostat", "Selinexor", "Trametinib", "Afatinib", "Bortezomib"]:
        sd = vis_cd[vis_cd["drug"].str.strip().str.lower() == sp_drug.lower()]
        mv2 = sd.loc[sd["mut"], "med_up_stat"].dropna().values
        wv2 = sd.loc[~sd["mut"], "med_up_stat"].dropna().values
        rec[f"{sp_drug}_delta"] = float(np.median(mv2) - np.median(wv2)) if (len(mv2) >= 2 and len(wv2) >= 2) else np.nan
        rec[f"{sp_drug}_p"] = float(stats.mannwhitneyu(mv2, wv2).pvalue) if (len(mv2) >= 3 and len(wv2) >= 3) else np.nan
    drv_rows.append(rec)
drv_df = pd.DataFrame(drv_rows).sort_values("mwu_p_top10")
drv_df.to_csv(os.path.join(RES_DIR, "tahoe100m_oncogenic_driver_locking.csv"), index=False)
print(drv_df[["driver", "n_mut_lines", "n_wt_lines", "top10_mut_med", "top10_wt_med", "delta_mut_minus_wt", "mwu_p_top10", "Panobinostat_p", "Trametinib_p", "Afatinib_p"]].to_string(index=False))

# 5. MoA-Class Enrichment across 379 Drugs
print("\n=== 5. MoA-CLASS ENRICHMENT (VISCERAL SUPPRESSOR vs INDUCER CLASSES, n_drugs>=3) ===")
moa_rows = []
for moa, g in dr.groupby("moa_fine"):
    if len(g) < 3 or str(moa).lower() in ("unclear", "unknown", "other"):
        continue
    bg = dr[dr["moa_fine"] != moa]["vis_med_up_stat"].values
    vals = g["vis_med_up_stat"].values
    p = float(stats.mannwhitneyu(vals, bg).pvalue)
    moa_rows.append({"moa_fine": moa, "n_drugs": len(g), "med_up_stat": float(np.median(vals)), "med_cc": float(g["vis_med_cc_lfc"].median()), "med_isr": float(g["vis_med_isr_lfc"].median()), "mwu_p": p, "drugs": ",".join(g["drug"].head(5))})
moa_df = pd.DataFrame(moa_rows).sort_values("med_up_stat")
moa_df.to_csv(os.path.join(RES_DIR, "tahoe100m_moa_class_enrichment.csv"), index=False)
print(moa_df.head(12).to_string(index=False))
