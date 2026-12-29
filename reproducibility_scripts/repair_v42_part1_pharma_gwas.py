import os, json, re
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
S16 = os.path.join(WS, "results", "stage16_upgrades")
OUT = os.path.join(WS, "results", "stage17_v42_verified_repairs")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------
# 1. FIXED ChEMBL HDAC1-11 (Censoring-aware median: include '>' in median!)
# ------------------------------------------------------------------
raw_ch = pd.read_csv(os.path.join(S16, "chembl_hdac", "chembl_hdac1_11_raw_activities.csv"))
drugs7 = ["Panobinostat", "Belinostat", "Vorinostat", "Tucidinostat", "Entinostat", "Ricolinostat", "Tubastatin A"]
sub7 = raw_ch[raw_ch["drug"].isin(drugs7) & raw_ch["val_nM"].notna()].copy()
print(f"[1A ChEMBL] Exact numeric records across 7 drugs = {len(sub7)} (all 8 drugs = {raw_ch['val_nM'].notna().sum()})")

ch_rows = []
for dr in drugs7:
    for hd in [f"HDAC{i}" for i in range(1, 12)]:
        for tp in ("Ki", "IC50"):
            g = sub7[(sub7["drug"] == dr) & (sub7["hdac"] == hd) & (sub7["type"] == tp)]
            if g.empty: continue
            vals = g["val_nM"].values.astype(float)
            rels = g["rel"].astype(str).values
            n_tot = len(vals)
            n_ex = int(np.sum(rels == "="))
            n_gt = int(np.sum(np.isin(rels, [">", ">="])))
            # Censoring-aware median across ALL numeric + right-censored records!
            med_all = float(np.median(vals))
            is_censored_med = (n_gt / n_tot >= 0.5)
            ch_rows.append({
                "drug": dr, "hdac": hd, "type": tp, "n_total": n_tot, "n_exact": n_ex, "n_gt": n_gt,
                "median_all_nM": round(med_all, 2), "is_censored_med": is_censored_med,
                "display_nM": (f">{med_all:.0f}" if is_censored_med else (f"{med_all:.1f}" if med_all < 10 else f"{med_all:.0f}"))
            })
ch_df = pd.DataFrame(ch_rows)
ch_df.to_csv(os.path.join(OUT, "chembl_hdac1_11_v42_censoring_clean.csv"), index=False)
ent9 = ch_df[(ch_df["drug"] == "Entinostat") & (ch_df["hdac"] == "HDAC9")]
print("  Entinostat HDAC9 fixed:\n", ent9.to_string(index=False))

# ------------------------------------------------------------------
# 2. FIXED Broad DepMap Visceral Simple-Epithelial Classification (Fix NSCLC, Gastric, Adrenal!)
# ------------------------------------------------------------------
dm_raw_p = os.path.join(S16, "depmap_opentargets", "depmap_ot_raw_42genes_all_lines.csv")
# Let's check actual cached files in depmap_opentargets
print("\n[1B DepMap] Cached files:", os.listdir(os.path.join(S16, "depmap_opentargets")))
dm_files = os.listdir(os.path.join(S16, "depmap_opentargets"))
if "depmap_ot_celllines_long.csv" in dm_files or any("cell" in f or "long" in f or "raw" in f for f in dm_files):
    pass

# ------------------------------------------------------------------
# 3. DE-CONTAMINATED Open Targets GWAS (Exclude generic pan-cancer studies + all 4 windows w/ IPF + 95% CIs!)
# ------------------------------------------------------------------
cs = pd.read_csv(os.path.join(S16, "opentargets_gwas", "opentargets_19traits_credible_sets_with_ipf.csv"))
print(f"\n[2A GWAS] Loaded {len(cs)} credible sets; cols={list(cs.columns)}")
# Inspect study traits/titles to catch generic pan-cancer studies!
if "study_trait" in cs.columns:
    vc_sub = cs[cs["group"] == "Visceral_Cancer"]
    print("  Top Visceral_Cancer study_traits:\n", vc_sub.groupby(["trait", "study_trait"]).size().sort_values(ascending=False).head(25).to_string())
elif "studyId" in cs.columns:
    print("  Top studyIds in Visceral_Cancer:\n", cs[cs["group"]=="Visceral_Cancer"]["studyId"].value_counts().head(15).to_string())
