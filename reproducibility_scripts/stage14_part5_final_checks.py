"""Stage 14 Part 5: Final 10-second wet-lab SWI/SNF KO + Stiffness + Kidney TIF/GFR + Lung IPF N=217 + Non-circular HDAC7 checks."""
import gzip
import os
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
RES = os.path.join(WS, "results")
OUT = os.path.join(RES, "stage14_hdac7_wdr5_escrt_deepdive")
GENES = ["HDAC7", "HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC9", "WDR5", "CHMP6", "UBAP1", "XPO1", "SRF", "FOSL1", "ITGB6", "ITGAV", "LAMC2"]

print("=== 1. WET-LAB SWI/SNF KO (GSE301318) EXACT LOG2FC (KO vs PARENTAL) ===")
swi_dir = r"./data_raw\nature_expansion_s7_10\crown_jewels"
swi_out = []
for fn, ko_pref, par_pref in [
    ("GSE301318_SMARCA4_KO.csv.gz", "SMARCA4_KO", "RPE1_PAR"),
    ("GSE301318_ARID1A_KO.csv.gz", "A", "PAR_UT"),
    ("GSE301318_ARID2_SMARCD2_KO.csv.gz", "ARID2_KO", "RPE1_PAR"),
]:
    d = pd.read_csv(os.path.join(swi_dir, fn))
    d["G"] = d["Gene"].astype(str).str.upper()
    ko_cols = [c for c in d.columns if c.startswith(ko_pref) and c != "Gene" and np.issubdtype(d[c].dtype, np.number)]
    par_cols = [c for c in d.columns if par_pref in c and np.issubdtype(d[c].dtype, np.number)]
    if not par_cols:
        par_cols = [c for c in d.columns if "PAR" in c.upper() or "WT" in c.upper() or "CTRL" in c.upper()]
    if not ko_cols or not par_cols:
        print(f"  {fn}: cols={list(d.columns)}")
        continue
    # Normalize library size (CPM)
    num_all = ko_cols + par_cols
    libs = d[num_all].sum(axis=0).replace(0, np.nan)
    sub = d[d["G"].isin(GENES)].set_index("G")[num_all]
    cpm = sub.div(libs, axis=1) * 1e6
    for g in GENES:
        if g not in cpm.index:
            continue
        kv = cpm.loc[g, ko_cols].values.astype(float)
        pv = cpm.loc[g, par_cols].values.astype(float)
        lfc = float(np.log2((kv.mean() + 1.0) / (pv.mean() + 1.0)))
        lv_k, lv_p = np.log2(kv + 1.0), np.log2(pv + 1.0)
        sh_ok = (len(lv_k) >= 3 and len(lv_p) >= 3 and stats.shapiro(lv_k)[1] > 0.05 and stats.shapiro(lv_p)[1] > 0.05)
        _, pval = stats.ttest_ind(lv_k, lv_p, equal_var=False) if sh_ok else stats.mannwhitneyu(lv_k, lv_p, alternative="two-sided")
        swi_out.append({"ko": fn.replace("GSE301318_", "").replace(".csv.gz", ""), "gene": g, "par_cpm": pv.mean(), "ko_cpm": kv.mean(), "log2FC": lfc, "p": pval})
swi_df = pd.DataFrame(swi_out)
swi_df.to_csv(os.path.join(OUT, "layer3_swisnf_ko_exact_lfc.csv"), index=False)
print(swi_df.pivot(index="gene", columns="ko", values=["log2FC", "p"]).round(4).to_string())

print("\n=== 2. WET-LAB MECHANICAL STIFFNESS (GSE243763: 50 kPa vs 1 kPa) ===")
st = pd.read_csv(r"./data_raw\nature_expansion_s7_10\perturb\GSE243763_SuppTable2_RNA.csv.gz")
st["G"] = st["Gene Name"].astype(str).str.upper()
sub_st = st[st["G"].isin(GENES)][["G", "1kPa", "50kPa", "P value", "FDR"]].copy()
sub_st["delta_50_vs_1kPa"] = sub_st["50kPa"] - sub_st["1kPa"]
sub_st = sub_st.sort_values("delta_50_vs_1kPa", ascending=False)
sub_st.to_csv(os.path.join(OUT, "layer3_stiffness_50vs1kPa_hdac_switches.csv"), index=False)
print(sub_st.round(4).to_string(index=False))

print("\n=== 3. KIDNEY CKD GSE137570 (N=24) CLINICAL ENDPOINTS: TIF (FIBROSIS) & GFR (RENAL FUNCTION) ===")
kc = pd.read_excel(r"./data_raw\stage6_clinical\GSE137570_counts.xlsx")
k_meta = pd.read_csv(os.path.join(RES, "stage6_clinical", "kidney_gse137570_c1_n24_scores.csv"))
gcol = kc.columns[0]
num_c = [c for c in kc.columns[1:] if np.issubdtype(kc[c].dtype, np.number)]
libs = kc[num_c].sum(axis=0).replace(0, np.nan)
sub_k = kc[kc[gcol].astype(str).str.upper().isin(GENES)].copy()
sub_k[gcol] = sub_k[gcol].astype(str).str.upper()
sub_k = np.log1p(sub_k.set_index(gcol)[num_c].div(libs, axis=1) * 1e6).T
id_c = k_meta.columns[0]
km = k_meta.set_index(id_c).join(sub_k, how="inner")
k_rows = []
for g in ["HDAC7", "HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC9", "WDR5", "CHMP6", "XPO1", "SRF", "ITGB6"]:
    if g not in km.columns:
        continue
    r_tif, p_tif = stats.spearmanr(km[g], km["TIF"], nan_policy="omit")
    r_gfr, p_gfr = stats.spearmanr(km[g], km["GFR"], nan_policy="omit")
    k_rows.append({"gene": g, "n": len(km), "rho_TIF_fibrosis": r_tif, "p_TIF": p_tif, "rho_eGFR": r_gfr, "p_eGFR": p_gfr})
kdf = pd.DataFrame(k_rows)
kdf.to_csv(os.path.join(OUT, "layer4_kidney_ckd_tif_gfr_hdac.csv"), index=False)
print(kdf.round(4).to_string(index=False))

print("\n=== 4. LUNG IPF GSE32537 (N=217: IPF vs CTRL + FVC/DLCO) HDAC7 vs HDAC1/2/3 ===")
# Parse GPL6244 probe->gene map + GSE32537_series_matrix.txt.gz cleanly
annot_p = r"./data_raw\stage6_clinical\GPL6244_annot.txt"
mat_p = r"./data_raw\stage6_clinical\GSE32537_series_matrix.txt.gz"
lung_m = pd.read_csv(os.path.join(RES, "stage6_clinical", "lung_gse32537_n217_scores.csv"))
print("  Lung GSE32537 meta cols:", list(lung_m.columns))
probe_map = {}
with open(annot_p, "r", encoding="utf-8", errors="ignore") as f:
    hdr = None
    for line in f:
        if line.startswith("#") or not line.strip():
            continue
        parts = line.rstrip("\n").split("\t")
        if hdr is None:
            hdr = parts
            continue
        if len(parts) < 2:
            continue
        pid = parts[0].strip()
        # Look for exact gene symbol in gene_assignment or gene_symbol col
        txt = " ".join(parts[1:])
        for g in GENES:
            if f" // {g} // " in txt or (len(parts) > 1 and parts[1].strip().upper() == g):
                probe_map[pid] = g
                break
print(f"  Mapped {len(probe_map)} GPL6244 probes across {len(set(probe_map.values()))} genes")
if probe_map:
    gsms = []
    expr_rows = {}
    with gzip.open(mat_p, "rt", encoding="utf-8", errors="ignore") as f:
        in_tab = False
        for line in f:
            if line.startswith("!series_matrix_table_begin"):
                in_tab = True
                gsms = [x.strip('"') for x in f.readline().strip().split("\t")[1:]]
                continue
            if not in_tab or line.startswith("!series_matrix_table_end"):
                continue
            parts = line.rstrip("\n").split("\t")
            pid = parts[0].strip('"')
            if pid in probe_map:
                g = probe_map[pid]
                vals = np.array([float(x) if x not in ("", "null", "NA") else np.nan for x in parts[1:]], dtype=float)
                expr_rows.setdefault(g, []).append(vals)
    edf = pd.DataFrame({g: np.nanmean(v, axis=0) for g, v in expr_rows.items()}, index=gsms)
    id_l = [c for c in lung_m.columns if "gsm" in c.lower() or "sample" in c.lower() or "unnamed" in c.lower()][0]
    lm = lung_m.set_index(id_l).join(edf, how="inner")
    grp_c = [c for c in lm.columns if "group" in c.lower() or "diag" in c.lower() or "ipf" in c.lower() or "status" in c.lower()][0]
    print(f"  Matched {len(lm)} Lung biopsies (group col={grp_c}: {lm[grp_c].value_counts().to_dict()})")
    ipf_m = lm[grp_c].astype(str).str.contains("IPF|UIP|Fib|1", case=False)
    ctrl_m = ~ipf_m
    l_rows = []
    for g in ["HDAC7", "HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC9", "WDR5", "CHMP6", "XPO1", "SRF", "ITGB6"]:
        if g not in lm.columns:
            continue
        iv = lm.loc[ipf_m, g].dropna()
        cv = lm.loc[ctrl_m, g].dropna()
        p = stats.mannwhitneyu(iv, cv).pvalue
        d_val = (iv.mean() - cv.mean()) / np.sqrt(((len(iv)-1)*iv.var() + (len(cv)-1)*cv.var()) / (len(iv)+len(cv)-2))
        l_rows.append({"gene": g, "n_IPF": len(iv), "n_Ctrl": len(cv), "delta_IPF_Ctrl": iv.median() - cv.median(), "cohens_d": d_val, "mwu_p": p})
    ldf_out = pd.DataFrame(l_rows)
    ldf_out.to_csv(os.path.join(OUT, "layer4_lung_ipf_n217_hdac_clinical.csv"), index=False)
    print(ldf_out.round(4).to_string(index=False))

print("\n=== 5. NON-CIRCULARITY CHECK: HDAC7 vs 57-UP (EXCLUDING HDAC7) IN KANG 2024 VISCERAL MALIGNANT DONORS ===")
kang = pd.read_csv(os.path.join(RES, "stage13_kang2024_30cancers", "kang2024_104cohorts_donor_pseudobulk.csv"))
vm = kang[(kang["state_arm"] == "Malignant_CNVpos_Epi") & (kang["cancer_type"].isin(["CHOL", "PAAD", "CRC", "RCC", "LC", "STAD", "OV"]))].copy()
# Exact algebraic removal of HDAC7 from 58-UP mean: up_57 = (58*up_score - expr_HDAC7)/57
vm["up_57_no_hdac7"] = (vm["n_up"] * vm["up_score"] - vm["expr_HDAC7"]) / (vm["n_up"] - 1)
vm["attr_no_hdac7"] = vm["up_57_no_hdac7"] - vm["dn_score"].fillna(0.0)
ok = vm[["expr_HDAC7", "up_57_no_hdac7", "attr_no_hdac7"]].dropna()
r1, p1 = stats.spearmanr(ok["expr_HDAC7"], ok["up_57_no_hdac7"])
r2, p2 = stats.spearmanr(ok["expr_HDAC7"], ok["attr_no_hdac7"])
print(f"  Kang 2024 Visceral Malignant (n={len(ok)} donors): HDAC7 vs 57-UP(no HDAC7) rho={r1:+.4f} (p={p1:.3e}) | HDAC7 vs Attr(no HDAC7) rho={r2:+.4f} (p={p2:.3e})")
