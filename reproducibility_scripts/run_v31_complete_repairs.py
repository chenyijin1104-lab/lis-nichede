import os, gzip, json
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

BASE = r".\results"
OUT = os.path.join(BASE, "stage15_v31_repairs")
os.makedirs(OUT, exist_ok=True)

# 1. ENCODE 149-Epi exact values for HNF4A, RXRA, SMARCE1, JUN, FOS, BCL3, FOSL2, DPF2
epi_chip = pd.read_csv(os.path.join(BASE, "stage7_encode_chip", "encode_chip_12k_acc10_epi.csv"))
print("=== 1. ENCODE 149-EPI EXACT KEY TFs ===")
print(epi_chip[epi_chip["tf"].isin(["JUN","MTA1","FOS","BCL3","DPF2","FOSL2","SMARCE1","HNF4A","RXRA","RAD21","NR2F2"])][["tf","OR_UPvREST","q_UPvREST","OR_UPvDN","q_UPvDN"]].sort_values("OR_UPvREST", ascending=False).to_string(index=False))

# 2. Tahoe-100M Strict Visceral Simple-Epithelial Clean Recalculation (60,095 dedup, 31 strict visceral simple-epi lines across 6 organs)
t1 = pd.read_csv(os.path.join(BASE, "stage13_autodl_results", "tahoe_part1_0_512.csv"))
t2 = pd.read_csv(os.path.join(BASE, "stage13_autodl_results", "tahoe_part2_513_1025.csv"))
tall = pd.concat([t1, t2], ignore_index=True).drop_duplicates(subset=["plate", "cell_name", "drug", "conc"]).copy()
tah_c = pd.read_csv(os.path.join(BASE, "stage13_autodl_results", "tahoe100m_cell_drug_collapsed.csv"))
line_org = tah_c[["cell_name", "organ"]].drop_duplicates().set_index("cell_name")["organ"]
tall["organ"] = tall["cell_name"].map(line_org)

EXCLUDE_NON_SIMPLE = {"SHP-77", "SW 1271", "SW 900"}  # Exclude SCLC neuroendocrine & lung squamous
VISCERAL_ORGANS = {"Bowel", "Pancreas", "Liver", "Kidney", "Lung", "Esophagus/Stomach"}  # KATO III & SNU-1 are gastric adeno!
tall["strict_visceral_simple"] = tall["organ"].isin(VISCERAL_ORGANS) & (~tall["cell_name"].isin(EXCLUDE_NON_SIMPLE))

col_cd = tall.groupby(["cell_name", "organ", "strict_visceral_simple", "drug"], as_index=False).agg(
    n_doses=("conc", "nunique"),
    med_up_stat=("med_up_stat", "median"),
    med_up_lfc=("med_up_lfc", "median"),
    med_dn_lfc=("med_dn_lfc", "median"),
    attr_lfc=("attr_lfc", "median"),
    cc_lfc=("cc_lfc", "median"),
    isr_lfc=("isr_lfc", "median"),
    lfc_ITGB6=("lfc_ITGB6", "median"),
    lfc_ITGAV=("lfc_ITGAV", "median"),
    lfc_LAMC2=("lfc_LAMC2", "median"),
    lfc_FOSL1=("lfc_FOSL1", "median"),
    lfc_SOX4=("lfc_SOX4", "median"),
    lfc_SERPINE1=("lfc_SERPINE1", "median"),
)
col_cd.to_csv(os.path.join(OUT, "tahoe100m_v31_clean_cell_drug.csv"), index=False)

vis_cd = col_cd[col_cd["strict_visceral_simple"]]
orig_m = pd.read_csv(os.path.join(BASE, "stage13_autodl_results", "tahoe100m_379drugs_visceral_master.csv"))[["drug", "moa_fine", "moa_broad"]]
rows_d = []
for dr, g in vis_cd.groupby("drug"):
    u = g["med_up_stat"].dropna().values
    a = g["attr_lfc"].dropna().values
    p_u = float(stats.wilcoxon(u).pvalue) if len(u) >= 6 else 1.0
    p_a = float(stats.wilcoxon(a).pvalue) if len(a) >= 6 else 1.0
    rows_d.append({
        "drug": dr, "n_vis_lines": len(u),
        "vis_med_up_stat": float(np.median(u)), "vis_pct_neg_up": float(np.mean(u < 0) * 100), "p_up": p_u,
        "vis_med_up_lfc": float(np.median(g["med_up_lfc"])), "vis_med_dn_lfc": float(np.median(g["med_dn_lfc"])),
        "vis_med_attr_lfc": float(np.median(a)), "vis_pct_neg_attr": float(np.mean(a < 0) * 100), "p_attr": p_a,
        "vis_med_cc_lfc": float(np.median(g["cc_lfc"])), "vis_med_isr_lfc": float(np.median(g["isr_lfc"])),
        "acute_cc_isr_neutral": bool((np.median(g["cc_lfc"]) > -0.20) and (np.median(g["isr_lfc"]) < 0.35)),
    })
df_vm = pd.DataFrame(rows_d).merge(orig_m, on="drug", how="left")
df_vm["fdr_up"] = multipletests(df_vm["p_up"], method="fdr_bh")[1]
df_vm["fdr_attr"] = multipletests(df_vm["p_attr"], method="fdr_bh")[1]
df_vm.to_csv(os.path.join(OUT, "tahoe100m_v31_clean_379drugs_visceral.csv"), index=False)

print(f"\n=== 2. CLEAN TAHOE-100M (dedup={len(tall)}, strict_vis={vis_cd['cell_name'].nunique()} lines across {vis_cd['organ'].nunique()} organs) ===")
show_d = ["Panobinostat", "Belinostat", "Bortezomib", "Selinexor", "Cobimetinib", "Trametinib (DMSO_TF solvate)", "Dexamethasone", "Clobetasol propionate", "GSK1059615", "Tucidinostat", "Rapamycin"]
print(df_vm[df_vm["drug"].isin(show_d)].sort_values("vis_med_up_stat")[["drug","n_vis_lines","vis_med_up_stat","vis_pct_neg_up","fdr_up","vis_med_up_lfc","vis_med_dn_lfc","vis_med_attr_lfc","p_attr","vis_med_cc_lfc","vis_med_isr_lfc"]].to_string(index=False))

piv_s = vis_cd.pivot_table(index="cell_name", columns="drug", values="med_up_stat", aggfunc="median")
for d1 in ["Panobinostat", "Belinostat"]:
    pr = piv_s[[d1, "Tucidinostat"]].dropna()
    diff = pr[d1] - pr["Tucidinostat"]
    print(f"STRICT VIS PAIRED {d1} vs Tucidinostat: n={len(diff)}, neg={(diff<0).sum()}/{len(diff)}, med_diff={diff.median():.4f}, p={stats.wilcoxon(diff).pvalue:.3e}")

# Clean deduplicated MoA enrichment (deduplicate Trametinib salt/solvate & compute BH-FDR!)
df_vm["base_api"] = df_vm["drug"].str.replace(r"\s*\(.*?\)", "", regex=True).str.replace(r"\s+(hydrochloride|citrate|mesylate|maleate|sodium|propionate|phosphate|sulfate)$", "", regex=True, case=False).str.strip()
df_api = df_vm.sort_values("vis_med_up_stat").drop_duplicates(subset=["base_api"])
moa_rows = []
for m, g in df_api[df_api["moa_fine"].notna() & (~df_api["moa_fine"].isin(["unclear", "unknown"]))].groupby("moa_fine"):
    if len(g) >= 3:
        oth = df_api[df_api["moa_fine"] != m]["vis_med_up_stat"].values
        p = float(stats.mannwhitneyu(g["vis_med_up_stat"].values, oth).pvalue)
        moa_rows.append({"moa_fine": m, "n_apis": len(g), "med_up_stat": float(g["vis_med_up_stat"].median()), "mwu_p": p})
df_moa = pd.DataFrame(moa_rows).sort_values("mwu_p")
df_moa["fdr"] = multipletests(df_moa["mwu_p"], method="fdr_bh")[1]
df_moa.to_csv(os.path.join(OUT, "tahoe100m_v31_clean_moa_dedup.csv"), index=False)
print("\nCLEAN DEDUP API MoA ENRICHMENT TOP 6:")
print(df_moa.head(6).to_string(index=False))

# Exact Dose-Response (0.05, 0.5, 5.0 uM)
dr_sub = tall[(tall["strict_visceral_simple"]) & (tall["drug"].isin(["Panobinostat", "Belinostat", "Tucidinostat"]))]
dr_tab = dr_sub.groupby(["drug", "conc"], as_index=False).agg(
    n_lines=("cell_name", "nunique"), med_up_stat=("med_up_stat", "median"),
    med_up_lfc=("med_up_lfc", "median"), med_dn_lfc=("med_dn_lfc", "median"),
    med_attr_lfc=("attr_lfc", "median"), med_cc=("cc_lfc", "median"), med_isr=("isr_lfc", "median")
)
dr_tab.to_csv(os.path.join(OUT, "tahoe100m_v31_hdac_dose_response.csv"), index=False)
print("\n=== TAHOE HDAC DOSE-RESPONSE (0.05, 0.5, 5.0 uM) ===")
print(dr_tab.to_string(index=False))

# 3. Clean 4-Line Perturb-seq WITHOUT the "NT" regex bug!
pq_p = r"./data_raw\stage12_perturbseq\all_delta.parquet"
u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()
pq = pd.read_parquet(pq_p)
# Filter ONLY true non-targeting controls (NOT real genes containing substring 'NT'!)
is_nt = pq["gene"].astype(str).str.lower().str.startswith("non-targeting") | pq["gene"].astype(str).isin(["NT", "CTRL", "control"])
pq_clean = pq[~is_nt].copy()
print(f"\n=== 3. CLEAN 4-LINE PERTURB-SEQ (NO 'NT' REGEX BUG): total_rows={len(pq_clean)}, by_line={pq_clean.groupby('cell_line')['gene'].nunique().to_dict()} ===")
gene_cols = [c for c in pq_clean.columns if c not in ("gem_group", "gene", "cell_line")]
up_c = [g for g in u4_up if g in gene_cols]; dn_c = [g for g in u4_dn if g in gene_cols]
print(f"Detected UP={len(up_c)}/{len(u4_up)}, DN={len(dn_c)}/{len(u4_dn)}")
# Collapse replicates per (cell_line, gene) by mean, compute raw attr_shift = mean(UP) - mean(DN), z-score within line
grp_ps = pq_clean.groupby(["cell_line", "gene"])[up_c + dn_c].mean()
grp_ps["up_mean"] = grp_ps[up_c].mean(axis=1)
grp_ps["dn_mean"] = grp_ps[dn_c].mean(axis=1)
grp_ps["attr_raw"] = grp_ps["up_mean"] - grp_ps["dn_mean"]
grp_ps = grp_ps.reset_index()
grp_ps["attr_z"] = grp_ps.groupby("cell_line")["attr_raw"].transform(lambda s: (s - s.mean()) / s.std())
piv_ps = grp_ps.pivot(index="gene", columns="cell_line", values="attr_z")
shared_hr = piv_ps[["hepg2", "rpe1"]].dropna()
r_hr, p_hr = stats.spearmanr(shared_hr["hepg2"], shared_hr["rpe1"])
n_br = int(((shared_hr["hepg2"] > 1.0) & (shared_hr["rpe1"] > 1.0)).sum())
n_sp = int(((shared_hr["hepg2"] < -1.0) & (shared_hr["rpe1"] < -1.0)).sum())
print(f"CLEAN HepG2 ∩ RPE1: n={len(shared_hr)}, Spearman rho={r_hr:+.4f} (p={p_hr:.3f}), brakes(Z>+1)={n_br}, suppressors(Z<-1)={n_sp}")
for kg in ["CHMP6", "UBAP1", "ELOB", "WDR5", "HDAC3", "HDAC7", "XPO1", "PSMD14", "PSMC1", "YTHDC1", "CCT2", "CCT6A", "SRP68", "INTS1"]:
    if kg in piv_ps.index:
        print(f"  {kg:8s}: { {k: round(float(v), 2) if np.isfinite(v) else None for k, v in piv_ps.loc[kg].items()} }")
piv_ps.reset_index().to_csv(os.path.join(OUT, "perturbseq_v31_clean_4line_zscores.csv"), index=False)

# 4. Exact GSE32537 IPF (119) vs STRICT HEALTHY CONTROLS (50) ONLY!
print("\n=== 4. GSE32537 STRICT HEALTHY CONTROLS (n=50) vs IPF (n=119) ===")
lm = pd.read_csv(os.path.join(BASE, "stage6_clinical", "lung_gse32537_n217_scores.csv"))
print("GSE32537 exact group counts:", lm["group"].value_counts().to_dict() if "group" in lm.columns else lm.iloc[:, :3].head(2))
# Parse GPL6244 and series matrix cleanly
g32_mat = r"./data_raw\stage6_clinical\GSE32537_series_matrix.txt.gz"
gpl_p = r"./data_raw\stage6_clinical\GPL6244-11306.txt"
if not os.path.exists(gpl_p):
    import glob
    cands = glob.glob(r"./data_raw\**\*6244*", recursive=True)
    gpl_p = cands[0] if cands else ""
if os.path.exists(gpl_p) and os.path.exists(g32_mat):
    p2g = {}
    op = gzip.open if gpl_p.endswith(".gz") else open
    with op(gpl_p, "rt", errors="ignore") as f:
        for l in f:
            if l.startswith("#") or l.startswith("ID\t"): continue
            parts = l.rstrip("\n").split("\t")
            if len(parts) > 9:
                pid = parts[0].strip()
                ga = parts[9]
                for g in ["XPO1", "HDAC2", "HDAC9", "HDAC7", "WDR5", "CHMP6", "SRF", "ITGB6"]:
                    if f" // {g} // " in ga:
                        p2g.setdefault(g, []).append(pid)
    need_pids = {p for ps in p2g.values() for p in ps}
    expr_r = {}
    with gzip.open(g32_mat, "rt", errors="ignore") as f:
        in_tab = False; cols = []
        for l in f:
            if l.startswith("!series_matrix_table_begin"): in_tab = True; continue
            if l.startswith("!series_matrix_table_end"): break
            if in_tab:
                if not cols: cols = [x.strip('"') for x in l.strip().split("\t")[1:]]; continue
                tab = l.find("\t"); pid = l[:tab].strip('"')
                if pid in need_pids: expr_r[pid] = np.fromstring(l[tab+1:], sep="\t", dtype=np.float64)
    edf = pd.DataFrame.from_dict(expr_r, orient="index", columns=cols)
    id_col = lm.columns[0]
    lm_idx = lm.set_index(id_col)
    grp_col = [c for c in lm.columns if "group" in c.lower() or "diag" in c.lower() or "status" in c.lower()][0]
    ipf_ids = lm_idx[lm_idx[grp_col].astype(str).str.contains("IPF", case=False, na=False)].index.intersection(cols)
    ctrl_ids = lm_idx[lm_idx[grp_col].astype(str).str.contains("Control|Normal|Unaff|Ctrl", case=False, na=False)].index.intersection(cols)
    print(f"Strict IPF={len(ipf_ids)}, Strict Healthy Ctrl={len(ctrl_ids)} (excluded other ILD={len(lm_idx)-len(ipf_ids)-len(ctrl_ids)})")
    g32_rows = []
    for g, pids in p2g.items():
        pids_ok = [p for p in pids if p in edf.index]
        if not pids_ok: continue
        gv = edf.loc[pids_ok].mean(axis=0)
        iv, cv = gv.loc[ipf_ids].values, gv.loc[ctrl_ids].values
        psd = np.sqrt(((len(iv)-1)*np.var(iv, ddof=1) + (len(cv)-1)*np.var(cv, ddof=1)) / (len(iv)+len(cv)-2))
        d = (np.mean(iv) - np.mean(cv)) / psd
        p = stats.mannwhitneyu(iv, cv).pvalue
        g32_rows.append({"gene": g, "n_IPF": len(iv), "n_HealthyCtrl": len(cv), "delta_med": float(np.median(iv)-np.median(cv)), "cohens_d": float(d), "mwu_p": float(p)})
    df32 = pd.DataFrame(g32_rows)
    df32.to_csv(os.path.join(OUT, "gse32537_v31_strict_ipf_vs_healthy50.csv"), index=False)
    print(df32.to_string(index=False))

# 5. Exact 3CA Union vs Max Single-MP + IL32 check + LIS-NicheDE BH-FDR q-values!
print("\n=== 5. 3CA UNION, IL32 CHECK, LIS-NICHEDE BH-FDR ===")
mp3 = pd.read_csv(os.path.join(BASE, "stage12_perturbseq_pilot", "gavish_3ca_41mp_orthogonality.csv"))
union_3ca = set()
for gs in mp3["genes"].dropna():
    for g in str(gs).replace(";", ",").split(","):
        if g.strip(): union_3ca.add(g.strip())
print(f"3CA 108-MP union overlap with 58-UP: {len(union_3ca & set(u4_up))}/58 ({len(union_3ca & set(u4_up))/58*100:.1f}%), unique_not_in_any_3CA={58 - len(union_3ca & set(u4_up))}")
print("IL32 in 58-UP?", "IL32" in u4_up, "| IL32 in 80-UP?", "IL32" in pd.read_csv(os.path.join(BASE, "pan_organ_maladaptive_states_lfc.csv"), index_col=0).index)

lis = pd.read_csv(os.path.join(BASE, "stage13_lis_nichede_benchmark", "lis_nichede_2organ_subcellular_benchmark.csv"))
kd_t = lis[(lis["organ"]=="Kidney_CosMx_HK2844") & (lis["method"]=="M3_LIS_NicheDE") & (lis["gene_class"]=="Epithelial_Target")].copy()
kd_t["bh_fdr_18"] = multipletests(kd_t["wilcoxon_p"], method="fdr_bh")[1]
print("Kidney Disease M3_LIS_NicheDE targets with BH-FDR across 18 genes:")
print(kd_t[kd_t["wilcoxon_p"] < 0.05][["gene","n_units","delta_med","frac_pos","wilcoxon_p","bh_fdr_18","epi_to_fibro_ratio"]].to_string(index=False))
# Also check M3 pre-gate stromal positive fraction (raw spillover before epi/fibro >= 1.0 gate!)
kd_s_m2 = lis[(lis["organ"]=="Kidney_CosMx_HK2844") & (lis["method"]=="M2_NormalEpi_NoIso") & (lis["gene_class"]=="Stromal_Spillover_NegCtrl")]
kd_s_m3 = lis[(lis["organ"]=="Kidney_CosMx_HK2844") & (lis["method"]=="M3_LIS_NicheDE") & (lis["gene_class"]=="Stromal_Spillover_NegCtrl")]
print(f"Kidney Disease stromal neg ctrl frac_pos range in M3 (pre-gate raw): {kd_s_m3['frac_pos'].min()*100:.1f}% to {kd_s_m3['frac_pos'].max()*100:.1f}%, gated_out={kd_s_m3['spillover_gated'].sum()}/{len(kd_s_m3)}")

# 6. Check exact Kang 2024 137-slide visceral vs non-visceral breakdown!
vis137 = pd.read_csv(os.path.join(BASE, "stage13_kang2024_30cancers", "kang2024_137slides_pancan_spatial_summary.csv"))
vis_c = {"RCC", "OV", "CRC", "LUAD_LUSC", "PAAD", "HCC"}
v_s = vis137[vis137["cancer"].isin(vis_c)]["rho_c2l_epiSpot_attr_fib"].dropna()
nv_s = vis137[~vis137["cancer"].isin(vis_c)]["rho_c2l_epiSpot_attr_fib"].dropna()
print(f"137 Visium breakdown: Visceral n={len(v_s)} ({(v_s>0).sum()}/{len(v_s)}={(v_s>0).mean()*100:.1f}% pos, med={v_s.median():+.4f}, p={stats.wilcoxon(v_s).pvalue:.2e}) | Non-visceral n={len(nv_s)} ({(nv_s>0).sum()}/{len(nv_s)}={(nv_s>0).mean()*100:.1f}% pos, med={nv_s.median():+.4f}, p={stats.wilcoxon(nv_s).pvalue:.2e})")
