import os, glob, gzip
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

BASE = r".\results"
OUT = os.path.join(BASE, "stage15_v31_repairs")
os.makedirs(OUT, exist_ok=True)
u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()

# 3. Clean 4-Line Perturb-seq WITHOUT the "NT" regex bug!
pqs = glob.glob(r"./data_raw\**\*all_delta*.parquet", recursive=True)
print("FOUND all_delta:", pqs)
if pqs:
    pq = pd.read_parquet(pqs[0])
    is_nt = pq["gene"].astype(str).str.lower().str.startswith("non-targeting") | pq["gene"].astype(str).isin(["NT", "CTRL", "control"])
    pq_clean = pq[~is_nt].copy()
    print(f"=== 3. CLEAN 4-LINE PERTURB-SEQ: rows={len(pq_clean)}, unique_by_line={pq_clean.groupby('cell_line')['gene'].nunique().to_dict()}, sum_unique={sum(pq_clean.groupby('cell_line')['gene'].nunique().values)} ===")
    gene_cols = [c for c in pq_clean.columns if c not in ("gem_group", "gene", "cell_line")]
    up_c = [g for g in u4_up if g in gene_cols]; dn_c = [g for g in u4_dn if g in gene_cols]
    grp = pq_clean.groupby(["cell_line", "gene"])[up_c + dn_c].mean()
    grp["up_mean"] = grp[up_c].mean(axis=1); grp["dn_mean"] = grp[dn_c].mean(axis=1)
    grp["attr_raw"] = grp["up_mean"] - grp["dn_mean"]
    grp = grp.reset_index()
    grp["attr_z"] = grp.groupby("cell_line")["attr_raw"].transform(lambda s: (s - s.mean()) / s.std())
    piv_ps = grp.pivot(index="gene", columns="cell_line", values="attr_z")
    shr = piv_ps[["hepg2", "rpe1"]].dropna()
    r_hr, p_hr = stats.spearmanr(shr["hepg2"], shr["rpe1"])
    n_br = int(((shr["hepg2"] > 1.0) & (shr["rpe1"] > 1.0)).sum())
    n_sp = int(((shr["hepg2"] < -1.0) & (shr["rpe1"] < -1.0)).sum())
    print(f"CLEAN HepG2 ∩ RPE1: n={len(shr)}, rho={r_hr:+.4f} (p={p_hr:.3f}), brakes(Z>+1)={n_br}, suppressors(Z<-1)={n_sp}")
    for kg in ["CHMP6", "UBAP1", "ELOB", "WDR5", "HDAC3", "HDAC7", "XPO1", "PSMD14", "PSMC1", "YTHDC1", "CCT2", "CCT6A", "SRP68", "INTS1", "INTS8"]:
        if kg in piv_ps.index:
            print(f"  {kg:8s}: { {k: round(float(v), 2) if np.isfinite(v) else None for k, v in piv_ps.loc[kg].items()} }")
    piv_ps.reset_index().to_csv(os.path.join(OUT, "perturbseq_v31_clean_4line_zscores.csv"), index=False)

# 4. Exact GSE32537 IPF (119) vs STRICT HEALTHY CONTROLS (50) ONLY!
print("\n=== 4. GSE32537 STRICT HEALTHY CONTROLS (n=50) vs IPF (n=119) ===")
lm = pd.read_csv(os.path.join(BASE, "stage6_clinical", "lung_gse32537_n217_scores.csv"))
print("lm cols:", lm.columns.tolist(), "head:", lm.iloc[:2, :4].to_dict(orient="records"))
g32_mat = r"./data_raw\stage6_clinical\GSE32537_series_matrix.txt.gz"
gpl_cands = glob.glob(r"./data_raw\**\*6244*", recursive=True)
print("GPL6244 cands:", gpl_cands)
if gpl_cands and os.path.exists(g32_mat):
    p2g = {}
    op = gzip.open if gpl_cands[0].endswith(".gz") else open
    with op(gpl_cands[0], "rt", errors="ignore") as f:
        for l in f:
            if l.startswith("#") or l.startswith("ID\t"): continue
            parts = l.rstrip("\n").split("\t")
            if len(parts) > 9:
                pid, ga = parts[0].strip(), parts[9]
                for g in ["XPO1", "HDAC2", "HDAC9", "HDAC7", "WDR5", "CHMP6", "SRF", "ITGB6"]:
                    if f" // {g} // " in ga: p2g.setdefault(g, []).append(pid)
    need_pids = {p for ps in p2g.values() for p in ps}
    expr_r = {}
    with gzip.open(g32_mat, "rt", errors="ignore") as f:
        in_tab, cols = False, []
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
    grp_col = [c for c in lm.columns if any(k in c.lower() for k in ("group","diag","status","is_ipf"))][0]
    print("Group value counts:", lm_idx[grp_col].value_counts().to_dict())
    ipf_ids = lm_idx[lm_idx[grp_col].astype(str).str.contains("IPF|UIP", case=False, na=False)].index.intersection(cols)
    ctrl_ids = lm_idx[lm_idx[grp_col].astype(str).str.contains("Control|Normal|Unaff|Ctrl", case=False, na=False)].index.intersection(cols)
    print(f"Strict IPF={len(ipf_ids)}, Strict Healthy Ctrl={len(ctrl_ids)}")
    g32_rows = []
    for g, pids in p2g.items():
        pids_ok = [p for p in pids if p in edf.index]
        if not pids_ok: continue
        gv = edf.loc[pids_ok].mean(axis=0)
        iv, cv = gv.loc[ipf_ids].values, gv.loc[ctrl_ids].values
        psd = np.sqrt(((len(iv)-1)*np.var(iv, ddof=1) + (len(cv)-1)*np.var(cv, ddof=1)) / (len(iv)+len(cv)-2))
        g32_rows.append({"gene": g, "n_IPF": len(iv), "n_HealthyCtrl": len(cv), "delta_med": float(np.median(iv)-np.median(cv)), "cohens_d": float((np.mean(iv)-np.mean(cv))/psd), "mwu_p": float(stats.mannwhitneyu(iv, cv).pvalue)})
    df32 = pd.DataFrame(g32_rows)
    df32.to_csv(os.path.join(OUT, "gse32537_v31_strict_ipf_vs_healthy50.csv"), index=False)
    print(df32.to_string(index=False))

# 5. 3CA Union, IL32 check, LIS-NicheDE BH-FDR & pre-gate raw spillover, 137 Visium visceral vs non-visceral, SMARCA4 MWU check
print("\n=== 5. 3CA UNION, IL32, LIS-NICHEDE BH-FDR, 137 VISIUM, XENIUM EXACT CELLS ===")
mp3 = pd.read_csv(os.path.join(BASE, "stage12_perturbseq_pilot", "gavish_3ca_41mp_orthogonality.csv"))
union_3ca = {g.strip() for gs in mp3["genes"].dropna() for g in str(gs).replace(";", ",").split(",") if g.strip()}
print(f"3CA 108-MP union overlap with 58-UP: {len(union_3ca & set(u4_up))}/58 ({len(union_3ca & set(u4_up))/58*100:.1f}%), absent_from_all_108={58 - len(union_3ca & set(u4_up))}")
print("IL32 in 58-UP?", "IL32" in u4_up)

lis = pd.read_csv(os.path.join(BASE, "stage13_lis_nichede_benchmark", "lis_nichede_2organ_subcellular_benchmark.csv"))
kd_t = lis[(lis["organ"]=="Kidney_CosMx_HK2844") & (lis["method"]=="M3_LIS_NicheDE") & (lis["gene_class"]=="Epithelial_Target")].copy()
kd_t["bh_fdr_18"] = multipletests(kd_t["wilcoxon_p"], method="fdr_bh")[1]
print("Kidney Disease M3_LIS_NicheDE targets with BH-FDR (18 genes):")
print(kd_t[kd_t["wilcoxon_p"] < 0.05][["gene","n_units","delta_med","frac_pos","wilcoxon_p","bh_fdr_18","epi_to_fibro_ratio"]].to_string(index=False))
kd_s_m3 = lis[(lis["organ"]=="Kidney_CosMx_HK2844") & (lis["method"]=="M3_LIS_NicheDE") & (lis["gene_class"]=="Stromal_Spillover_NegCtrl")]
print(f"Kidney Disease stromal neg ctrl frac_pos range in M3 (pre-gate raw): {kd_s_m3['frac_pos'].min()*100:.1f}% to {kd_s_m3['frac_pos'].max()*100:.1f}%, gated_out={kd_s_m3['spillover_gated'].sum()}/{len(kd_s_m3)}")

vis137 = pd.read_csv(os.path.join(BASE, "stage13_kang2024_30cancers", "kang2024_137slides_pancan_spatial_summary.csv"))
vis_c = {"RCC", "OV", "CRC", "LUAD_LUSC", "PAAD", "HCC"}
v_s = vis137[vis137["cancer"].isin(vis_c)]["rho_c2l_epiSpot_attr_fib"].dropna()
nv_s = vis137[~vis137["cancer"].isin(vis_c)]["rho_c2l_epiSpot_attr_fib"].dropna()
print(f"137 Visium breakdown: Visceral n={len(v_s)} ({(v_s>0).sum()}/{len(v_s)}={(v_s>0).mean()*100:.1f}% pos, med={v_s.median():+.4f}, p={stats.wilcoxon(v_s).pvalue:.2e}) | Non-visceral n={len(nv_s)} ({(nv_s>0).sum()}/{len(nv_s)}={(nv_s>0).mean()*100:.1f}% pos, med={nv_s.median():+.4f}, p={stats.wilcoxon(nv_s).pvalue:.2e})")

xp = pd.read_csv(os.path.join(BASE, "stage8_xenium_45lungs", "xenium_35patients_micron_contact.csv"))
print("Xenium 35 patients total n_cells:", int(xp["n_cells"].sum()))
mal = pd.read_csv(os.path.join(BASE, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
print("Kidney_aPT HNF4A exact log2FC:", round(float(mal.loc["HNF4A", "Kidney_aPT"]), 3))
