import os, subprocess, sys

WS = r"."
SCR = os.path.join(WS, "scripts")
OUT_FIG = os.path.join(WS, "figures_cell_genomics")
BUILD_TMP = os.path.join(WS, "results", "stage21_cell_genomics_v45", "_fig_builders")
os.makedirs(OUT_FIG, exist_ok=True)
os.makedirs(BUILD_TMP, exist_ok=True)

def patch_and_run_multi(src_name, dst_name, replacements):
    code = open(os.path.join(SCR, src_name), encoding="utf-8").read()
    for old_dir in [
        r'FIG_DIR = r".\figures_v4"',
        r'FIG_DIR = os.path.join(WS, "figures_v4")',
    ]:
        if old_dir in code:
            code = code.replace(old_dir, f'FIG_DIR = r"{OUT_FIG}"')
    for old, new in replacements:
        assert old in code, f"[{src_name}] Target not found:\n{old}"
        code = code.replace(old, new)
    p_out = os.path.join(BUILD_TMP, dst_name)
    open(p_out, "w", encoding="utf-8").write(code)
    subprocess.run([sys.executable, p_out], check=True)

# Sequential Order S1-S7 matching first Main-Text citation:
# S1 = GWAS & AG2 19 LD-pruned (rel. Fig 2)
# S2 = ChEMBL / DepMap / HCT 116 dTAG (rel. Fig 3)
# S3 = Tahoe MoA / Drivers / HPNE (rel. Fig 3)
# S4 = CellGemma & HDAC Dose-Response (rel. Fig 3)
# S5 = Third-Party 5-Tool Spatial Benchmark (rel. Fig 4)
# S6 = Archival Kidney CosMx Gene Audit (rel. Fig 4)
# S7 = Kang 2024 Pan-Cancer Paired & Switches (rel. Fig 6)

# 1. NEW Figure S1 (formerly S6): Fix n=18 -> n=19 legend, clean title
patch_and_run_multi("generate_supp_fig6_v4.py", "_cg_s1_gwas.py", [
    ('"a  De-contaminated GWAS (baseline-acc. CMH)"', '"A  De-contaminated GWAS (baseline-acc. CMH)"'),
    ('"4 hits, p_cc=0.043 (q=0.60)"', '"4 hits, CMH p=0.043 (q=0.60)"'),
    ('"6 hits, p_cc=0.063 (ctrl)"', '"6 hits, CMH p=0.063 (ctrl)"'),
    ('"b  De-contaminated single-trait contrast (all 5 CA)"', '"B  De-contaminated ±50 kb per-trait contrast (0/19 FDR)"'),
    ('label="Healthy Norm vs HPT (n=18)"', 'label="Healthy Norm vs HPT (n=19)"'),
    ('label="Injured C6 vs aPT (n=18)"', 'label="Injured C6 vs aPT (n=19)"'),
    ('Non-SORT1 Expr_L2G all ≤ 0.036', 'All 19 pruned loci pred. |Δexpr| ≤ 0.035'),
    ('"c  AG2 LD-pruned loci (constitutive coupling)"', '"C  AG2 LD-pruned loci (constitutive coupling)"'),
    ('"Supplementary_Figure6_Human_GWAS_and_AG2_Real_SNPs"', '"Figure_S1_Human_GWAS_and_AG2_Real_SNPs_v45"'),
])

# 2. NEW Figure S2 (formerly S5): ChEMBL, DepMap, HCT 116 dTAG
patch_and_run_multi("generate_supp_fig5_v4.py", "_cg_s2_chembl.py", [
    ('ki = sub[sub["type"] == "Ki"]\n        row = ki.iloc[0] if len(ki) else sub.iloc[0]',
     'ki = sub[sub["type"] == "Ki"]; ic = sub[sub["type"] == "IC50"]\n        row = ki.iloc[0] if (len(ki) and (int(ki["n_total"].iloc[0]) >= 3 or len(ic) == 0)) else ic.iloc[0]'),
    ('cbar.set_label("pKi/pIC50 (823 dedup biochem nM; \'>\' censored)", fontsize=5.6)',
     'cbar.set_label("pKi/pIC50 (823 dedup biochem nM; Ki if n≥3 else IC50)", fontsize=5.6)'),
    ('"a  ChEMBL HDAC1-11 biochem potency (823 dedup assays)"', '"A  ChEMBL HDAC1–11 biochem potency (823 dedup assays)"'),
    ('dx = -0.012 if r_v < 0 else 0.012', 'dx = -0.026 if r_v < 0 else 0.022'),
    ('axB.set_xlim(-0.42, 0.45)', 'axB.set_xlim(-0.46, 0.48)'),
    ('fontsize=4.8, bbox=dict(boxstyle="round,pad=0.20"', 'fontsize=5.2, bbox=dict(boxstyle="round,pad=0.20"'),
    ('"b  DepMap strict visceral dependency (n=378 lines)"', '"B  DepMap strict visceral dependency (n=378 lines)"'),
    ('"MTA2 (NuRD)\\n6h dTAG"', '"MTA2 (NuRD;\\nMTA1/3-KO)"'),
    ('fontsize=4.7, bbox=dict(boxstyle="round,pad=0.20"', 'fontsize=5.1, bbox=dict(boxstyle="round,pad=0.20"'),
    ('"c  HCT 116 Class I complex kinetics (n=3)"', '"C  HCT 116 Class I complex kinetics (n=3)"'),
    ('"Supplementary_Figure5_ChEMBL_DepMap_GEO_HDAC_Validation"', '"Figure_S2_ChEMBL_DepMap_dTAG_Validation_v45"'),
])

# 3. NEW Figures S3, S4, S6, S7 (formerly S1, S2, S3, S4): strict20 MoA, strict31 drivers
patch_and_run_multi("generate_supp_figs_1_to_4_v4.py", "_cg_s3_s4_s6_s7.py", [
    ('os.path.join(BASE, "stage15_v31_repairs", "tahoe100m_v31_clean_moa_dedup.csv")',
     'os.path.join(BASE, "stage21_cell_genomics_v45", "tahoe100m_v45_clean_moa_dedup_strict20.csv")'),
    ('os.path.join(BASE, "stage15_v31_repairs", "tahoe100m_v31_clean_379drugs_visceral.csv")',
     'os.path.join(BASE, "stage21_cell_genomics_v45", "tahoe100m_v45_clean_379drugs_visceral.csv")'),
    ('os.path.join(BASE, "stage13_autodl_results", "tahoe100m_oncogenic_driver_locking.csv")',
     'os.path.join(BASE, "stage21_cell_genomics_v45", "tahoe100m_v45_drivers_strict31.csv")'),
    ('small_n = int(r["n_apis"]) <= 3\n    clr = "#D55E00" if (not small_n and r["mwu_p"] < 0.05) else "#777777"',
     'small_n = int(r["n_apis"]) <= 3; pv_m = float(r["mwu_p"]) if not small_n else 1.0; qv_m = float(r["fdr"]) if not small_n else 1.0\n    clr = "#D55E00" if (not small_n and pv_m < 0.05) else "#777777"'),
    ('lbl_p = "n≤3 desc." if small_n else f"p={r[\'mwu_p\']:.3f}\\n(q={r[\'fdr\']:.2f})"\n    ax1a.text(0.42, idx, lbl_p, va="center", ha="left", fontsize=5.1, color="#8B0000" if (not small_n and r["mwu_p"] < 0.05) else "#444444")',
     'lbl_p = "n≤3 desc." if small_n else f"p={pv_m:.3f}\\n(q={qv_m:.2f})"\n    ax1a.text(1.18, idx, lbl_p, va="center", ha="left", fontsize=5.1, color="#8B0000" if (not small_n and pv_m < 0.05) else "#444444")'),
    ('ax1a.invert_yaxis(); ax1a.set_xlim(-3.9, 1.35)', 'ax1a.invert_yaxis(); ax1a.set_xlim(-3.95, 2.55)'),
    ('"a  Deduplicated MoA enrichment (Tahoe-100M)"', '"A  Deduplicated MoA enrichment (Tahoe-100M, 20 powered)"'),
    ('"b  Mutation-agnostic reversibility (all p >= 0.11)"', '"B  Mutation-agnostic reversibility (31 lines, all p ≥ 0.13)"'),
    ('"c  Non-malignant hTERT-HPNE top suppressors"', '"C  Non-malignant hTERT-HPNE top suppressors"'),
    ('"Supplementary_Figure1_Tahoe_MoA_Drivers_HPNE"', '"Figure_S3_Tahoe_MoA_Drivers_HPNE_v45"'),
    ('"a  CellGemma 8B genetic KD & sign inversions"', '"A  CellGemma (e4b) genetic KD & sign inversions"'),
    ('ax2b.set_title("b  CellGemma 8B drug audit (OOD/isoform limits)", loc="left", fontweight="bold", pad=6)',
     'ax2b.scatter([], [], s=22, c="#0072B2", label="Predicted suppressor (Z < -2)"); ax2b.scatter([], [], s=22, c="#777777", label="Neutral (-2 ≤ Z ≤ +0.5)"); ax2b.scatter([], [], s=22, c="#D55E00", label="Predicted inducer (Z > +0.5)"); ax2b.legend(loc="upper right", fontsize=4.9, frameon=True)\nax2b.set_title("B  CellGemma (e4b) drug audit (OOD/isoform limits)", loc="left", fontweight="bold", pad=6)'),
    ('"50 nM split (Pano -0.92, Belin -0.45 vs Tucid):\\nDiverges on class IIb/IV (HDAC6/8/11) &\\nSin3A vs CoREST/NuRD Class I kinetics"',
     '"50 nM: Pano 26/31, Beli 28/31 (<0) vs Tucid 24/30 (>0)\\n≥500 nM: 30/30 paired divergence (p=1.86e-9)\\nMulti-isoform Class I/IIb/IV vs CoREST/NuRD"'),
    ('ax2c.set_ylim(-6.5, 2.8)', 'ax2c.set_ylim(-8.95, 3.15)'),
    ('"c  HDACi dose-response (50 nM scaffold split)"', '"C  HDACi dose-response across 50 nM–5 μM"'),
    ('"Supplementary_Figure2_CellGemma_and_HDAC_DoseResponse"', '"Figure_S4_CellGemma_and_HDAC_DoseResponse_v45"'),
    ('"COL1A1": (-28, 8), "DCN": (-18, -11), "LUM": (5, 7), "VIM": (5, -10)',
     '"COL1A1": (-38, 13), "DCN": (-24, -12), "LUM": (9, 9), "VIM": (6, -12)'),
    ('"a  Kidney CosMx Disease (HK2844): Naive vs. LIS-NicheDE"', '"A  Kidney CosMx Disease (HK2844): Naive vs. LIS-NicheDE"'),
    ('r"$\\log_2$(Epithelial / Fibroblast mean expression ratio) [Gate = 0]"',
     'r"$\\log_2$(Epithelial / Fibroblast mean ratio) [Gate: $\\log_2 > 0$ (linear $> 1.0$)]"'),
    ('"b  Empirical compartment-specificity spillover gate"', '"B  Empirical compartment-specificity spillover gate"'),
    ('"Supplementary_Figure3_LISNicheDE_Gene_Audit"', '"Figure_S6_LISNicheDE_Gene_Audit_v45"'),
    ('"a  Within-patient paired normal vs. CNV+ malignant epithelium"', '"A  Within-patient paired normal vs. CNV+ malignant epithelium"'),
    ('v, pv = mat4[r_i, c_i], pmat4[r_i, c_i]', 'v, pv = (0.0 if abs(mat4[r_i, c_i]) < 0.005 else mat4[r_i, c_i]), pmat4[r_i, c_i]'),
    ('ax4b.set_xticklabels(["HDAC7", "XPO1", "WDR5", "ESCRT"], fontsize=7.0, fontstyle="italic", fontweight="bold")',
     'ax4b.set_xticklabels(["$\\it{HDAC7}$", "$\\it{XPO1}$", "$\\it{WDR5}$", "ESCRT"], fontsize=7.0, fontweight="bold")'),
    ('"b  Switch & brake expression across 11 single-cell cancer types"', '"B  Switch & brake expression across 11 single-cell cancer types"'),
    ('"Supplementary_Figure4_Kang2024_Paired_and_Switches"', '"Figure_S7_Kang2024_Paired_and_Switches_v45"'),
])

# 4. NEW Figure S5 (formerly S7): Third-party 5-tool spatial benchmark (both disjoint splits + 17.2 s disk)
patch_and_run_multi("generate_supp_fig7_v44.py", "_cg_s5_bench.py", [
    ('os.path.join(S19, "v44_master_thirdparty_benchmark_18biopsies.csv")',
     'os.path.join(WS, "results", "stage21_cell_genomics_v45", "v45_master_thirdparty_benchmark_18biopsies.csv")'),
    ('"15-um Spatial-Lag OLS"', '"15-μm Spatial-Lag OLS"'),
    ('"a  Identical-coordinate third-party benchmark (n = 18 biopsies, 313,693 QC cells)"',
     '"A  Identical-coordinate third-party benchmark (n = 18 biopsies, 313,693 QC cells)"'),
    ('"SpatialLag\\n15 um"', '"SpatialLag\\n15 μm"'),
    ('"b  Gene-level spillover vs. target retention across tools"', '"B  Gene-level spillover vs. target retention across tools"'),
    ('"Xenium 8-window radius grid (10,40)-(30,100) um:\\n0/17 Neg FP in 8/8 windows; F1=0.800 plateau (15,60)-(25,80) um"',
     '"Xenium 8-window radius grid (10,40)–(30,100) μm:\\n0/17 Neg FP in 8/8 windows; disjoint 2-fold holdout: 0/19 & 1/19 FP"'),
    ('"c  Parameter sensitivity: Xenium gate/radii (top) & 17-donor CosMx buffers (bottom)"',
     '"C  Parameter sensitivity: Xenium gate/radii (top) & 17-donor CosMx buffers (bottom)"'),
    ('axC2.set_ylim(0, 128)', 'axC2.set_ylim(0, 148)'),
    ('axC2_r.set_ylim(0, 3.45)', 'axC2_r.set_ylim(0, 3.85)'),
    ('y_lbl_offsets = [(0, 6.0), (0, 21.0), (0, 8.0), (0.18, 12.0), (0, 8.0), (0, 8.0)]\nfor xi, (_, r) in enumerate(cos_df.iterrows()):\n    dx_o, dy_o = y_lbl_offsets[xi]\n    axC2.text(xi + dx_o, r["med_pt_retained_pct"] + dy_o, f"n={int(r[\'n_donors\'])}, {int(r[\'targets_q_lt_005\'])} q<.05",\n              ha="center", va="bottom", fontsize=5.0, color="#222222")',
     'for xi, (_, r) in enumerate(cos_df.iterrows()):\n    y_top = max(float(r["med_pt_retained_pct"]), float(-np.log10(r["TPM1_q"])) / 3.85 * 148.0)\n    y_pos_t = min(y_top + (18.0 if xi in (1, 2, 4, 5) else 11.0), 135.0)\n    dx_o = -0.22 if xi == 2 else (0.25 if xi == 3 else (-0.28 if xi == 5 else 0.0))\n    axC2.text(xi + dx_o, y_pos_t, f"n={int(r[\'n_donors\'])}, {int(r[\'targets_q_lt_005\'])} q<.05",\n              ha="center", va="bottom", fontsize=4.8, color="#111111",\n              bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))'),
    ('axC2.text(3.08, 108, "Default\\n(30,20) um"', 'axC2.text(3.08, 126, "Default\\n(30,20) μm"'),
    ('"CosMx lateral-isolation buffer (lesion, immune) um (GSE325587, 17 donors)"',
     '"CosMx lateral-isolation buffer (lesion, immune) μm (GSE325587, 17 donors)"'),
    ('"15-um Spatial-Lag OLS (CPU)"', '"15-μm Spatial-Lag OLS (CPU)"'),
    ('"Total 0.131 s | 3.5 MB"', '"In-RAM 0.131 s [3.5 MB heap]; 17.2 s end-to-end"'),
    ('"Quality-filtered transcripts per biopsy (millions, qv >= 20, log scale)"',
     '"Quality-filtered transcripts per biopsy (millions, qv ≥ 20, log scale)"'),
    ('"Speedup vs. LIS-NicheDE (0.131 s total):\\nProseg v3.2.0: 46,288x  |  ovrlpy v0.2.1: 11,447x\\nResolVI (GPU): 8,987x   |  scAR (GPU): 6,827x"',
     '"Post-aggregation in-RAM LIS-Gate: 0.131 s (end-to-end from Parquet: 17.2 s, 754 MB RSS)\\nEnd-to-end 3D/GPU runtimes: Proseg 6,064 s | ovrlpy 1,499 s | ResolVI 1,177 s | scAR 894 s"'),
    ('"d  Per-biopsy runtime & peak memory scaling (18 biopsies)"', '"D  Per-biopsy runtime & memory scaling (18 biopsies)"'),
    ('"Supplementary_Figure7_ThirdParty_Spatial_Benchmark"', '"Figure_S5_ThirdParty_Spatial_Benchmark_v45"'),
])
print("ALL 7 SEQUENTIAL SUPPLEMENTAL CELL GENOMICS FIGURES (S1-S7, UPPERCASE A-D) GENERATED!")
