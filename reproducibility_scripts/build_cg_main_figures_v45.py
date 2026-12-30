import os, subprocess, sys

WS = r"."
SCR = os.path.join(WS, "scripts")
OUT_FIG = os.path.join(WS, "figures_cell_genomics")
BUILD_TMP = os.path.join(WS, "results", "stage21_cell_genomics_v45", "_fig_builders")
os.makedirs(OUT_FIG, exist_ok=True)
os.makedirs(BUILD_TMP, exist_ok=True)

def patch_and_run(src_name, dst_name, out_stem, replacements):
    code = open(os.path.join(SCR, src_name), encoding="utf-8").read()
    # Redirect FIG_DIR to figures_cell_genomics
    for old_dir in [
        r'FIG_DIR = r".\figures_v3"',
        r'FIG_DIR = r".\figures_v4"',
        r'FIG_DIR = os.path.join(WS, "figures_v4")',
    ]:
        if old_dir in code:
            code = code.replace(old_dir, f'FIG_DIR = r"{OUT_FIG}"')
    for old, new in replacements:
        assert old in code, f"[{src_name}] Target not found:\n{old}"
        code = code.replace(old, new)
    # Replace final save stem
    lines = code.rstrip().splitlines()
    assert "save_clean_600dpi(" in lines[-1], f"Unexpected last line in {src_name}: {lines[-1]}"
    lines[-1] = f'save_clean_600dpi(fig, "{out_stem}")'
    code = "\n".join(lines) + "\n"
    p_out = os.path.join(BUILD_TMP, dst_name)
    open(p_out, "w", encoding="utf-8").write(code)
    subprocess.run([sys.executable, p_out], check=True)

# 1. Figure 1: Uppercase A-D
patch_and_run("generate_figure1_v3.py", "_cg_fig1.py", "Figure1_PanOrgan_Attractor_v45", [
    ('"a  Cross-organ parenchymal convergence & lineage boundaries"', '"A  Cross-organ parenchymal convergence & lineage boundaries"'),
    ('"b  Germ-layer convergence (endoderm liver vs. mesoderm kidney)"', '"B  Germ-layer convergence (endoderm liver vs. mesoderm kidney)"'),
    ('"c  Orthogonality to 108 3CA pan-cancer meta-programs"', '"C  Orthogonality to 108 3CA pan-cancer meta-programs"'),
    ('"d  Out-of-sample replication & HDAC1–11 isoform uniqueness"', '"D  Out-of-sample replication & HDAC1–11 isoform profile"'),
])

# 2. Figure 2: Uppercase A-D, fix 2A delta wording, nudge 2B display cap label + strict visceral note, add blind-26 to 2C
patch_and_run("generate_figure2_v4.py", "_cg_fig2.py", "Figure2_Chromatin_ChIP_AG2_v45", [
    ('r"PI vs NI $\\Delta$ pres: +0.043 vs +0.016"', 'r"PI-NI $\\Delta$pres (UP vs DN): +0.043 vs +0.016"'),
    ('"a  Three-organ hg38 chromatin persistence in colon organoids"', '"A  Liver-kidney hg38 enhancer accessibility in colon organoids"'),
    ('axB.text(3.75, 16.3, r"display cap ($q \\leq 10^{-16}$)"', 'axB.text(3.75, 16.75, r"display cap ($q \\leq 10^{-16}$)"'),
    ('"3rd-organ Lung A549 ChIP (34 TFs):\\n#1 JUN 16.0 | #2 JUND 9.4 | #3 CREB1 9.2\\n#4 ZBTB33 8.5 | #5 FOSL2 7.6 | #6 ATF3 6.9"',
     '"Lung A549 ChIP (34 TFs): #1 JUN 16.0 | #2 JUND 9.4\\n#3 CREB1 9.2 | #4 ZBTB33 8.5 | #5 FOSL2 7.6 | #6 ATF3 6.9\\nStrict visceral-only ChIP (113 TFs): #1 JUN OR = 16.0"'),
    ('"b  Epithelial physical TF occupancy across 12,303 enhancers"', '"B  Epithelial physical TF occupancy across 12,303 enhancers"'),
    ('r"Liver MASH $\\rho=+0.545$ ($p=5.81\\times 10^{-4}$)"', 'r"Liver MASH $\\rho=+0.545$ (blind-26 $\\rho=+0.345, p=0.084$)"'),
    ('"c  AlphaGenome 2 calibration across 36 experimental enhancers"', '"C  AlphaGenome 2 calibration across 36 experimental enhancers"'),
    ('"d  In-silico AlphaGenome 2 AP-1 motif ablation across germ layers"', '"D  In-silico AlphaGenome 2 AP-1 motif ablation across germ layers"'),
])

# 3. Figure 3: Uppercase A-D, KOs -> knockdowns, italicize 3B x-axis gene symbols, clarify 3D dose-median
patch_and_run("generate_figure3_v4.py", "_cg_fig3.py", "Figure3_Perturb_Tahoe_HDAC_v45", [
    ('"HepG2 CRISPRi attractor Z-score (n=1,045 shared KOs)"', '"HepG2 CRISPRi attractor Z-score (n=1,045 shared knockdowns)"'),
    ('"a  Conserved genetic brakes & suppressors (4-line Perturb-seq)"', '"A  Conserved genetic brakes & suppressors (4-line Perturb-seq)"'),
    ('feat_lbls = ["UP (drop\\ntop1)", "HDAC7", "ITGAV", "ANXA5", "TPM1", "JUN\\n(AP-1)", "DDIT3\\n(ISR)", "DN\\nmetab."]',
     'feat_lbls = ["UP (drop\\ntop1)", "$\\it{HDAC7}$", "$\\it{ITGAV}$", "$\\it{ANXA5}$", "$\\it{TPM1}$", "$\\it{JUN}$\\n(AP-1)", "$\\it{DDIT3}$\\n(ISR)", "DN\\nmetab."]'),
    ('"b  Gene-level CRISPRi effects & non-epithelial sign reversal"', '"B  Gene-level CRISPRi effects & non-epithelial sign reversal"'),
    ('"c  Tahoe-100M 379-drug screen (31 strict visceral simple-epi lines)"', '"C  Tahoe-100M 379-drug screen (31 strict visceral simple-epi lines)"'),
    ('"30/30 (100%) paired strict visceral lines:\\n"', '"30/30 paired strict visceral lines (3-dose median; ≥500 nM 30/30):\\n"'),
    ('"Tucidinostat\\n(Class-I HDACi)"', '"Tucidinostat\\n(Benzamide HDACi)"'),
    ('"Tucidinostat\\n(Class-I only)"', '"Tucidinostat\\n(Benzamide HDACi)"'),
    ('"d  Opposing HDAC-subtype bifurcation & hallmark gene reversal"', '"D  Opposing HDAC-subtype 58-UP bifurcation & core-gene reversal"'),
])

# 4. Figure 4: Uppercase A-F, slightly larger inset font + disjoint holdout note
patch_and_run("generate_figure4_v4.py", "_cg_fig4.py", "Figure4_Spatial_LISNicheDE_4Organ_v45", [
    ('"a  Human lung Xenium (35 patients)"', '"A  Human lung Xenium (35 patients)"'),
    ('"b  Isolated lung AT2 Niche-DE (N=31 patients)"', '"B  Isolated lung AT2 Niche-DE (N=31 patients)"'),
    ('LIS gate: 0/17 Neg FP | 4/7 panel (F1=0.73) / 4/6 active (F1=0.80)',
     'LIS-Gate: 0/17 Neg FP (disjoint 2-fold: 0/19 & 1/19) | F1=0.73 / 0.80'),
    ('fontsize=4.8, bbox=dict(boxstyle="round,pad=0.20", fc="#F0F8FF"', 'fontsize=5.1, bbox=dict(boxstyle="round,pad=0.20", fc="#F0F8FF"'),
    ('"c  Non-circular nucleus benchmark (18 biopsies)"', '"C  Physical nucleus & LIS-Gate benchmark (18 biopsies)"'),
    ('fontsize=4.9, bbox=dict(boxstyle="round,pad=0.20", fc="#FFFDF7"', 'fontsize=5.2, bbox=dict(boxstyle="round,pad=0.20", fc="#FFFDF7"'),
    ('"d  17-donor kidney DKD CosMx (all vs isolated PT)"', '"D  17-donor kidney DKD CosMx (all vs isolated PT)"'),
    ('fontsize=4.7, bbox=dict(boxstyle="round,pad=0.20", fc="#FFFDF7"', 'fontsize=5.0, bbox=dict(boxstyle="round,pad=0.20", fc="#FFFDF7"'),
    ('"e  4-slide liver MASLD CosMx (pure hepatocytes)"', '"E  4-slide liver MASLD CosMx (pure hepatocytes)"'),
    ('"f  137 pan-cancer Visium slides (n≥4 shown)"', '"F  137 pan-cancer Visium slides (n≥4 shown)"'),
])

# 5. Figure 5: Uppercase A-D + COPD negative-control specificity gem in 5C!
patch_and_run("generate_figure5_v3.py", "_cg_fig5.py", "Figure5_Clinical_4Organ_Validation_v45", [
    ('"a  Liver MASH staging & HDAC7-unique clinical progression"', '"A  Liver MASH staging & detected HDAC1–9 isoform profile"'),
    ('"b  Kidney CKD biopsy progression & opposing switch/brake validation"', '"B  Kidney CKD biopsy progression & switch/brake correlations"'),
    ('r"LGRC GSE47460 (n=582): ILD AUC=0.737 ($p=1.2\\times 10^{-10}$), DLCO $\\rho=-0.274$"',
     'r"LGRC GPL14550: ILD AUC=0.737 (DLCO $\\rho=-0.274$) vs COPD null AUC=0.494"'),
    ('"c  Lung IPF multicenter mortality & XPO1 validation"', '"C  Lung IPF BAL mortality, LGRC COPD control & XPO1 validation"'),
    ('N=49 unique patients (91 biopsies) | Paired NR p=0.0035 | GSE73661 (n=67 W0 UC): non-healer AUC=0.696"',
     'N=49 individuals (43 pts, 6 ctrl; 91 biopsies) | Paired NR p=0.0035 | GSE73661 (67 W0 UC vs 11 ctrl): UC AUC=1.000; non-healer 0.696"'),
    ('"d  Colon IBD anti-TNF resistance & paired reversal (GSE16879)"', '"D  Colon IBD anti-TNF resistance & paired reversal (GSE16879)"'),
])

# 6. Figure 6: Uppercase A-D, fix 6A negative dot gap, fix 6B bottom negative label crossing x=0, add 6C TME-adjusted note, fix >=med -> ≥med
patch_and_run("generate_figure6_v4.py", "_cg_fig6.py", "Figure6_SingleCell_PanCancer_Survival_v45", [
    ('axA.text(es + (0.12 if es >= 0 else -0.12), idx, lbl_s,', 'axA.text(es + (0.14 if es >= 0 else -0.19), idx, lbl_s,'),
    ('"a  Single-cell pan-cancer validation (904 patients, 2.42M cells)"', '"A  Single-cell pan-cancer validation (904 patients, 2.42M cells)"'),
    ('"b  Non-circular HDAC7 coupling & 6 independent GEO scRNA atlases"', '"B  Non-circular HDAC7 coupling & 6 independent GEO scRNA atlases"'),
    ('axB2.text(max(r["plot_es"], 0) + 0.12, idx, lbl_g, va="center", fontsize=5.3)',
     'axB2.text(r["plot_es"] + 0.15 if r["plot_es"] >= 0 else 0.18, idx, lbl_g, va="center", ha="left", fontsize=5.2, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85) if r["plot_es"] < 0 else None)'),
    ('axB2.set_xlim(-1.2, 8.6)', 'axB2.set_xlim(-1.35, 9.1)'),
    ('r"$p=2.62\\times 10^{-4}$ | $I^2$=61.6%"', 'r"$p=2.62\\times 10^{-4}$ ($I^2$=61.6%; +TME/MKI67: PAAD & LUAD p<0.01)"'),
    ('axC.invert_yaxis(); axC.set_xlim(0.65, 3.85)', 'axC.invert_yaxis(); axC.set_xlim(0.65, 4.55)'),
    ('"c  TCGA stage-stratified survival meta-analysis (N=2,506)"', '"C  TCGA stage-stratified survival meta-analysis (N=2,506)"'),
    ('f"{code} High (>=med, n={len(hi)}, p={plr:.1e})"', 'f"{code} High (≥med, n={len(hi)}, p={plr:.1e})"'),
    ('"d  Prespecified median-split survival (KIRC & PAAD)"', '"D  Prespecified median-split survival (KIRC & PAAD)"'),
])
print("ALL 6 MAIN CELL GENOMICS FIGURES (UPPERCASE A-F) GENERATED SUCCESSFULLY!")
