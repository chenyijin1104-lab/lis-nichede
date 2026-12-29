import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image
from scipy import stats

BASE = r".\results"
V42 = os.path.join(BASE, "stage17_v42_verified_repairs")
FIG_DIR = r".\figures_v4"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 5.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
})

def det_jitter(n, spread=0.14):
    if n <= 1: return np.zeros(n)
    return (((np.arange(n) * 7) % 13) - 6.0) / 6.0 * spread

def save_clean_600dpi(fig, name):
    png_p = os.path.join(FIG_DIR, f"{name}.png")
    pdf_p = os.path.join(FIG_DIR, f"{name}.pdf")
    fig.savefig(png_p, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_p, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    Image.open(png_p).save(png_p, format="PNG", dpi=(600, 600))
    print(f"SAVED clean 600-DPI: {png_p} ({os.path.getsize(png_p)/1e6:.2f} MB)", flush=True)

xen_p = pd.read_csv(os.path.join(BASE, "stage8_xenium_45lungs", "xenium_35patients_micron_contact.csv"))
xen_n = pd.read_csv(os.path.join(BASE, "stage11_repair_audit", "xenium_strict_lateral_isolated_AT2_niche_de.csv"))
nuc_b = pd.read_csv(os.path.join(V42, "gse286184_v42_18dedup_canonical_benchmark.csv"))
dkd_l = pd.read_csv(os.path.join(V42, "gse325587_v42_17donor_unisolated_vs_isolated.csv"))
dkd_d = pd.read_csv(os.path.join(V42, "gse325587_v42_donor_deltas_long.csv"))
liv_s = pd.read_csv(os.path.join(V42, "gse312698_v42_purehep_4slides.csv"))
vis137 = pd.read_csv(os.path.join(BASE, "stage13_kang2024_30cancers", "kang2024_137slides_pancan_spatial_summary.csv"))

fig = plt.figure(figsize=(16.4, 9.9))
gs = GridSpec(2, 3, figure=fig, wspace=0.36, hspace=0.44)

# Panel a: 35-Patient Lung Xenium Pathology (clearly distinguishing N=35 pathology from N=25 matched distance!)
axA = fig.add_subplot(gs[0, 0])
is_ctrl = xen_p["disease"].astype(str).str.contains("Control", case=False, na=False)
axA.scatter(xen_p.loc[is_ctrl, "percent_pathology"], xen_p.loc[is_ctrl, "Epi_mean_Attr6"], s=32, c="#0072B2", edgecolors="#111111", lw=0.5, label="Control (n=9)")
axA.scatter(xen_p.loc[~is_ctrl, "percent_pathology"], xen_p.loc[~is_ctrl, "Epi_mean_Attr6"], s=32, c="#D55E00", edgecolors="#111111", lw=0.5, label="IPF/ILD (n=26)")
m_fit = np.polyfit(xen_p["percent_pathology"], xen_p["Epi_mean_Attr6"], 1)
xs = np.linspace(xen_p["percent_pathology"].min(), xen_p["percent_pathology"].max(), 50)
axA.plot(xs, np.polyval(m_fit, xs), color="#333333", lw=1.0, ls="--")
axA.text(0.04, 0.96, "N = 35 patients (1.63M QC cells)\n" + r"$\rho = +0.704$, $p = 2.44 \times 10^{-6}$" + "\nPaired dist (N=25): 27.2 vs 48.5 μm\n" + r"($p = 5.96 \times 10^{-8}$; ≤30 μm 1.98$\times$)",
         transform=axA.transAxes, va="top", fontsize=5.4, bbox=dict(boxstyle="round,pad=0.22", fc="#FFFDF7", ec="#BBBBBB", lw=0.6))
axA.set_xlabel("Lung fibrosis pathology (%)"); axA.set_ylabel("Epithelial Attr6 expression")
axA.legend(loc="lower right", frameon=True, fontsize=5.7)
axA.set_title("a  Human lung Xenium (35 patients)", loc="left", fontweight="bold", pad=8)

# Panel b: Lateral-isolated AT2 Niche-DE (N=31 patients)
axB = fig.add_subplot(gs[0, 1])
genes_b = ["SOX4", "ITGAV", "GDF15", "ITGB6", "MMP7", "KRT17"]
for i, g in enumerate(genes_b):
    d = (xen_n[f"{g}_near"] - xen_n[f"{g}_far"]).dropna().values
    pv = stats.wilcoxon(d, alternative="two-sided").pvalue if np.sum(np.abs(d) > 1e-12) >= 6 else 1.0
    clr = "#D55E00" if pv < 0.05 else "#888888"
    axB.boxplot([d], positions=[i], widths=0.44, patch_artist=True, showfliers=False,
                medianprops=dict(color="#111111", lw=1.1), boxprops=dict(facecolor=clr, alpha=0.35, lw=0.8),
                whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
    axB.scatter(i + det_jitter(len(d), 0.13), d, s=9, c=clr, alpha=0.8, edgecolors="none")
    ptxt = f"{pv:.1e}" if pv < 0.01 else f"{pv:.2f}"
    axB.text(i, max(np.max(d), 0.14) + 0.04, ptxt, ha="center", va="bottom", fontsize=5.5,
             fontweight="bold" if pv < 0.05 else "normal", color="#8B0000" if pv < 0.05 else "#555555")
axB.axhline(0, color="#222222", lw=0.8, ls=":"); axB.axvline(3.5, color="#555555", lw=0.8, ls="--")
axB.set_ylim(-0.36, 1.02); axB.set_xticks(range(6)); axB.set_xticklabels(genes_b, fontsize=6.8, fontstyle="italic", fontweight="bold")
axB.set_ylabel("Paired Δ in isolated AT2 (≤30 vs >100 μm)")
axB.set_title("b  Isolated lung AT2 Niche-DE (N=31 patients)", loc="left", fontweight="bold", pad=8)

# Panel c: NON-CIRCULAR 18-Dedup-Biopsy Kidney Xenium Canonical Benchmark (Zero bare bars -> Cleveland lollipops!)
axC = fig.add_subplot(gs[0, 2])
m_order = ["Raw_FullCell", "Trimmed_le2um", "NucleusOnly_Unfiltered", "NucleusOnly_plus_LISGate", "LIS_NicheDE_MatrixOnly"]
m_lbls = ["Raw\nFull", "Trim\n≤2μm", "Nuc\nOnly", "Nuc+\nLIS", "LIS\nMatrix"]
sub_b = nuc_b.set_index("method").loc[m_order]
x_m = np.arange(5)
fprs = sub_b["ECM_FPR_pct"].values
f1s = sub_b["F1"].values * 100.0
axC.vlines(x_m - 0.15, 0, fprs, color="#D55E00", lw=2.2, alpha=0.85)
axC.scatter(x_m - 0.15, fprs, s=48, color="#D55E00", edgecolors="#111111", lw=0.65, zorder=4, label="Canonical ECM5 FPR (%)")
axC.vlines(x_m + 0.15, 0, f1s, color="#0072B2", lw=2.2, alpha=0.85)
axC.scatter(x_m + 0.15, f1s, s=48, color="#0072B2", marker="s", edgecolors="#111111", lw=0.65, zorder=4, label="Non-circular F1 (×100)")
for xi, fp, f1 in zip(x_m, fprs, f1s):
    axC.text(xi - 0.15, fp + 4.0, f"{fp:.0f}%", ha="center", fontsize=5.2, fontweight="bold" if fp == 0 else "normal", color="#8B0000" if fp > 0 else "#006400")
    axC.text(xi + 0.15, f1 + 4.0, f"{f1/100:.2f}", ha="center", fontsize=5.2, fontweight="bold" if f1 >= 79 else "normal", color="#003366")
axC.text(0.03, 0.97, "GSE286184: 18 dedup biopsies, 314k QC cells, 17.34M mRNAs\nNucOnly drops 54.4% mRNAs yet keeps 5/5 (100%) ECM FPR\nLIS gate: 0/17 Neg FP | 4/7 panel (F1=0.73) / 4/6 active (F1=0.80)",
         transform=axC.transAxes, va="top", fontsize=4.8, bbox=dict(boxstyle="round,pad=0.20", fc="#F0F8FF", ec="#0072B2", lw=0.6))
axC.set_xticks(x_m); axC.set_xticklabels(m_lbls, fontsize=5.9)
axC.set_xlim(-0.55, 4.55); axC.set_ylim(-5, 138); axC.set_ylabel("Metric (% or F1 × 100)")
axC.legend(loc="center right", bbox_to_anchor=(1.0, 0.52), frameon=True, fontsize=5.1)
axC.set_title("c  Non-circular nucleus benchmark (18 biopsies)", loc="left", fontweight="bold", pad=8)

# Panel d: 17-Donor Kidney DKD CosMx (Weissgerber boxplots + donor points: Unisolated n=16 vs Isolated HAVCR1- n=15!)
axD = fig.add_subplot(gs[1, 0])
top8_g = ["TPM1", "MMP7", "ITGB8", "IL32", "KRT7", "SOX4", "ITGAV", "COL1A1"]
for i, g in enumerate(top8_g):
    du = dkd_d[(dkd_d["mode"] == "Unisolated_AllPT") & (dkd_d["gene"] == g)]["delta"].values
    di = dkd_d[(dkd_d["mode"] == "Isolated_HAVCR1neg_PT") & (dkd_d["gene"] == g)]["delta"].values
    c_u = "#CC3333" if g == "COL1A1" else "#D55E00"
    axD.boxplot([du], positions=[i - 0.18], widths=0.30, patch_artist=True, showfliers=False,
                medianprops=dict(color="#111111", lw=1.0), boxprops=dict(facecolor=c_u, alpha=0.35, lw=0.7),
                whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    axD.scatter(i - 0.18 + det_jitter(len(du), 0.08), du, s=7, c=c_u, alpha=0.8, edgecolors="none", label="All PT (n=16)" if i == 0 else "")
    axD.boxplot([di], positions=[i + 0.18], widths=0.30, patch_artist=True, showfliers=False,
                medianprops=dict(color="#111111", lw=1.0), boxprops=dict(facecolor="#0072B2", alpha=0.35, lw=0.7),
                whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    axD.scatter(i + 0.18 + det_jitter(len(di), 0.08), di, s=7, c="#0072B2", alpha=0.8, edgecolors="none", label="Isolated HAVCR1- (n=15)" if i == 0 else "")
axD.axhline(0, color="#222222", lw=0.75, ls=":"); axD.axvline(6.5, color="#CC3333", lw=0.8, ls="--")
axD.text(0.03, 0.97, "GSE325587 (17 donors, 362k QC cells):\nDKD(14) vs Ctrl(3): Hedges g=+2.24 | HAVCR1+ 17/17\nAll PT: 16/16 q<0.02 (FPR 92.9%->0%)\nIsolated HAVCR1-: TPM1 q=0.032, KRT7 p=0.048",
         transform=axD.transAxes, va="top", fontsize=4.9, bbox=dict(boxstyle="round,pad=0.20", fc="#FFFDF7", ec="#BBBBBB", lw=0.6))
axD.set_xticks(range(len(top8_g))); axD.set_xticklabels(top8_g, rotation=28, ha="right", fontsize=6.1, fontstyle="italic", fontweight="bold")
axD.set_ylabel("Donor-paired near vs far Δ expression")
axD.legend(loc="lower right", frameon=True, fontsize=5.1)
axD.set_title("d  17-donor kidney DKD CosMx (all vs isolated PT)", loc="left", fontweight="bold", pad=8)

# Panel e: 4-Slide Liver MASLD CosMx PURE HEPATOCYTES (Weissgerber individual slide points, n=4 slides, ZERO 45-block pseudoreplication!)
axE = fig.add_subplot(gs[1, 1])
liv_ord = ["IL32", "GDF15", "ITGB8", "MMP7", "KRT7", "COL1A1", "TIMP1"]
for i, g in enumerate(liv_ord):
    sub = liv_s[liv_s["gene"] == g]
    vals = sub["purehep_delta"].values
    lr = float(sub["log2_hep_fib"].mean())
    clr = "#0072B2" if (g in ("IL32", "GDF15")) else ("#CC3333" if g in ("COL1A1", "TIMP1") else "#888888")
    axE.scatter(np.full(len(vals), i) + det_jitter(len(vals), 0.14), vals, s=34, c=clr, edgecolors="#111111", lw=0.5, zorder=4)
    axE.hlines(np.median(vals), i - 0.24, i + 0.24, color="#111111", lw=1.6, zorder=5)
    pos_n = int((vals > 0).sum())
    axE.text(i, max(np.max(vals), 0.04) + 0.025, f"{pos_n}/4+\n({lr:+.1f})", ha="center", va="bottom", fontsize=5.1,
             fontweight="bold" if g in ("IL32", "GDF15") else "normal", color="#003366" if g in ("IL32", "GDF15") else "#555555")
axE.axhline(0, color="#222222", lw=0.75, ls=":"); axE.axvline(1.5, color="#0072B2", lw=0.8, ls="--"); axE.axvline(4.5, color="#CC3333", lw=0.8, ls="--")
axE.text(0.98, 0.96, "GSE312698: 4 slides (522k QC cells)\nPure hepatocytes (cholangiocytes excluded):\nIL32 (4/4+, 3/4 ratio≥0) | GDF15 (4/4+, 1/4 slide≥0)\nMMP7 collapses (1/4+) once ductules removed\n(pooled log2 hep/fib ratio in parentheses)",
         transform=axE.transAxes, ha="right", va="top", fontsize=4.7, bbox=dict(boxstyle="round,pad=0.20", fc="#FFFDF7", ec="#BBBBBB", lw=0.6))
axE.set_xticks(range(len(liv_ord))); axE.set_xticklabels(liv_ord, fontsize=6.4, fontstyle="italic", fontweight="bold")
axE.set_ylim(-0.18, 0.62); axE.set_ylabel("Slide-level pure-hepatocyte near vs far Δ (n=4)")
axE.set_title("e  4-slide liver MASLD CosMx (pure hepatocytes)", loc="left", fontweight="bold", pad=8)

# Panel f: 137 Pan-Cancer Visium Slides (FIXED: BLCA Urothelial = blue, matching 60 visceral vs 77 non-visceral!)
axF = fig.add_subplot(gs[1, 2])
VISC_CT = {"RCC", "OV", "LUAD_LUSC", "CRC"}
c_order = vis137.groupby("cancer")["rho_c2l_epiSpot_attr_fib"].agg(["count", "median"]).query("count >= 4").sort_values("median", ascending=False).index.tolist()
c_order = ["ALL (137)"] + c_order
added_v = added_nv = False
for idx, ct in enumerate(c_order):
    vals = vis137["rho_c2l_epiSpot_attr_fib"].dropna().values if ct.startswith("ALL") else vis137[vis137["cancer"] == ct]["rho_c2l_epiSpot_attr_fib"].dropna().values
    if ct.startswith("ALL"): clr, lbl = "#333333", ""
    elif ct in VISC_CT: clr, lbl = "#D55E00", ("Visceral carcinoma" if not added_v else ""); added_v = True
    else: clr, lbl = "#56B4E9", ("Non-visceral / Urothelial" if not added_nv else ""); added_nv = True
    axF.boxplot([vals], positions=[idx], widths=0.48, patch_artist=True, showfliers=False,
                medianprops=dict(color="#111111", lw=1.1), boxprops=dict(facecolor=clr, alpha=0.38, lw=0.75),
                whiskerprops=dict(lw=0.65), capprops=dict(lw=0.65))
    axF.scatter(idx + det_jitter(len(vals), 0.14), vals, s=8, c=clr, alpha=0.80, edgecolors="none", label=lbl if lbl else None)
    axF.text(idx, 0.72, f"{np.mean(vals>0)*100:.0f}%+", ha="center", fontsize=5.1, fontweight="bold" if ct in ("ALL (137)", "RCC") else "normal")
axF.axhline(0, color="#222222", lw=0.75, ls=":"); axF.axvline(0.5, color="#555555", lw=0.8, ls="--")
axF.text(0.98, 0.04, r"137 slides (11 cancers): 75.2%+, $p=1.72\times 10^{-11}$" + "\n" + r"Visceral (60): 78.3%+, $p=1.42\times 10^{-6}$",
         transform=axF.transAxes, ha="right", va="bottom", fontsize=5.1, bbox=dict(boxstyle="round,pad=0.20", fc="#FFFDF7", ec="#BBBBBB", lw=0.6))
axF.set_xticks(range(len(c_order))); axF.set_xticklabels([c.replace("LUAD_LUSC", "Lung") for c in c_order], rotation=32, ha="right", fontsize=6.0)
axF.set_ylim(-0.55, 0.86); axF.set_ylabel("Slide ρ (Attractor vs Fibroblast)")
axF.legend(loc="lower left", frameon=True, fontsize=5.1)
axF.set_title("f  137 pan-cancer Visium slides (n≥4 shown)", loc="left", fontweight="bold", pad=8)

save_clean_600dpi(fig, "Figure4_v4_Subcellular_LISNicheDE_4Organ_and_PanCancer")
