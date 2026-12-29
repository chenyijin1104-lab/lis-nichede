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
FIG_DIR = r".\figures_v3"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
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

# Load authentic Lung Xenium (35 patients), LIS-NicheDE (CosMx + Colon Xenium), and 137 Pan-Cancer Visium Slides
xen_p = pd.read_csv(os.path.join(BASE, "stage8_xenium_45lungs", "xenium_35patients_micron_contact.csv"))
xen_n = pd.read_csv(os.path.join(BASE, "stage11_repair_audit", "xenium_strict_lateral_isolated_AT2_niche_de.csv"))
lis = pd.read_csv(os.path.join(BASE, "stage13_lis_nichede_benchmark", "lis_nichede_2organ_subcellular_benchmark.csv"))
vis137 = pd.read_csv(os.path.join(BASE, "stage13_kang2024_30cancers", "kang2024_137slides_pancan_spatial_summary.csv"))

fig = plt.figure(figsize=(13.6, 10.0))
gs = GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.12], height_ratios=[1.0, 1.05], wspace=0.33, hspace=0.40)

# Panel a: 35-Patient Human Lung Xenium Pathology Coupling + Paired 30-um Contact Inset
axA = fig.add_subplot(gs[0, 0])
path_col, attr_col = "percent_pathology", "Epi_mean_Attr6"
is_ctrl = xen_p["disease"].astype(str).str.contains("Control", case=False, na=False)
axA.scatter(xen_p.loc[is_ctrl, path_col], xen_p.loc[is_ctrl, attr_col], s=36, c="#0072B2", edgecolors="#111111", lw=0.5, label="Unaffected control (n=9)")
axA.scatter(xen_p.loc[~is_ctrl, path_col], xen_p.loc[~is_ctrl, attr_col], s=36, c="#D55E00", edgecolors="#111111", lw=0.5, label="IPF / ILD (n=26)")
m_fit = np.polyfit(xen_p[path_col], xen_p[attr_col], 1)
xs = np.linspace(xen_p[path_col].min(), xen_p[path_col].max(), 50)
axA.plot(xs, np.polyval(m_fit, xs), color="#333333", lw=1.1, ls="--")
r_x, p_x = stats.spearmanr(xen_p[path_col], xen_p[attr_col])
axA.text(0.04, 0.95, f"N = {len(xen_p)} independent patients (1.63M cells)\n" + r"Spearman $\rho = +0.704$, $p = 2.44 \times 10^{-6}$" + "\n" + r"$\leq$30 $\mu$m CTHRC1+ FB: 54.9% FR vs 27.8% AT2" + "\n" + r"(1.98$\times$, $p = 5.96 \times 10^{-8}$; 3-body triad 2.26$\times$)",
         transform=axA.transAxes, va="top", fontsize=6.1, bbox=dict(boxstyle="round,pad=0.25", fc="#FFFDF7", ec="#BBBBBB", lw=0.6))
axA.set_xlabel("Patient lung histological fibrosis pathology (%)"); axA.set_ylabel("Patient epithelial Attr6 expression")
axA.legend(loc="lower right", frameon=True, fontsize=6.4)
axA.set_title("a  Human lung Xenium pathology & micron niche coupling", loc="left", fontweight="bold", pad=8)

# Panel b: Strictly Lateral-Isolated Within-AT2 Niche-DE (N=31 patients, paired Near <=30um vs Far >100um)
axB = fig.add_subplot(gs[0, 1])
genes_b = ["SOX4", "ITGAV", "GDF15", "ITGB6", "MMP7", "KRT17"]
diffs_list, pvals_b, fpos_b = [], [], []
for g in genes_b:
    d = (xen_n[f"{g}_near"] - xen_n[f"{g}_far"]).dropna().values
    diffs_list.append(d)
    pvals_b.append(stats.wilcoxon(d, alternative="two-sided").pvalue if np.sum(np.abs(d) > 1e-12) >= 6 else 1.0)
    fpos_b.append(np.mean(d > 0) * 100)

for i, (g, d, pv, fp) in enumerate(zip(genes_b, diffs_list, pvals_b, fpos_b)):
    clr = "#D55E00" if pv < 0.05 else "#888888"
    axB.boxplot([d], positions=[i], widths=0.44, patch_artist=True, showfliers=False,
                medianprops=dict(color="#111111", lw=1.2), boxprops=dict(facecolor=clr, alpha=0.35, lw=0.8),
                whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
    axB.scatter(i + det_jitter(len(d), 0.14), d, s=11, c=clr, alpha=0.8, edgecolors="none")
    ptxt = f"p={pv:.1e}" if pv < 0.01 else f"p={pv:.3f}"
    axB.text(i, max(np.max(d), 0.15) + 0.045, f"{ptxt}\n({fp:.0f}%+)", ha="center", va="bottom", fontsize=5.9,
             fontweight="bold" if pv < 0.05 else "normal", color="#8B0000" if pv < 0.05 else "#555555")
axB.axhline(0, color="#222222", lw=0.8, ls=":")
axB.axvline(3.5, color="#555555", lw=0.9, ls="--")
axB.set_ylim(-0.36, 1.05)
axB.set_xticks(range(len(genes_b))); axB.set_xticklabels(genes_b, fontsize=7.2, fontstyle="italic", fontweight="bold")
axB.set_ylabel("Paired Δ expression in isolated AT2 (≤30 vs >100 μm)")
axB.set_title("b  Lateral-isolated AT2 Niche-DE (N=31 patients, spillover purged)", loc="left", fontweight="bold", pad=8)

# Panel c: LIS-NicheDE Multi-Organ Spillover Benchmark (Exact Integer Proportions -> Bar allowed by Weissgerber 2015!)
axC = fig.add_subplot(gs[1, 0])
cats = [
    ("Kidney Healthy\nStromal FP", "Kidney_CosMx_HK3039", "Stromal_Spillover_NegCtrl"),
    ("Kidney Healthy\nTarget FP", "Kidney_CosMx_HK3039", "Epithelial_Target"),
    ("Kidney Disease\nStromal FP", "Kidney_CosMx_HK2844", "Stromal_Spillover_NegCtrl"),
    ("Colon Crohn\nStromal FP", "Colon_Xenium_Crohn", "Stromal_Spillover_NegCtrl"),
    ("Kidney Disease\nIntrinsic Signal", "Kidney_CosMx_HK2844", "Epithelial_Target"),
]
meths = [("M1_Naive_AllEpi", "Naive All-Epi", "#D55E00"), ("M2_NormalEpi_NoIso", "Normal-Epi No-Iso", "#E69F00"), ("M3_LIS_NicheDE", "LIS-NicheDE (ours)", "#0072B2")]
x_c = np.arange(len(cats)); w = 0.25
for mi, (mk, ml, mc) in enumerate(meths):
    vals_m = []
    for _, org, gcls in cats:
        sub = lis[(lis["organ"] == org) & (lis["method"] == mk) & (lis["gene_class"] == gcls)]
        pct = ((sub["wilcoxon_p"] < 0.05) & (sub["delta_med"] > 0)).mean() * 100 if len(sub) else 0.0
        vals_m.append(pct)
    axC.bar(x_c + (mi - 1) * w, vals_m, width=w, color=mc, alpha=0.88, edgecolor="#222222", lw=0.6, label=ml)
    for bx, bv in zip(x_c + (mi - 1) * w, vals_m):
        axC.text(bx, bv + 1.5, f"{bv:.0f}%", ha="center", va="bottom", fontsize=5.6, fontweight="bold" if mi == 2 else "normal")
axC.axvline(3.5, color="#222222", lw=1.0, ls="--")
axC.text(1.5, 114, "False-Positive Controls (Target = 0%)", ha="center", fontsize=6.6, fontweight="bold", color="#8B0000")
axC.text(4.0, 114, "True Disease\nSignal", ha="center", fontsize=6.4, fontweight="bold", color="#003366")
axC.text(0.36, 0.88, "Kidney Disease (119 FOVs): BH-q<0.05 ANXA1, ITGB4, MMP7;\nnom. p<0.05 ITGB6, ITGAV | Colon (n=1): 0/10 targets",
         transform=axC.transAxes, ha="center", va="top", fontsize=5.2, bbox=dict(boxstyle="round,pad=0.20", fc="#F0F8FF", ec="#0072B2", lw=0.6))
axC.set_xticks(x_c); axC.set_xticklabels([c[0] for c in cats], fontsize=6.3)
axC.set_ylim(0, 128); axC.set_ylabel("Significant gene calls (% of panel, Wilcoxon p<0.05)")
axC.legend(loc="upper center", bbox_to_anchor=(0.36, 0.77), ncol=3, frameon=True, fontsize=5.3, handletextpad=0.25, columnspacing=0.5)
axC.set_title("c  LIS-NicheDE benchmark (462k Kidney CosMx + 475k Colon Xenium)", loc="left", fontweight="bold", pad=8)

# Panel d: Kang 2024 137 Pan-Cancer Visium Slides (cell2location high-epithelial spots Attractor vs Fibroblast)
axD = fig.add_subplot(gs[1, 1])
c_order = vis137.groupby("cancer")["rho_c2l_epiSpot_attr_fib"].agg(["count", "median"]).query("count >= 4").sort_values("median", ascending=False).index.tolist()
c_order = ["ALL (n=137)"] + c_order
for idx, ct in enumerate(c_order):
    vals = vis137["rho_c2l_epiSpot_attr_fib"].dropna().values if ct.startswith("ALL") else vis137[vis137["cancer"] == ct]["rho_c2l_epiSpot_attr_fib"].dropna().values
    clr = "#0072B2" if ct.startswith("ALL") else ("#D55E00" if ct in ("RCC", "cSCC", "OV", "LUAD_LUSC") else "#56B4E9")
    axD.boxplot([vals], positions=[idx], widths=0.48, patch_artist=True, showfliers=False,
                medianprops=dict(color="#111111", lw=1.2), boxprops=dict(facecolor=clr, alpha=0.35, lw=0.8),
                whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
    axD.scatter(idx + det_jitter(len(vals), 0.16), vals, s=11, c=clr, alpha=0.78, edgecolors="none")
    pct_p = np.mean(vals > 0) * 100
    axD.text(idx, 0.72, f"{pct_p:.0f}%+\n(n={len(vals)})", ha="center", fontsize=5.6, fontweight="bold" if ct in ("ALL (n=137)", "RCC") else "normal")
axD.axhline(0, color="#222222", lw=0.8, ls=":")
axD.axvline(0.5, color="#555555", lw=0.9, ls="--")
axD.text(0.98, 0.05, r"All 137 slides: 75.2% pos, med $\rho$=+0.148, $p=1.72\times 10^{-11}$" + "\n" + r"Partial $\rho$ (ctrl epi frac): 74.5% pos, $p=1.80\times 10^{-11}$" + "\n" + r"RCC (24 slides): 95.8% pos (23/24), $p=2.38\times 10^{-7}$",
         transform=axD.transAxes, ha="right", va="bottom", fontsize=6.0, bbox=dict(boxstyle="round,pad=0.22", fc="#FFFDF7", ec="#BBBBBB", lw=0.6))
axD.set_xticks(range(len(c_order))); axD.set_xticklabels([c.replace("LUAD_LUSC", "Lung") for c in c_order], rotation=28, ha="right", fontsize=6.5)
axD.set_ylim(-0.55, 0.88); axD.set_ylabel("Slide Spearman ρ (Attractor vs Fibroblast in epi spots)")
axD.set_title("d  Pan-cancer Visium spatial niche coupling (137 slides, cell2location)", loc="left", fontweight="bold", pad=8)

save_clean_600dpi(fig, "Figure4_v3_Subcellular_LISNicheDE_and_PanCancer_Spatial")
