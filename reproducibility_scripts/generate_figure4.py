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
FIG_DIR = r".\figures"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
})

def save_clean_600dpi(fig, name):
    png_p = os.path.join(FIG_DIR, f"{name}.png")
    pdf_p = os.path.join(FIG_DIR, f"{name}.pdf")
    fig.savefig(png_p, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_p, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    Image.open(png_p).save(png_p, format="PNG", dpi=(600, 600))
    print(f"SAVED clean 600-DPI: {png_p} ({os.path.getsize(png_p)/1e6:.2f} MB)", flush=True)

x_pat = pd.read_csv(os.path.join(BASE, "stage8_xenium_45lungs", "xenium_35patients_micron_contact.csv"))
x_lat = pd.read_csv(os.path.join(BASE, "stage11_repair_audit", "xenium_strict_lateral_isolated_AT2_niche_de.csv"))
liv_bd = pd.read_csv(os.path.join(BASE, "stage5_spatial", "liver_visium_8sections_boundary_bands.csv"))
kid_sp = pd.read_csv(os.path.join(BASE, "stage5_spatial", "kidney_gse211785_14slides_spatial_coloc.csv"))

fig = plt.figure(figsize=(11.8, 8.8))
gs = GridSpec(2, 2, figure=fig, wspace=0.30, hspace=0.36)

# Panel A: Patient-level Histological Pathology % vs Epithelial Attr6 across N=35 patients (1.63M Xenium cells)
axA = fig.add_subplot(gs[0, 0])
dis = x_pat[x_pat["disease"] == "Disease"]
ctl = x_pat[x_pat["disease"] == "Control"]
axA.scatter(ctl["percent_pathology"], ctl["Epi_mean_Attr6"], s=36, c="#0072B2", edgecolors="white", lw=0.5, label=f"Unaffected Control (n={len(ctl)})", zorder=4)
axA.scatter(dis["percent_pathology"], dis["Epi_mean_Attr6"], s=36, c="#D55E00", edgecolors="white", lw=0.5, label=f"IPF / ILD (n={len(dis)})", zorder=4)
m_a = np.polyfit(x_pat["percent_pathology"], x_pat["Epi_mean_Attr6"], 1)
xs = np.linspace(0, 100, 50)
axA.plot(xs, m_a[0] * xs + m_a[1], color="#333333", lw=1.1, ls="--")
r_ea, p_ea = stats.spearmanr(x_pat["percent_pathology"], x_pat["Epi_mean_Attr6"])
r_fr, p_fr = stats.spearmanr(x_pat["percent_pathology"], x_pat["FR_frac_of_AlvEpi_pct"])
axA.text(0.03, 0.95, f"N = 35 patients (1,628,340 QC Xenium cells)\nEpi Attr6 vs Pathology: ρ = +{r_ea:.3f} (p={p_ea:.1e})\nFR-Epi % vs Pathology: ρ = +{r_fr:.3f} (p={p_fr:.1e})",
         transform=axA.transAxes, va="top", fontsize=6.5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB"))
axA.set_xlabel("Patient histological fibrosis pathology (%)")
axA.set_ylabel("Patient epithelial mean Attr6 expression\n(ITGB6, ITGAV, SOX4, MMP7, GDF15, KRT17)")
axA.legend(loc="lower right", frameon=True)
axA.set_title("a  Single-cell Xenium pathology coupling (N=35 patients)", loc="left", fontweight="bold", pad=8)

# Panel B: Paired Patient-Level Direct Physical Contact (<=30 um) & 3-Body Triad (<=50 um) across N=25 patients!
axB = fig.add_subplot(gs[0, 1])
pc = x_pat.dropna(subset=["pct_FR_within30um_ActFB", "pct_AT2_within30um_ActFB", "pct_FR_within30um_AlvFB", "triad50um_FR_ActFB_SPP1Mac_pct"])
pairs_b = [
    (0.0, 0.65, pc["pct_AT2_within30um_ActFB"].values, pc["pct_FR_within30um_ActFB"].values, "#D55E00", "≤30 μm\nCTHRC1+ ActFB"),
    (1.35, 2.00, pc["triad50um_AT2_ActFB_SPP1Mac_pct"].values, pc["triad50um_FR_ActFB_SPP1Mac_pct"].values, "#CC79A7", "≤50 μm Triad\n(+SPP1+ Mac)"),
    (2.70, 3.35, pc["pct_AT2_within30um_AlvFB"].values, pc["pct_FR_within30um_AlvFB"].values, "#0072B2", "NEG CTRL ≤30 μm\nHealthy AlvFB"),
]
for x0, x1, v_at2, v_fr, colr, lbl in pairs_b:
    for a, b in zip(v_at2, v_fr):
        axB.plot([x0, x1], [a, b], color=colr, alpha=0.28, lw=0.8)
    axB.boxplot([v_at2], positions=[x0], widths=0.22, patch_artist=True, showfliers=False,
                medianprops=dict(color="black", lw=1.2), boxprops=dict(facecolor="#E0E0E0", alpha=0.8, lw=0.8))
    axB.boxplot([v_fr], positions=[x1], widths=0.22, patch_artist=True, showfliers=False,
                medianprops=dict(color="black", lw=1.2), boxprops=dict(facecolor=colr, alpha=0.6, lw=0.8))
    pw = stats.wilcoxon(v_fr, v_at2).pvalue
    axB.text(0.5 * (x0 + x1), 98, f"p={pw:.1e}", ha="center", fontsize=6.6, fontweight="bold", color=colr)
axB.set_xticks([0.325, 1.675, 3.025])
axB.set_xticklabels([p[5] for p in pairs_b], fontsize=6.8)
axB.set_ylabel("Cells in direct physical niche (%)\n(Left: Healthy AT2 | Right: KRT5−/KRT17+)")
axB.set_ylim(-14, 108)
axB.text(0.50, 0.03, f"Paired within N={len(pc)} patients: ActFB 54.9% vs 27.8% (1.98×) | Triad 18.8% vs 8.3% (2.26×)",
         transform=axB.transAxes, ha="center", fontsize=6.1, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#BBBBBB"))
axB.set_title("b  Micron-scale physical contact & 3-body fibrotic triad", loc="left", fontweight="bold", pad=8)

# Panel C: ULTRA-STRICT Lateral-Isolated Mature AT2 Niche-DE (>30 um from KRT5-/KRT17+ & TransAT2, >20 um from Mac, N=31 patients!)
axC = fig.add_subplot(gs[1, 0])
for _, r in x_lat.iterrows():
    up = r["Pure4_near"] > r["Pure4_far"]
    axC.plot([0, 1], [r["Pure4_far"], r["Pure4_near"]], color="#D55E00" if up else "#888888", alpha=0.55 if up else 0.4, lw=1.0)
axC.boxplot([x_lat["Pure4_far"].values], positions=[0], widths=0.25, patch_artist=True, showfliers=False,
            medianprops=dict(color="black", lw=1.2), boxprops=dict(facecolor="#56B4E9", alpha=0.55, lw=0.8))
axC.boxplot([x_lat["Pure4_near"].values], positions=[1], widths=0.25, patch_artist=True, showfliers=False,
            medianprops=dict(color="black", lw=1.2), boxprops=dict(facecolor="#D55E00", alpha=0.55, lw=0.8))
axC.scatter(np.zeros(len(x_lat)), x_lat["Pure4_far"], s=20, c="#0072B2", edgecolors="white", lw=0.4, zorder=4)
axC.scatter(np.ones(len(x_lat)), x_lat["Pure4_near"], s=20, c="#B22222", edgecolors="white", lw=0.4, zorder=4)
pw_nd = stats.wilcoxon(x_lat["Pure4_near"], x_lat["Pure4_far"]).pvalue
up_cnt = int((x_lat["Pure4_near"] > x_lat["Pure4_far"]).sum())
axC.text(0.5, x_lat["Pure4_near"].max() + 0.035,
         f"Isolated AT2 (>30 μm FR-Epi & >20 μm Mac): {up_cnt}/{len(x_lat)} up (p = {pw_nd:.2e})\nSOX4 p=1.3e-4 | ITGAV p=5.0e-4 | GDF15 p=6.6e-4 | ITGB6 p=2.7e-3 | KRT17 p=0.77",
         ha="center", fontsize=5.8, fontweight="bold", color="#B22222")
axC.set_xticks([0, 1]); axC.set_xticklabels([">100 μm from\nCTHRC1+ ActFB", "≤30 μm from\nCTHRC1+ ActFB"], fontsize=7.5)
axC.set_xlim(-0.45, 1.45); axC.set_ylim(0.02, x_lat["Pure4_near"].max() + 0.14)
axC.set_ylabel("Lateral-isolated pure AT2 Pure4 expression\n(ITGB6, MMP7, KRT17, GDF15; zero spillover)")
axC.set_title("c  Lateral-isolated AT2 Niche-DE (zero FB/Mac/basaloid spillover)", loc="left", fontweight="bold", pad=8)

# Panel D: Cross-Organ 2D Visium Boundary-Band Gradient (Honest N=1 donor, 4 technical sections each!) + Kidney 14-slide Visium
axD = fig.add_subplot(gs[1, 1])
order_b = ["d0_FibCore", "d1_100um_Interface", "d2_200um", "d3plus_Parenchyma"]
lbl_b = ["d0\nFib. Core", "d1\n100 μm", "d2\n200 μm", "d3+\nParenchyma"]
for cond, colr, mk, clbl in [("PSC_Liver", "#D55E00", "o", "PSC Liver (N=1 donor, 4 sections)"), ("Healthy_Liver", "#0072B2", "s", "Healthy Liver (N=1 donor, 4 sections)")]:
    sub = liv_bd[liv_bd["condition"] == cond]
    for sec, grp in sub.groupby("section"):
        g_o = grp.set_index("band").loc[order_b]
        axD.plot(range(4), g_o["Epi_Attractor"].values, color=colr, alpha=0.35, lw=1.0)
        axD.scatter(range(4), g_o["Epi_Attractor"].values, s=16, c=colr, alpha=0.5, marker=mk)
    meds = sub.groupby("band")["Epi_Attractor"].median().loc[order_b].values
    axD.plot(range(4), meds, color=colr, lw=2.4, marker=mk, markersize=6, label=clbl, zorder=5)
axD.set_xticks(range(4)); axD.set_xticklabels(lbl_b, fontsize=7.2)
axD.set_ylabel("Visium 2D boundary-band Epi_Attractor score")
axD.set_ylim(0.06, 0.68)
axD.legend(loc="upper right", frameon=True, fontsize=6.2)
axD.text(0.98, 0.78,
         "Liver PSC 1-hop (≤100 μm, 4 sections, 1 donor):\n"
         "  ρ = +0.425 to +0.531 (Healthy +0.078 to +0.163)\n"
         "Kidney Visium (GSE211785, N=14 slides):\n"
         + r"  Attr vs Healthy_PT: neg. 14/14 (p=$1.22 \times 10^{-4}$)" + "\n"
         "  Direct fibrotic colocaliz. ρ=+0.032 (p=0.194)",
         transform=axD.transAxes, ha="right", va="top", fontsize=5.8, bbox=dict(boxstyle="round,pad=0.3", fc="#F7FAFC", ec="#888888"))
axD.set_title("d  Liver 2D septum gradient & Kidney Visium validation", loc="left", fontweight="bold", pad=8)

save_clean_600dpi(fig, "Figure4_SingleCell_Xenium_and_Visium_Spatial")
