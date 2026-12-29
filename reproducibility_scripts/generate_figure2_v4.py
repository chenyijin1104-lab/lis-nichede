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
FIG_DIR = r".\figures_v4"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.0,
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

chip_epi = pd.read_csv(os.path.join(BASE, "stage7_encode_chip", "encode_chip_12k_acc10_epi.csv"))
ag36 = pd.read_csv(os.path.join(BASE, "stage4_motif_grammar", "ag2_combined_36_loci_master.csv"), index_col=0)
ism = pd.read_csv(os.path.join(BASE, "stage4_motif_grammar", "ag2_counterfactual_motif_ablation_ism.csv"))
col_atac = pd.read_csv(os.path.join(BASE, "stage7c_organ3_colon_atac", "three_organ_real_epi_atac_12k_hg38.csv"), index_col=0)

fig = plt.figure(figsize=(13.4, 9.6))
gs = GridSpec(2, 2, figure=fig, wspace=0.33, hspace=0.40)

# Panel a: Three-organ hg38 chromatin persistence in purified colon organoids (exact integer proportions + 95% Wilson CI)
axA = fig.add_subplot(gs[0, 0])
is_up = (col_atac["lfc_Liv_MASH"] > 0.30) & (col_atac["lfc_Liv_ALD_AC"] > 0.30) & (col_atac["lfc_Kid_DN_PT"] > 0.20)
is_dn = (col_atac["lfc_Liv_MASH"] < -0.25) & (col_atac["lfc_Liv_ALD_AC"] < -0.25) & (col_atac["lfc_Kid_DN_PT"] < -0.20)
is_un = ~(is_up | is_dn)
col_open = ((col_atac["colon_ibd_pres_pi"] * 16.0 + col_atac["colon_ibd_pres_ni"] * 10.0).round() >= 3).astype(float)
props, lo_e, hi_e = [], [], []
for msk in (is_up, is_un, is_dn):
    sub = col_open[msk]; n = len(sub); p = sub.mean(); z = 1.96
    den = 1 + z**2 / n; c = (p + z**2 / (2 * n)) / den; h = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / den
    props.append(p * 100); lo_e.append((p - (c - h)) * 100); hi_e.append(((c + h) - p) * 100)
axA.bar([0, 1, 2], props, width=0.50, color=["#D55E00", "#888888", "#0072B2"], alpha=0.84, edgecolor="#222222", lw=0.8)
axA.errorbar([0, 1, 2], props, yerr=[lo_e, hi_e], fmt="none", ecolor="#111111", elinewidth=1.1, capsize=3.5)
for xi, pr, hi in zip([0, 1, 2], props, hi_e):
    axA.text(xi, pr + hi + 1.8, f"{pr:.1f}%", ha="center", fontsize=7.2, fontweight="bold")
axA.plot([0, 0, 2, 2], [72, 76, 76, 72], color="#222222", lw=0.85)
axA.text(1.0, 77.5, r"3.91-fold ratio, Fisher $p = 2.33 \times 10^{-42}$", ha="center", fontsize=6.6, fontweight="bold")
axA.text(0.98, 0.72, "Purified colon organoids\n(GSE282442, n=26: 16 PI, 10 NI)\n" + r"PI vs NI $\Delta$ pres: +0.043 vs +0.016" + "\n" + r"MW $p = 4.46 \times 10^{-7}$",
         transform=axA.transAxes, ha="right", va="top", fontsize=5.8, bbox=dict(boxstyle="round,pad=0.22", fc="#FFFDF7", ec="#BBBBBB", lw=0.6))
axA.set_xticks([0, 1, 2]); axA.set_xticklabels([f"Liver+Kidney\nTRIPLE_UP\n(n={is_up.sum()})", f"Dual-Organ\nUNCHANGED\n(n={is_un.sum():,})", f"Liver+Kidney\nTRIPLE_DN\n(n={is_dn.sum():,})"], fontsize=6.6)
axA.set_ylim(0, 92); axA.set_ylabel("Physically open in colonic epithelium (% ± 95% CI)")
axA.set_title("a  Three-organ hg38 chromatin persistence in colon organoids", loc="left", fontweight="bold", pad=8)

# Panel b: 149 Epithelial ENCODE ChIP-seq (annotated y=16 cap + complete #1-#6 A549 inset!)
axB = fig.add_subplot(gs[0, 1])
c_df = chip_epi.copy()
c_df["log2_or"] = np.log2(np.clip(c_df["OR_UPvREST"], 0.15, 25.0))
c_df["mlog10_q"] = -np.log10(np.clip(c_df["q_UPvREST"], 1e-16, 1.0))
sig_up = (c_df["OR_UPvREST"] > 1.8) & (c_df["q_UPvREST"] < 0.01)
sig_dn = (c_df["OR_UPvREST"] < 0.65) & (c_df["q_UPvREST"] < 0.01)
axB.scatter(c_df.loc[~(sig_up | sig_dn), "log2_or"], c_df.loc[~(sig_up | sig_dn), "mlog10_q"], s=11, c="#CCCCCC", alpha=0.6, edgecolors="none")
axB.scatter(c_df.loc[sig_up, "log2_or"], c_df.loc[sig_up, "mlog10_q"], s=20, c="#D55E00", alpha=0.85, edgecolors="white", lw=0.3)
axB.scatter(c_df.loc[sig_dn, "log2_or"], c_df.loc[sig_dn, "mlog10_q"], s=20, c="#0072B2", alpha=0.85, edgecolors="white", lw=0.3)
axB.axvline(0, color="k", lw=0.7, ls=":"); axB.axhline(2.0, color="#888888", lw=0.6, ls="--")
axB.axhline(16.0, color="#CC3333", lw=0.6, ls=":")
axB.text(3.75, 16.3, r"display cap ($q \leq 10^{-16}$)", ha="right", fontsize=5.3, color="#8B0000", fontstyle="italic")
for tf, (tx, ty) in {"JUN": (3.20, 13.4), "MTA1": (2.52, 12.6), "FOS": (1.80, 13.4), "BCL3": (1.05, 14.1), "FOSL2": (0.28, 14.8),
                     "DPF2": (2.92, 9.6), "SMARCE1": (2.82, 7.0), "HNF4A": (-1.78, 9.2), "RXRA": (-1.72, 4.2), "RAD21": (-1.80, 12.2)}.items():
    sub = c_df[c_df["tf"] == tf]
    if sub.empty: continue
    x, y = float(sub["log2_or"].iloc[0]), float(sub["mlog10_q"].iloc[0])
    colr = "#8B0000" if tf in ("JUN", "FOS", "FOSL2") else ("#003366" if x < 0 else "#222222")
    axB.annotate(tf, (x, y), xytext=(tx, ty), fontsize=6.0, fontweight="bold" if tf in ("JUN", "FOS", "HNF4A") else "normal",
                 color=colr, arrowprops=dict(arrowstyle="-", lw=0.45, color="#555555"))
axB.text(0.02, 0.96, "3rd-organ Lung A549 ChIP (34 TFs):\n#1 JUN 16.0 | #2 JUND 9.4 | #3 CREB1 9.2\n#4 ZBTB33 8.5 | #5 FOSL2 7.6 | #6 ATF3 6.9",
         transform=axB.transAxes, va="top", fontsize=5.5, bbox=dict(boxstyle="round,pad=0.22", fc="#FFF8F0", ec="#D55E00", lw=0.65))
axB.set_xlabel("Epithelial ENCODE ChIP log2(CMH OR) [149 TFs, 10 acc. deciles]")
axB.set_ylabel(r"$-\log_{10}(\mathrm{BH\text{-}FDR}\ q)$ [capped at 16]")
axB.set_xlim(-2.05, 3.85); axB.set_ylim(-0.5, 18.2)
axB.set_title("b  Epithelial physical TF occupancy across 12,303 enhancers", loc="left", fontweight="bold", pad=8)

# Panel c: AlphaGenome 2 calibration across 36 distal loci
axC = fig.add_subplot(gs[1, 0])
cat_map = {"FLAGSHIP_UP": ("Flagship UP", "#D55E00", "o"), "NEW_ATTR_UP": ("Blind Attr UP", "#E69F00", "s"),
           "FLAGSHIP_DN": ("Flagship DN", "#0072B2", "o"), "NEW_ATTR_DN": ("Blind Attr DN", "#56B4E9", "s"),
           "LIVER_ONLY_UP": ("Liver-only UP", "#009E73", "^"), "KIDNEY_ONLY_UP": ("Kidney-only UP", "#CC79A7", "v"),
           "NULL_STATIC": ("Null static", "#888888", "D")}
cls_c = "category" if "category" in ag36.columns else [c for c in ag36.columns if "cat" in c.lower() or "cls" in c.lower()][0]
x_c = [c for c in ag36.columns if ("ald" in c.lower() and ("atac" in c.lower() or "real" in c.lower()))][0]
y_c = [c for c in ag36.columns if "ag2" in c.lower() and "liv" in c.lower()][0]
for cat, (lbl, clr, mk) in cat_map.items():
    sub = ag36[ag36[cls_c] == cat]
    if len(sub):
        axC.scatter(sub[x_c], sub[y_c], s=32, c=clr, marker=mk, edgecolors="#222222", lw=0.4, alpha=0.9, label=f"{lbl} ({len(sub)})")
axC.axhline(0, color="#555555", lw=0.6, ls=":"); axC.axvline(0, color="#555555", lw=0.6, ls=":")
axC.text(0.03, 0.96, "36 distal loci (10 flagship + 26 blind):\n" + r"Liver ALD $\rho=+0.670$ ($p=7.75\times 10^{-6}$)" + "\n" + r"Liver MASH $\rho=+0.545$ ($p=5.81\times 10^{-4}$)" + "\n" + r"Kidney DN $\rho=+0.554$ ($p=4.57\times 10^{-4}$)",
         transform=axC.transAxes, va="top", fontsize=5.7, bbox=dict(boxstyle="round,pad=0.22", fc="#FFFDF7", ec="#BBBBBB", lw=0.6))
axC.set_xlabel("Experimental human liver ALD snATAC enhancer log2FC")
axC.set_ylabel("AlphaGenome 2 predicted liver ΔSC_ATAC")
axC.legend(loc="lower right", ncol=2, fontsize=5.3, frameon=True, handletextpad=0.2, columnspacing=0.5)
axC.set_title("c  AlphaGenome 2 calibration across 36 experimental enhancers", loc="left", fontweight="bold", pad=8)

# Panel d: Counterfactual AP-1 Motif Ablation across germ layers
axD = fig.add_subplot(gs[1, 1])
ap1_ism = ism[ism["motif_family"].str.contains("AP1", case=False, na=False)].copy()
for _, row in ap1_ism.iterrows():
    axD.plot([0, 1], [row["Liv_C6_flank_lfc"], row["Liv_C6_motif_lfc"]], color="#D55E00", alpha=0.55, lw=1.0)
    axD.plot([2.2, 3.2], [row["Kid_aPT_flank_lfc"], row["Kid_aPT_motif_lfc"]], color="#0072B2", alpha=0.55, lw=1.0)
axD.scatter(np.zeros(len(ap1_ism)), ap1_ism["Liv_C6_flank_lfc"], s=26, c="#888888", edgecolors="#222222", lw=0.4, zorder=4)
axD.scatter(np.ones(len(ap1_ism)), ap1_ism["Liv_C6_motif_lfc"], s=28, c="#D55E00", edgecolors="#222222", lw=0.4, zorder=4)
axD.scatter(np.full(len(ap1_ism), 2.2), ap1_ism["Kid_aPT_flank_lfc"], s=26, c="#888888", edgecolors="#222222", lw=0.4, zorder=4)
axD.scatter(np.full(len(ap1_ism), 3.2), ap1_ism["Kid_aPT_motif_lfc"], s=28, c="#0072B2", edgecolors="#222222", lw=0.4, zorder=4)
axD.axhline(0, color="#333333", lw=0.7, ls=":")
axD.text(0.5, 0.52, "Liver Hep_C6\nmed -1.48\np = 0.0039", ha="center", fontsize=6.4, color="#8B0000", fontweight="bold")
axD.text(2.7, 0.52, "Kidney aPT\nmed -1.50\np = 0.0039", ha="center", fontsize=6.4, color="#003366", fontweight="bold")
axD.text(0.50, 0.06, "Cross-organ collapse coupling: ρ = +0.903 (p = 0.0003, n = 10 enhancers)\nPaired 14-bp ELF3 ablation control: Liver p = 0.438, Kidney p = 1.000",
         transform=axD.transAxes, ha="center", fontsize=6.0, bbox=dict(boxstyle="round,pad=0.22", fc="#FFFDF7", ec="#BBBBBB", lw=0.6))
axD.set_xticks([0, 1, 2.2, 3.2]); axD.set_xticklabels(["Flank\nscramble", "AP-1\nablation", "Flank\nscramble", "AP-1\nablation"], fontsize=6.8)
axD.set_ylabel("AlphaGenome 2 predicted ΔSC_ATAC"); axD.set_xlim(-0.45, 3.65); axD.set_ylim(-5.4, 1.15)
axD.set_title("d  In-silico AlphaGenome 2 AP-1 motif ablation across germ layers", loc="left", fontweight="bold", pad=8)

save_clean_600dpi(fig, "Figure2_v4_Chromatin_ChIP_AG2_and_GWAS")
