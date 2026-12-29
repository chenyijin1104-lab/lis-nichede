import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image

BASE = r".\results"
S18 = os.path.join(BASE, "stage18_v43_surgical_fixes")
FIG_DIR = r".\figures_v4"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 5.5,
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

g4 = pd.read_csv(os.path.join(S18, "gwas_v43_true_baseacc_4windows.csv"))
pt = pd.read_csv(os.path.join(S18, "gwas_v43_true_baseacc_per_trait_50kb.csv"))
ag19 = pd.read_csv(os.path.join(S18, "ag2_v43_19_ld_pruned_loci.csv"))

fig = plt.figure(figsize=(16.4, 5.8))
gs = GridSpec(1, 3, figure=fig, width_ratios=[1.12, 1.18, 1.14], wspace=0.42)

# Panel a: TRUE Baseline-Accessibility De-Contaminated GWAS All 4 Windows (with explicit 0-hit break band!)
axA = fig.add_subplot(gs[0, 0])
wins = [0, 10000, 25000, 50000]
grps = [("Visceral_Cancer", "Visceral CA (414 disease-specific)", "#D55E00", "o", -0.15),
        ("NonVisceral_Ctrl", "Non-Visceral Ctrl (1,430 loci)", "#555555", "s", 0.0),
        ("Visceral_Fibrosis", "Visceral Fibrosis (2,060 w/ IPF)", "#0072B2", "^", 0.15)]
axA.axhline(0.28, color="#999999", lw=0.7, ls=":")
axA.text(3.48, 0.22, "0 hits (break)", ha="right", va="center", fontsize=4.7, color="#777777", style="italic")
for gk, gl, gc, gm, dx in grps:
    for wi, wv in enumerate(wins):
        rw = g4[(g4["window_bp"] == wv) & (g4["group"] == gk)].iloc[0]
        or_v, lo, hi, pv = float(rw["CMH_OR"]), float(rw["CI95_lo"]), float(rw["CI95_hi"]), float(rw["CMH_p_cc"])
        if or_v <= 0:
            axA.scatter([wi + dx], [0.18], s=34, facecolors="white", edgecolors=gc, marker=gm, lw=1.1, zorder=4)
            axA.text(wi + dx, 0.135, "0/242", ha="center", fontsize=4.6, color=gc)
            continue
        axA.errorbar([wi + dx], [or_v], yerr=[[max(or_v - lo, 0.01)], [max(hi - or_v, 0.01)]],
                     fmt=gm, color=gc, ms=5.8, elinewidth=1.1, capsize=2.5, label=gl if wi == 3 else None, zorder=4)
        if pv < 0.12:
            axA.text(wi + dx, hi * 1.12, f"OR={or_v:.2f}\np={pv:.3f}", ha="center", va="bottom", fontsize=4.6,
                     fontweight="bold" if pv < 0.05 else "normal", color=gc)
axA.axhline(1.0, color="#222222", lw=0.8, ls="--")
axA.set_yscale("log"); axA.set_ylim(0.11, 160); axA.set_xlim(-0.5, 3.55)
axA.set_xticks([0, 1, 2, 3]); axA.set_xticklabels(["0 bp\n(peak)", "±10 kb", "±25 kb", "±50 kb"], fontsize=6.6)
axA.set_ylabel("CMH Odds Ratio (baseline acc. deciles, log ±95% CI)")
axA.legend(loc="upper right", frameon=True, fontsize=5.0)
axA.set_title("a  De-contaminated GWAS (baseline-acc. CMH)", loc="left", fontweight="bold", pad=8)

# Panel b: TRULY De-Contaminated Per-Trait ±50 kb Showing ALL 5 Visceral Cancers (0/19 pass BH-FDR q<0.05!)
axB = fig.add_subplot(gs[0, 1])
traits_b = [
    "Pancreatic_Carcinoma", "Liver_HCC", "Colorectal_Cancer_EFO", "Lung_Adeno", "Renal_Cancer",
    "Schizophrenia", "Crohn_Disease", "Ulcerative_Colitis", "IPF", "IBD", "eGFR_Kidney", "MASLD_NAFLD", "Coronary_Artery_Disease", "Atopic_Eczema"
]
up_sub = pt[(pt["enh_cls"] == "TRIPLE_UP") & (pt["trait"].isin(traits_b))].set_index("trait").loc[traits_b]
dn_sub = pt[(pt["enh_cls"] == "TRIPLE_DN") & (pt["trait"].isin(traits_b))].set_index("trait").loc[traits_b]
y_t = np.arange(len(traits_b))[::-1]
axB.scatter(up_sub["CMH_OR"], y_t + 0.14, s=26, c="#D55E00", edgecolors="#111111", lw=0.4, label="TRIPLE_UP (n=242)")
axB.scatter(dn_sub["CMH_OR"], y_t - 0.14, s=20, c="#0072B2", marker="s", edgecolors="#111111", lw=0.4, label="TRIPLE_DN (n=1,023)")
for yi, (tr, rw) in zip(y_t, up_sub.iterrows()):
    if tr == "Colorectal_Cancer_EFO":
        axB.text(rw["CMH_OR"] + 0.12, yi + 0.14, "4 hits, p_cc=0.043 (q=0.60)", va="center", fontsize=4.6, fontweight="bold", color="#8B0000")
    elif tr == "Schizophrenia":
        axB.text(rw["CMH_OR"] + 0.12, yi + 0.14, "6 hits, p_cc=0.063 (ctrl)", va="center", fontsize=4.6, color="#555555")
    elif tr in ("Pancreatic_Carcinoma", "Liver_HCC", "Lung_Adeno", "Renal_Cancer"):
        axB.text(rw["CMH_OR"] + 0.12, yi + 0.14, f"{int(rw['hits'])} hit(s)", va="center", fontsize=4.5, color="#8B4513")
axB.axvline(1.0, color="#222222", lw=0.8, ls="--"); axB.axhline(len(traits_b) - 5.5, color="#AAAAAA", lw=0.6, ls=":")
axB.set_yticks(y_t); axB.set_yticklabels([t.replace("_EFO", "").replace("_", " ") for t in traits_b], fontsize=5.4)
axB.set_xlim(0.1, 6.4); axB.set_xlabel("CMH OR (±50 kb, 0/19 traits pass BH-FDR q<0.05)")
axB.legend(loc="lower right", frameon=True, fontsize=5.1)
axB.set_title("b  De-contaminated single-trait contrast (all 5 CA)", loc="left", fontweight="bold", pad=8)

# Panel c: LD-Pruned n=19 Independent GWAS Loci — Healthy vs Injured Cross-Organ AG2 Correlation
axC = fig.add_subplot(gs[0, 2])
ag18 = ag19[ag19["rsid"] != "rs12740374"]
axC.scatter(ag18["Liv_Norm_ATAC_diff"], ag18["Kid_HPT_ATAC_diff"], s=24, facecolors="white", edgecolors="#0072B2", lw=1.0, label="Healthy Norm vs HPT (n=18)")
axC.scatter(ag18["Liv_C6_ATAC_diff"], ag18["Kid_aPT_ATAC_diff"], s=26, c="#D55E00", edgecolors="#111111", lw=0.45, alpha=0.9, label="Injured C6 vs aPT (n=18)")
for _, rw in ag18.iterrows():
    axC.plot([rw["Liv_Norm_ATAC_diff"], rw["Liv_C6_ATAC_diff"]], [rw["Kid_HPT_ATAC_diff"], rw["Kid_aPT_ATAC_diff"]], color="#AAAAAA", lw=0.7, zorder=1)
for rs, lbl, xy_t in [("rs527929", "rs527929 (SMAD9, PIP 0.02)", (-0.25, -0.32)), ("rs2525858", "rs2525858 (OAS2)", (0.04, -0.25)),
                      ("rs2237896", "rs2237896 (KCNQ1)", (0.03, -0.17)), ("rs11600923", "rs11600923 (ETS1)", (-0.25, -0.05))]:
    sub = ag18[ag18["rsid"] == rs]
    if len(sub):
        axC.annotate(lbl, (float(sub["Liv_C6_ATAC_diff"].iloc[0]), float(sub["Kid_aPT_ATAC_diff"].iloc[0])), xytext=xy_t,
                     fontsize=4.8, arrowprops=dict(arrowstyle="-", lw=0.4, color="#555555"))
axC.axhline(0, color="#555555", lw=0.6, ls=":"); axC.axvline(0, color="#555555", lw=0.6, ls=":")
axC.text(0.03, 0.96, "LD-pruned 19 loci (rs12740374 SORT1 ctrl\noff-scale at +0.95/+0.59, CEBPB +0.98):\nHealthy: ρ=+0.702 (p=0.0008)\nInjured: ρ=+0.604 (p=0.0062)\nNon-SORT1 Expr_L2G all ≤ 0.036",
         transform=axC.transAxes, va="top", fontsize=4.9, bbox=dict(boxstyle="round,pad=0.20", fc="#FFFDF7", ec="#BBBBBB", lw=0.6))
axC.set_xlim(-0.27, 0.22); axC.set_ylim(-0.36, 0.16)
axC.set_xlabel("AlphaGenome 2 liver ΔSC_ATAC"); axC.set_ylabel("AlphaGenome 2 kidney ΔSC_ATAC")
axC.legend(loc="lower right", frameon=True, fontsize=5.0)
axC.set_title("c  AG2 LD-pruned loci (constitutive coupling)", loc="left", fontweight="bold", pad=8)

save_clean_600dpi(fig, "Supplementary_Figure6_Human_GWAS_and_AG2_Real_SNPs")
