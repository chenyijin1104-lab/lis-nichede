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
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 5.8,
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

ch = pd.read_csv(os.path.join(S18, "chembl_v43_biochem_dedup_clean.csv"))
dm = pd.read_csv(os.path.join(S18, "depmap_v43_strict_simple_epi.csv"))
hct = pd.read_csv(os.path.join(S18, "sf5c_gse302383_hct116_dtag_clean.csv"))

fig = plt.figure(figsize=(17.0, 5.8))
gs = GridSpec(1, 3, figure=fig, width_ratios=[1.22, 1.08, 1.08], wspace=0.45)

# Panel a: Deduplicated Biochemical-Only ChEMBL HDAC1-11 Potency (823 assays, 7 drugs)
axA = fig.add_subplot(gs[0, 0])
drugs = ["Panobinostat", "Belinostat", "Vorinostat", "Tucidinostat", "Entinostat", "Ricolinostat", "Tubastatin A"]
hdacs = [f"HDAC{i}" for i in range(1, 12)]
mat = np.full((len(drugs), len(hdacs)), np.nan)
txt_mat = [["" for _ in hdacs] for _ in drugs]
for di, dr in enumerate(drugs):
    for hi, hd in enumerate(hdacs):
        sub = ch[(ch["drug"] == dr) & (ch["hdac"] == hd)]
        if sub.empty: continue
        ki = sub[sub["type"] == "Ki"]
        row = ki.iloc[0] if len(ki) else sub.iloc[0]
        val = float(row["median_all_nM"])
        mat[di, hi] = 9.0 - np.log10(max(val, 0.1))
        txt_mat[di][hi] = str(row["display_nM"])
im = axA.imshow(np.ma.masked_invalid(mat), cmap="YlOrRd", vmin=4.5, vmax=9.2, aspect="auto")
for di in range(len(drugs)):
    for hi in range(len(hdacs)):
        if txt_mat[di][hi]:
            v = mat[di, hi]
            axA.text(hi, di, txt_mat[di][hi], ha="center", va="center", fontsize=4.6,
                     color="white" if v > 7.6 else "#111111")
        else:
            axA.text(hi, di, "·", ha="center", va="center", fontsize=6, color="#AAAAAA")
axA.set_xticks(range(len(hdacs))); axA.set_xticklabels(hdacs, rotation=45, ha="right", fontsize=6.0)
axA.set_yticks(range(len(drugs))); axA.set_yticklabels(drugs, fontsize=6.4)
cbar = plt.colorbar(im, ax=axA, fraction=0.042, pad=0.03)
cbar.set_label("pKi/pIC50 (823 dedup biochem nM; '>' censored)", fontsize=5.6)
axA.set_title("a  ChEMBL HDAC1-11 biochem potency (823 dedup assays)", loc="left", fontweight="bold", pad=8)

# Panel b: Cleaned Broad DepMap Visceral Simple-Epithelial Dependency (n=378 lines, urothelial bladder & SCCOHT excluded!)
axB = fig.add_subplot(gs[0, 1])
top_neg = dm.sort_values("visc_linadj_rho").head(8)
top_pos = dm.sort_values("visc_linadj_rho", ascending=False).head(3)
hd_ex = dm[dm["gene"].isin(["HDAC6", "HDAC7"])]
sel_dm = pd.concat([top_neg, hd_ex, top_pos]).drop_duplicates("gene").sort_values("visc_linadj_rho")
y_b = np.arange(len(sel_dm))
for yi, (_, rw) in zip(y_b, sel_dm.iterrows()):
    r_v, q_v = float(rw["visc_linadj_rho"]), float(rw["visc_linadj_q_bh42"])
    sig = q_v < 0.05
    clr = "#D55E00" if (sig and r_v < 0) else ("#0072B2" if (sig and r_v > 0) else "#999999")
    axB.hlines(yi, 0, r_v, color=clr, lw=2.0 if sig else 1.4, alpha=0.88)
    axB.scatter([r_v], [yi], s=32 if sig else 22, color=clr, edgecolors="#111111", lw=0.45, zorder=4)
    lbl_t = f"q={q_v:.1e}" if q_v < 0.001 else f"q={q_v:.3f}"
    dx = -0.012 if r_v < 0 else 0.012
    axB.text(r_v + dx, yi, lbl_t, va="center", ha="right" if r_v < 0 else "left", fontsize=5.0,
             fontweight="bold" if sig else "normal", color="#8B0000" if (sig and r_v < 0) else ("#003366" if (sig and r_v > 0) else "#666666"))
axB.axvline(0, color="#222222", lw=0.8, ls="--")
axB.text(0.98, 0.04, "Viability (n=378 visceral simple-epi):\nHDAC6 +0.032 (0.0% lethal)\nHDAC7 -0.158 (5.0% lethal)\nHDAC3 -1.212 (98.7% lethal)\nXPO1 -2.148 (100% lethal)\nITGA3 visc. interaction p=0.023",
         transform=axB.transAxes, ha="right", va="bottom", fontsize=4.8, bbox=dict(boxstyle="round,pad=0.20", fc="#FFFDF7", ec="#BBBBBB", lw=0.6))
axB.set_yticks(y_b); axB.set_yticklabels(sel_dm["gene"], fontsize=6.2, fontstyle="italic", fontweight="bold")
axB.set_xlim(-0.42, 0.45); axB.set_xlabel("Lineage-adjusted ρ vs 58-UP (42-gene BH-FDR q)")
axB.set_title("b  DepMap strict visceral dependency (n=378 lines)", loc="left", fontweight="bold", pad=8)

# Panel c: Descriptive HCT 116 6h dTAGv1 Class I Complex Degradation (Explicitly printing BOTH mean & median!)
axC = fig.add_subplot(gs[0, 2])
ord_h = ["MTA2_dTAGv1_6h_vs_DMSO", "LSD1_dTAGv1_6h_vs_DMSO", "HDAC3_dTAGv1_6h_vs_DMSO", "MIER1_dTAGv1_6h_vs_DMSO", "SIN3A_dTAGv1_6h_vs_DMSO"]
lbl_h = ["MTA2 (NuRD)\n6h dTAG", "LSD1 (CoREST)\n6h dTAG", "HDAC3 (NCoR)\n6h dTAG", "MIER1\n6h dTAG", "SIN3A (Sin3)\n6h dTAG"]
sub_h = hct.set_index("perturbation").loc[ord_h]
y_c = np.arange(len(ord_h))[::-1]
for yi, (_, rw) in zip(y_c, sub_h.iterrows()):
    med_v, mean_v = float(rw["up_med_lfc"]), float(rw["up_mean_lfc"])
    clr = "#D55E00" if mean_v > 0.05 else ("#0072B2" if mean_v < -0.05 else "#888888")
    axC.hlines(yi, 0, mean_v, color=clr, lw=2.2, alpha=0.85)
    axC.scatter([mean_v], [yi], s=38, color=clr, edgecolors="#111111", lw=0.5, zorder=4, label="58-UP mean LFC" if yi == 4 else "")
    axC.scatter([med_v], [yi], s=28, facecolors="white", edgecolors="#111111", lw=0.9, marker="D", zorder=5, label="58-UP median LFC" if yi == 4 else "")
    pos_x = max(mean_v, med_v) + 0.015 if mean_v >= 0 else min(mean_v, med_v) - 0.015
    axC.text(pos_x, yi, f"mean {mean_v:+.2f} | med {med_v:+.2f}\n({rw['up_pct_pos']:.0f}%+)", va="center", ha="left" if mean_v >= 0 else "right", fontsize=4.7)
axC.axvline(0, color="#222222", lw=0.8, ls="--")
axC.text(0.97, 0.04, "GSE302383 (HCT 116, n=3/arm, DESeq2):\nDescriptive only (no inferential p on n=3)\nCoREST/NuRD rise vs Sin3A mean shift\n(SIN3A median -0.07, Attr4 -0.04)",
         transform=axC.transAxes, ha="right", va="bottom", fontsize=4.7, bbox=dict(boxstyle="round,pad=0.20", fc="#FFFDF7", ec="#BBBBBB", lw=0.6))
axC.set_yticks(y_c); axC.set_yticklabels(lbl_h, fontsize=6.0)
axC.set_xlim(-0.42, 0.44); axC.set_xlabel("58-UP log2FC (6h dTAGv1 vs DMSO)")
axC.legend(loc="upper left", frameon=True, fontsize=5.1)
axC.set_title("c  HCT 116 Class I complex kinetics (n=3)", loc="left", fontweight="bold", pad=8)

save_clean_600dpi(fig, "Supplementary_Figure5_ChEMBL_DepMap_GEO_HDAC_Validation")
