import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image

BASE = r".\results"
FIG_DIR = r".\figures_v3"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.2,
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

# ==================== EXTENDED DATA FIGURE 3: LIS-NICHEDE GENE-BY-GENE SPILLOVER AUDIT ====================
lis = pd.read_csv(os.path.join(BASE, "stage13_lis_nichede_benchmark", "lis_nichede_2organ_subcellular_benchmark.csv"))
fig3 = plt.figure(figsize=(13.2, 5.2))
gs3 = GridSpec(1, 2, figure=fig3, wspace=0.35)

# Panel a: Kidney Disease (HK2844, 119 FOVs) Naive vs LIS-NicheDE -log10(p) across 18 Targets + 10 Stromal NegCtrls
ax3a = fig3.add_subplot(gs3[0])
kd_m1 = lis[(lis["organ"] == "Kidney_CosMx_HK2844") & (lis["method"] == "M1_Naive_AllEpi")].set_index("gene")
kd_m3 = lis[(lis["organ"] == "Kidney_CosMx_HK2844") & (lis["method"] == "M3_LIS_NicheDE")].set_index("gene")
common_k = kd_m1.index.intersection(kd_m3.index)
x_m1 = -np.log10(np.clip(kd_m1.loc[common_k, "wilcoxon_p"], 1e-20, 1.0)) * np.sign(kd_m1.loc[common_k, "delta_med"])
y_m3 = -np.log10(np.clip(kd_m3.loc[common_k, "wilcoxon_p"], 1e-20, 1.0)) * np.sign(kd_m3.loc[common_k, "delta_med"])
is_str = kd_m1.loc[common_k, "gene_class"] == "Stromal_Spillover_NegCtrl"
ax3a.scatter(x_m1[is_str], y_m3[is_str], s=36, c="#D55E00", marker="X", edgecolors="#111111", lw=0.4, label="Stromal spillover neg. ctrl (n=10)")
ax3a.scatter(x_m1[~is_str], y_m3[~is_str], s=34, c="#0072B2", marker="o", edgecolors="#111111", lw=0.4, label="Epithelial attractor target (n=18)")
ax3a.axhline(1.301, color="#0072B2", lw=0.7, ls="--"); ax3a.axvline(1.301, color="#D55E00", lw=0.7, ls="--")
for g in ["ANXA1", "ITGB4", "MMP7", "ITGB6", "ITGAV", "COL1A1", "DCN", "LUM", "VIM"]:
    if g in common_k:
        ax3a.annotate(g, (x_m1[g], y_m3[g]), xytext=(4, 4 if y_m3[g] > 0.5 else -9), textcoords="offset points",
                      fontsize=5.8, fontstyle="italic", fontweight="bold" if g in ("ANXA1", "ITGB6", "MMP7", "COL1A1") else "normal")
ax3a.set_xlabel(r"Naive All-Epi signed $-\log_{10}(p)$"); ax3a.set_ylabel(r"LIS-NicheDE signed $-\log_{10}(p)$")
ax3a.legend(loc="upper left", fontsize=6.0, frameon=True)
ax3a.set_title("a  Kidney CosMx Disease (HK2844): Naive vs. LIS-NicheDE", loc="left", fontweight="bold", pad=6)

# Panel b: Epi-to-Fibroblast specificity ratio across Kidney CosMx genes showing spillover gate (ratio >= 1.0)
ax3b = fig3.add_subplot(gs3[1])
ratios = kd_m3[["gene_class", "epi_to_fibro_ratio", "wilcoxon_p"]].copy()
ratios["log2_r"] = np.log2(np.clip(ratios["epi_to_fibro_ratio"], 0.01, 32.0))
ratios = ratios.sort_values("log2_r", ascending=True)
yr = np.arange(len(ratios))
cr = ["#D55E00" if gc == "Stromal_Spillover_NegCtrl" else ("#0072B2" if pv < 0.05 else "#888888") for gc, pv in zip(ratios["gene_class"], ratios["wilcoxon_p"])]
ax3b.axvline(0, color="#111111", lw=1.0, ls="--")
ax3b.hlines(yr, 0, ratios["log2_r"], color=cr, lw=1.4)
ax3b.scatter(ratios["log2_r"], yr, s=22, c=cr, edgecolors="#222222", lw=0.35, zorder=4)
ax3b.set_yticks(yr); ax3b.set_yticklabels(ratios.index, fontsize=5.3, fontstyle="italic")
ax3b.scatter([], [], s=20, c="#0072B2", label="Retained target (p<0.05)"); ax3b.scatter([], [], s=20, c="#888888", label="Non-sig / gated target"); ax3b.scatter([], [], s=20, c="#D55E00", label="Stromal neg. ctrl (gated)")
ax3b.legend(loc="lower right", fontsize=5.5, frameon=True)
ax3b.set_xlabel(r"$\log_2$(Epithelial / Fibroblast mean expression ratio) [Gate = 0]")
ax3b.set_title("b  Empirical compartment-specificity spillover gate", loc="left", fontweight="bold", pad=6)
save_clean_600dpi(fig3, "ExtendedData_Figure3_LISNicheDE_Gene_Audit")

# ==================== EXTENDED DATA FIGURE 4: KANG 2024 PAIRED PATIENTS & SWITCH EXPRESSION ====================
kang_d = pd.read_csv(os.path.join(BASE, "stage13_kang2024_30cancers", "kang2024_104cohorts_donor_pseudobulk.csv"))
sw_k = pd.read_csv(os.path.join(BASE, "stage14_hdac7_wdr5_escrt_deepdive", "layer6_kang2024_hdac7_wdr5_xpo1_escrt.csv"))

fig4 = plt.figure(figsize=(13.2, 5.0))
gs4 = GridSpec(1, 2, figure=fig4, width_ratios=[1.15, 1.0], wspace=0.34)

# Panel a: Paired Tumor-vs-Normal Epithelium Slopes in CRC (20/20), LC (19/20), RCC (10/11)
ax4a = fig4.add_subplot(gs4[0])
nor_all = kang_d[kang_d["state_arm"] == "Normal_Epi"]
pair_cancers = [("CRC", "Colon", "#D55E00", 0.0), ("LC", "Lung", "#E69F00", 2.2), ("RCC", "Kidney", "#0072B2", 4.4)]
for ct, org, clr, x0 in pair_cancers:
    m_df = kang_d[(kang_d["cancer_type"] == ct) & (kang_d["state_arm"] == "Malignant_CNVpos_Epi")].groupby("patient")["attr_score"].mean()
    n_df = nor_all[nor_all["organ_origin"] == org].groupby("patient")["attr_score"].mean()
    cp = sorted(set(m_df.index) & set(n_df.index))
    for pt in cp:
        ax4a.plot([x0, x0 + 1.0], [n_df[pt], m_df[pt]], color=clr, alpha=0.55, lw=1.0)
    ax4a.scatter(np.full(len(cp), x0), n_df.loc[cp], s=18, c="#777777", edgecolors="#222222", lw=0.35, zorder=4)
    ax4a.scatter(np.full(len(cp), x0 + 1.0), m_df.loc[cp], s=22, c=clr, edgecolors="#222222", lw=0.35, zorder=4)
    npos = int((m_df.loc[cp] > n_df.loc[cp]).sum())
    ax4a.text(x0 + 0.5, 0.72, f"{ct}\n{npos}/{len(cp)} ({npos/len(cp)*100:.0f}%+)", ha="center", fontsize=6.6, fontweight="bold", color=clr)
ax4a.set_xticks([0, 1, 2.2, 3.2, 4.4, 5.4])
ax4a.set_xticklabels(["Norm", "Malig", "Norm", "Malig", "Norm", "Malig"], fontsize=6.8)
ax4a.set_ylim(-0.96, 0.85); ax4a.set_ylabel("Patient epithelial Attr4 score (paired)")
ax4a.set_title("a  Within-patient paired normal vs. CNV+ malignant epithelium", loc="left", fontweight="bold", pad=6)

# Panel b: Single-Cell Differential Expression Heatmap of HDAC7, XPO1, WDR5, ESCRT across 11 Cancers
ax4b = fig4.add_subplot(gs4[1])
mat4 = sw_k[["expr_HDAC7_delta", "expr_XPO1_delta", "expr_WDR5_delta", "escrt_score_delta"]].values
pmat4 = sw_k[["expr_HDAC7_p", "expr_XPO1_p", "expr_WDR5_p", "escrt_score_p"]].values
im4 = ax4b.imshow(mat4, cmap="RdBu_r", vmin=-0.30, vmax=0.30, aspect="auto")
for r_i in range(mat4.shape[0]):
    for c_i in range(mat4.shape[1]):
        v, pv = mat4[r_i, c_i], pmat4[r_i, c_i]
        st = "*" if pv < 0.05 else ""
        ax4b.text(c_i, r_i, f"{v:+.2f}{st}", ha="center", va="center", fontsize=5.8, color="white" if abs(v) > 0.18 else "#111111")
ax4b.axhline(6.5, color="#111111", lw=1.2, ls="--")
ax4b.set_xticks(range(4)); ax4b.set_xticklabels(["HDAC7", "XPO1", "WDR5", "ESCRT"], fontsize=7.0, fontstyle="italic", fontweight="bold")
ax4b.set_yticks(range(len(sw_k))); ax4b.set_yticklabels([f"{r['cancer']} ({int(r['n_malig'])}/{int(r['n_norm'])})" for _, r in sw_k.iterrows()], fontsize=6.4)
cb4 = fig4.colorbar(im4, ax=ax4b, fraction=0.04, pad=0.02); cb4.set_label("Malig - Norm Δexpr", fontsize=6.5)
ax4b.set_title("b  Switch & brake expression across 11 single-cell cancer types", loc="left", fontweight="bold", pad=6)
save_clean_600dpi(fig4, "ExtendedData_Figure4_Kang2024_Paired_and_Switches")
