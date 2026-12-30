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
os.makedirs(FIG_DIR, exist_ok=True); os.makedirs(S18, exist_ok=True)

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

# === SUPPLEMENTARY FIGURE 1 (Fixed: NO p-val on n<=3 MoA; fixed Proteasome inh. typo; export SF1c!) ===
moa = pd.read_csv(os.path.join(BASE, "stage15_v31_repairs", "tahoe100m_v31_clean_moa_dedup.csv"))
vm = pd.read_csv(os.path.join(BASE, "stage15_v31_repairs", "tahoe100m_v31_clean_379drugs_visceral.csv"))
drv = pd.read_csv(os.path.join(BASE, "stage13_autodl_results", "tahoe100m_oncogenic_driver_locking.csv"))
tah_c = pd.read_csv(os.path.join(BASE, "stage15_v31_repairs", "tahoe100m_v31_clean_cell_drug.csv"))

fig1 = plt.figure(figsize=(13.6, 5.0))
gs1 = GridSpec(1, 3, figure=fig1, wspace=0.44)
ax1a = fig1.add_subplot(gs1[0])
moa_top = moa.sort_values("med_up_stat").head(8).reset_index(drop=True)
vm["base_api"] = vm["drug"].str.replace(r"\s*\(.*?\)", "", regex=True).str.replace(r"\s+(hydrochloride|citrate|mesylate|maleate|sodium|propionate|phosphate|sulfate)$", "", regex=True, case=False).str.strip()
vm_api = vm.sort_values("vis_med_up_stat").drop_duplicates("base_api")
for idx, r in moa_top.iterrows():
    vals = vm_api[vm_api["moa_fine"] == r["moa_fine"]]["vis_med_up_stat"].dropna().values
    small_n = int(r["n_apis"]) <= 3
    clr = "#D55E00" if (not small_n and r["mwu_p"] < 0.05) else "#777777"
    ax1a.boxplot([vals], positions=[idx], vert=False, widths=0.48, patch_artist=True, showfliers=False,
                 medianprops=dict(color="#111111", lw=1.2), boxprops=dict(facecolor=clr, alpha=0.35, lw=0.7),
                 whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    ax1a.scatter(vals, idx + det_jitter(len(vals), 0.14), s=14, c=clr, edgecolors="#222222", lw=0.3, zorder=4)
    lbl_p = "n≤3 desc." if small_n else f"p={r['mwu_p']:.3f}\n(q={r['fdr']:.2f})"
    ax1a.text(0.42, idx, lbl_p, va="center", ha="left", fontsize=5.1, color="#8B0000" if (not small_n and r["mwu_p"] < 0.05) else "#444444")
ax1a.axvline(0, color="#222222", lw=0.7, ls=":")
ax1a.set_yticks(range(len(moa_top)))
ax1a.set_yticklabels([f"{r['moa_fine'].replace('inhibitor','inhib.').replace('agonist','agon.')} (n={int(r['n_apis'])})" for _, r in moa_top.iterrows()], fontsize=5.7)
ax1a.invert_yaxis(); ax1a.set_xlim(-3.9, 1.35); ax1a.set_xlabel("Visceral 58-UP stat (individual unique APIs)")
ax1a.set_title("a  Deduplicated MoA enrichment (Tahoe-100M)", loc="left", fontweight="bold", pad=6)

ax1b = fig1.add_subplot(gs1[1])
drv_s = drv.sort_values("mwu_p_top10").reset_index(drop=True)
y1b = np.arange(len(drv_s))
ax1b.scatter(drv_s["top10_mut_med"], y1b, s=34, c="#D55E00", marker="s", edgecolors="#222222", lw=0.4, label="Driver-mutant median")
ax1b.scatter(drv_s["top10_wt_med"], y1b, s=34, c="#0072B2", marker="o", edgecolors="#222222", lw=0.4, label="Wild-type median")
for idx, r in drv_s.iterrows():
    ax1b.plot([r["top10_mut_med"], r["top10_wt_med"]], [idx, idx], color="#555555", lw=1.0)
    ax1b.text(-0.56, idx, f"p={r['mwu_p_top10']:.2f}", va="center", ha="left", fontsize=5.6)
ax1b.set_yticks(y1b); ax1b.set_yticklabels([f"{r['driver']} ({int(r['n_mut_lines'])}/{int(r['n_wt_lines'])})" for _, r in drv_s.iterrows()], fontsize=6.2, fontstyle="italic")
ax1b.invert_yaxis(); ax1b.set_xlim(-1.42, -0.34); ax1b.set_ylim(len(drv_s) - 0.3, -1.35)
ax1b.set_xlabel("Top-10 suppressor median 58-UP stat")
ax1b.legend(loc="upper center", bbox_to_anchor=(0.45, 0.99), ncol=2, fontsize=5.4, frameon=True, handletextpad=0.25, columnspacing=0.6)
ax1b.set_title("b  Mutation-agnostic reversibility (all p >= 0.11)", loc="left", fontweight="bold", pad=6)

ax1c = fig1.add_subplot(gs1[2])
hpne = tah_c[tah_c["cell_name"].str.contains("HPNE", case=False, na=False)].sort_values("med_up_stat").head(10).reset_index(drop=True)
hpne.to_csv(os.path.join(S18, "sf1c_hpne_top10.csv"), index=False)
y1c = np.arange(len(hpne))
c1c = ["#0072B2" if d in ("Panobinostat", "Belinostat") else ("#7B68EE" if "Bortezomib" in d or "Ixazomib" in d else "#009E73") for d in hpne["drug"]]
ax1c.axvline(0, color="#222222", lw=0.7, ls=":")
ax1c.hlines(y1c, 0, hpne["med_up_stat"], color=c1c, lw=2.0)
ax1c.scatter(hpne["med_up_stat"], y1c, s=32, c=c1c, edgecolors="#222222", lw=0.4, zorder=4)
for idx, r in hpne.iterrows():
    ax1c.text(r["med_up_stat"] - 0.03, idx, f"{r['med_up_stat']:.2f}", va="center", ha="right", fontsize=5.7)
ax1c.scatter([], [], s=24, c="#0072B2", label="Pan-HDACi"); ax1c.scatter([], [], s=24, c="#7B68EE", label="Proteasome inh."); ax1c.scatter([], [], s=24, c="#009E73", label="Other MoA")
ax1c.legend(loc="lower left", fontsize=5.4, frameon=True)
ax1c.set_yticks(y1c); ax1c.set_yticklabels([r["drug"][:18] for _, r in hpne.iterrows()], fontsize=6.2)
ax1c.invert_yaxis(); ax1c.set_xlim(-1.82, 0.15); ax1c.set_xlabel("hTERT-HPNE 58-UP statistic")
ax1c.set_title("c  Non-malignant hTERT-HPNE top suppressors", loc="left", fontweight="bold", pad=6)
save_clean_600dpi(fig1, "Supplementary_Figure1_Tahoe_MoA_Drivers_HPNE")

# === SUPPLEMENTARY FIGURE 2 (Fixed SF2c annotation matching v4.3 deduplicated ChEMBL & Sin3A vs CoREST/NuRD!) ===
cg_g = pd.read_csv(os.path.join(BASE, "stage13_autodl_results", "cellgemma_gene_kd_results.csv"))
cg_d = pd.read_csv(os.path.join(BASE, "stage13_autodl_results", "cellgemma_drug_results.csv"))
t1 = pd.read_csv(os.path.join(BASE, "stage13_autodl_results", "tahoe_part1_0_512.csv"))
t2 = pd.read_csv(os.path.join(BASE, "stage13_autodl_results", "tahoe_part2_513_1025.csv"))
tall = pd.concat([t1, t2], ignore_index=True).drop_duplicates(subset=["plate", "cell_name", "drug", "conc"]).copy()
line_org = tah_c[["cell_name", "strict_visceral_simple"]].drop_duplicates().set_index("cell_name")["strict_visceral_simple"]
tall["strict_vis"] = tall["cell_name"].map(line_org)

fig2 = plt.figure(figsize=(13.6, 5.0))
gs2 = GridSpec(1, 3, figure=fig2, wspace=0.40)
ax2a = fig2.add_subplot(gs2[0])
gk = cg_g[cg_g["context"] == "k562"].sort_values("vote_attr_z", ascending=False).reset_index(drop=True)
y2a = np.arange(len(gk))
c2a = ["#D55E00" if ("ESCRT" in c or "ELOB" in p or "YTHDC1" in p or "CCT" in p) else ("#CC79A7" if "Proteasome" in c or "SRP68" in p else ("#777777" if "GAPDH" in p else "#0072B2")) for p, c in zip(gk["perturbation"], gk["category"])]
ax2a.axvline(0, color="#222222", lw=0.7, ls=":")
ax2a.hlines(y2a, 0, gk["vote_attr_z"], color=c2a, lw=1.8); ax2a.scatter(gk["vote_attr_z"], y2a, s=26, c=c2a, edgecolors="#222222", lw=0.35, zorder=4)
ax2a.scatter([], [], s=22, c="#D55E00", label="Concordant brake"); ax2a.scatter([], [], s=22, c="#CC79A7", label="Inverted suppressor (k562)"); ax2a.scatter([], [], s=22, c="#0072B2", label="Other / HDAC7 / XPO1")
ax2a.legend(loc="lower right", fontsize=5.1, frameon=True); ax2a.set_yticks(y2a); ax2a.set_yticklabels(gk["perturbation"], fontsize=5.7, fontstyle="italic")
ax2a.invert_yaxis(); ax2a.set_xlabel("CellGemma Stage-1 vote Z (k562)"); ax2a.set_title("a  CellGemma 8B genetic KD & sign inversions", loc="left", fontweight="bold", pad=6)

ax2b = fig2.add_subplot(gs2[1])
dt = cg_d[cg_d["context"] == "tahoe"].sort_values("vote_attr_z").head(14).reset_index(drop=True)
asp = cg_d[(cg_d["context"] == "tahoe") & (cg_d["perturbation"].isin(["Aspirin", "Bortezomib"]))]
dt = pd.concat([dt, asp]).drop_duplicates("perturbation").sort_values("vote_attr_z").reset_index(drop=True)
y2b = np.arange(len(dt))
c2b = ["#0072B2" if v < -2 else ("#D55E00" if v > 0.5 else "#777777") for v in dt["vote_attr_z"]]
ax2b.axvline(0, color="#222222", lw=0.7, ls=":")
ax2b.hlines(y2b, 0, dt["vote_attr_z"], color=c2b, lw=1.8); ax2b.scatter(dt["vote_attr_z"], y2b, s=26, c=c2b, edgecolors="#222222", lw=0.35, zorder=4)
ax2b.set_yticks(y2b); ax2b.set_yticklabels(dt["perturbation"], fontsize=5.7); ax2b.invert_yaxis(); ax2b.set_xlabel("CellGemma Stage-1 vote Z (tahoe)")
ax2b.set_title("b  CellGemma 8B drug audit (OOD/isoform limits)", loc="left", fontweight="bold", pad=6)

ax2c = fig2.add_subplot(gs2[2])
doses = [0.05, 0.5, 5.0]
for dr, clr, off in [("Panobinostat", "#0072B2", -0.22), ("Belinostat", "#56B4E9", 0.0), ("Tucidinostat", "#D55E00", 0.22)]:
    meds = []
    for xi, cc in enumerate(doses):
        vals = tall[(tall["strict_vis"] == True) & (tall["drug"] == dr) & (np.isclose(tall["conc"], cc))]["med_up_stat"].dropna().values
        pos = xi + off
        ax2c.boxplot([vals], positions=[pos], widths=0.18, patch_artist=True, showfliers=False,
                     medianprops=dict(color="#111111", lw=1.1), boxprops=dict(facecolor=clr, alpha=0.45, lw=0.7),
                     whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
        ax2c.scatter(pos + det_jitter(len(vals), 0.05), vals, s=7, c=clr, alpha=0.72, edgecolors="none")
        meds.append(np.median(vals))
    ax2c.plot([0 + off, 1 + off, 2 + off], meds, color=clr, lw=1.5, marker="o", ms=3.5, label=dr)
ax2c.axhline(0, color="#222222", lw=0.7, ls=":")
ax2c.text(0.03, 0.04, "50 nM split (Pano -0.92, Belin -0.45 vs Tucid):\nDiverges on class IIb/IV (HDAC6/8/11) &\nSin3A vs CoREST/NuRD Class I kinetics",
          transform=ax2c.transAxes, va="bottom", fontsize=5.1, bbox=dict(boxstyle="round,pad=0.22", fc="#FFFDF7", ec="#BBBBBB"))
ax2c.set_xticks([0, 1, 2]); ax2c.set_xticklabels(["50 nM", "500 nM", "5 μM"], fontsize=7.0)
ax2c.set_ylim(-6.5, 2.8); ax2c.set_ylabel("Visceral 58-UP statistic (n=30-31 lines)")
ax2c.legend(loc="upper left", fontsize=5.6, frameon=True)
ax2c.set_title("c  HDACi dose-response (50 nM scaffold split)", loc="left", fontweight="bold", pad=6)
save_clean_600dpi(fig2, "Supplementary_Figure2_CellGemma_and_HDAC_DoseResponse")

# === SUPPLEMENTARY FIGURE 3 (Fixed label crowding on LUM/COL1A1/DCN!) ===
lis = pd.read_csv(os.path.join(BASE, "stage13_lis_nichede_benchmark", "lis_nichede_2organ_subcellular_benchmark.csv"))
fig3 = plt.figure(figsize=(13.2, 5.2))
gs3 = GridSpec(1, 2, figure=fig3, wspace=0.35)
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
offs_3a = {"ANXA1": (4, 5), "ITGB4": (4, 5), "MMP7": (4, 5), "ITGB6": (4, 5), "ITGAV": (4, -10),
           "COL1A1": (-28, 8), "DCN": (-18, -11), "LUM": (5, 7), "VIM": (5, -10)}
for g, (ox, oy) in offs_3a.items():
    if g in common_k:
        ax3a.annotate(g, (x_m1[g], y_m3[g]), xytext=(ox, oy), textcoords="offset points", fontsize=5.7, fontstyle="italic",
                      fontweight="bold" if g in ("ANXA1", "ITGB6", "MMP7", "COL1A1") else "normal",
                      arrowprops=dict(arrowstyle="-", lw=0.35, color="#666666"))
ax3a.set_xlabel(r"Naive All-Epi signed $-\log_{10}(p)$"); ax3a.set_ylabel(r"LIS-NicheDE signed $-\log_{10}(p)$")
ax3a.legend(loc="upper left", fontsize=6.0, frameon=True); ax3a.set_title("a  Kidney CosMx Disease (HK2844): Naive vs. LIS-NicheDE", loc="left", fontweight="bold", pad=6)

ax3b = fig3.add_subplot(gs3[1])
ratios = kd_m3[["gene_class", "epi_to_fibro_ratio", "wilcoxon_p"]].copy()
ratios["log2_r"] = np.log2(np.clip(ratios["epi_to_fibro_ratio"], 0.01, 32.0))
ratios = ratios.sort_values("log2_r", ascending=True)
yr = np.arange(len(ratios))
cr = ["#D55E00" if gc == "Stromal_Spillover_NegCtrl" else ("#0072B2" if pv < 0.05 else "#888888") for gc, pv in zip(ratios["gene_class"], ratios["wilcoxon_p"])]
ax3b.axvline(0, color="#111111", lw=1.0, ls="--"); ax3b.hlines(yr, 0, ratios["log2_r"], color=cr, lw=1.4)
ax3b.scatter(ratios["log2_r"], yr, s=22, c=cr, edgecolors="#222222", lw=0.35, zorder=4)
ax3b.set_yticks(yr); ax3b.set_yticklabels(ratios.index, fontsize=5.3, fontstyle="italic")
ax3b.scatter([], [], s=20, c="#0072B2", label="Retained target (p<0.05)"); ax3b.scatter([], [], s=20, c="#888888", label="Non-sig / gated target"); ax3b.scatter([], [], s=20, c="#D55E00", label="Stromal neg. ctrl (gated)")
ax3b.legend(loc="lower right", fontsize=5.5, frameon=True); ax3b.set_xlabel(r"$\log_2$(Epithelial / Fibroblast mean expression ratio) [Gate = 0]")
ax3b.set_title("b  Empirical compartment-specificity spillover gate", loc="left", fontweight="bold", pad=6)
save_clean_600dpi(fig3, "Supplementary_Figure3_LISNicheDE_Gene_Audit")

# === SUPPLEMENTARY FIGURE 4 (Fixed: NO * stars on CHOL 19/3 n<=3 arm; export SF4a CSV!) ===
kang_d = pd.read_csv(os.path.join(BASE, "stage13_kang2024_30cancers", "kang2024_104cohorts_donor_pseudobulk.csv"))
sw_k = pd.read_csv(os.path.join(BASE, "stage14_hdac7_wdr5_escrt_deepdive", "layer6_kang2024_hdac7_wdr5_xpo1_escrt.csv"))
fig4 = plt.figure(figsize=(13.2, 5.0))
gs4 = GridSpec(1, 2, figure=fig4, width_ratios=[1.15, 1.0], wspace=0.34)
ax4a = fig4.add_subplot(gs4[0])
nor_all = kang_d[kang_d["state_arm"] == "Normal_Epi"]
sf4a_rows = []
for ct, org, clr, x0 in [("CRC", "Colon", "#D55E00", 0.0), ("LC", "Lung", "#E69F00", 2.2), ("RCC", "Kidney", "#0072B2", 4.4)]:
    m_df = kang_d[(kang_d["cancer_type"] == ct) & (kang_d["state_arm"] == "Malignant_CNVpos_Epi")].groupby("patient")["attr_score"].mean()
    n_df = nor_all[nor_all["organ_origin"] == org].groupby("patient")["attr_score"].mean()
    cp = sorted(set(m_df.index) & set(n_df.index))
    for pt in cp:
        ax4a.plot([x0, x0 + 1.0], [n_df[pt], m_df[pt]], color=clr, alpha=0.55, lw=1.0)
        sf4a_rows.append({"cancer": ct, "patient": pt, "normal_attr4": float(n_df[pt]), "malignant_attr4": float(m_df[pt]), "delta": float(m_df[pt] - n_df[pt])})
    ax4a.scatter(np.full(len(cp), x0), n_df.loc[cp], s=18, c="#777777", edgecolors="#222222", lw=0.35, zorder=4)
    ax4a.scatter(np.full(len(cp), x0 + 1.0), m_df.loc[cp], s=22, c=clr, edgecolors="#222222", lw=0.35, zorder=4)
    npos = int((m_df.loc[cp] > n_df.loc[cp]).sum())
    ax4a.text(x0 + 0.5, 0.72, f"{ct}\n{npos}/{len(cp)} ({npos/len(cp)*100:.0f}%+)", ha="center", fontsize=6.6, fontweight="bold", color=clr)
pd.DataFrame(sf4a_rows).to_csv(os.path.join(S18, "sf4a_paired_crc_lc_rcc.csv"), index=False)
ax4a.set_xticks([0, 1, 2.2, 3.2, 4.4, 5.4]); ax4a.set_xticklabels(["Norm", "Malig", "Norm", "Malig", "Norm", "Malig"], fontsize=6.8)
ax4a.set_ylim(-0.96, 0.85); ax4a.set_ylabel("Patient epithelial Attr4 score (paired)")
ax4a.set_title("a  Within-patient paired normal vs. CNV+ malignant epithelium", loc="left", fontweight="bold", pad=6)

ax4b = fig4.add_subplot(gs4[1])
mat4 = sw_k[["expr_HDAC7_delta", "expr_XPO1_delta", "expr_WDR5_delta", "escrt_score_delta"]].values
pmat4 = sw_k[["expr_HDAC7_p", "expr_XPO1_p", "expr_WDR5_p", "escrt_score_p"]].values
im4 = ax4b.imshow(mat4, cmap="RdBu_r", vmin=-0.30, vmax=0.30, aspect="auto")
for r_i, (_, row_k) in enumerate(sw_k.iterrows()):
    small_n = (int(row_k["n_malig"]) <= 3) or (int(row_k["n_norm"]) <= 3)
    for c_i in range(4):
        v, pv = mat4[r_i, c_i], pmat4[r_i, c_i]
        st = "" if small_n else ("*" if pv < 0.05 else "")
        ax4b.text(c_i, r_i, f"{v:+.2f}{st}", ha="center", va="center", fontsize=5.8, color="white" if abs(v) > 0.18 else "#111111")
ax4b.axhline(6.5, color="#111111", lw=1.2, ls="--")
ax4b.set_xticks(range(4)); ax4b.set_xticklabels(["HDAC7", "XPO1", "WDR5", "ESCRT"], fontsize=7.0, fontstyle="italic", fontweight="bold")
ax4b.set_yticks(range(len(sw_k)))
ax4b.set_yticklabels([f"{r['cancer']} ({int(r['n_malig'])}/{int(r['n_norm'])})" + (" desc." if min(int(r["n_malig"]), int(r["n_norm"])) <= 3 else "") for _, r in sw_k.iterrows()], fontsize=6.1)
cb4 = fig4.colorbar(im4, ax=ax4b, fraction=0.04, pad=0.02); cb4.set_label("Malig - Norm Δexpr (* p<0.05, n≥4)", fontsize=6.2)
ax4b.set_title("b  Switch & brake expression across 11 single-cell cancer types", loc="left", fontweight="bold", pad=6)
save_clean_600dpi(fig4, "Supplementary_Figure4_Kang2024_Paired_and_Switches")
