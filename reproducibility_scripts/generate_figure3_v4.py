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
os.makedirs(S18, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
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

ps = pd.read_csv(os.path.join(BASE, "stage15_v31_repairs", "perturbseq_v31_clean_4line_zscores.csv"))
ps_det = pd.read_csv(os.path.join(BASE, "stage14_hdac7_wdr5_escrt_deepdive", "layer7_crispri_switches_collapsed_named.csv"))
tah = pd.read_csv(os.path.join(BASE, "stage15_v31_repairs", "tahoe100m_v31_clean_379drugs_visceral.csv"))
tah_c = pd.read_csv(os.path.join(BASE, "stage15_v31_repairs", "tahoe100m_v31_clean_cell_drug.csv"))
tah_hm = pd.read_csv(os.path.join(BASE, "stage14_hdac7_wdr5_escrt_deepdive", "layer5_tahoe_hallmark_genes_and_lineage_selectivity.csv"))

fig = plt.figure(figsize=(13.6, 10.2))
gs = GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.12], height_ratios=[1.0, 1.05], wspace=0.34, hspace=0.40)

# Panel a: Clean 4-Line CRISPRi Perturb-seq
axA = fig.add_subplot(gs[0, 0])
ps_hr = ps.dropna(subset=["hepg2", "rpe1"]).copy()
br = (ps_hr["hepg2"] > 1.0) & (ps_hr["rpe1"] > 1.0)
sp = (ps_hr["hepg2"] < -1.0) & (ps_hr["rpe1"] < -1.0)
ot = ~(br | sp)
axA.scatter(ps_hr.loc[ot, "hepg2"], ps_hr.loc[ot, "rpe1"], s=8, c="#D3D3D3", alpha=0.55, edgecolors="none")
axA.scatter(ps_hr.loc[br, "hepg2"], ps_hr.loc[br, "rpe1"], s=28, c="#D55E00", alpha=0.9, edgecolors="#222222", lw=0.4, label=f"Conserved brakes (n={br.sum()})")
axA.scatter(ps_hr.loc[sp, "hepg2"], ps_hr.loc[sp, "rpe1"], s=28, c="#0072B2", alpha=0.9, edgecolors="#222222", lw=0.4, label=f"Conserved suppressors (n={sp.sum()})")
axA.axhline(1.0, color="#D55E00", lw=0.6, ls="--", alpha=0.5); axA.axvline(1.0, color="#D55E00", lw=0.6, ls="--", alpha=0.5)
axA.axhline(-1.0, color="#0072B2", lw=0.6, ls="--", alpha=0.5); axA.axvline(-1.0, color="#0072B2", lw=0.6, ls="--", alpha=0.5)
axA.axhline(0, color="#777777", lw=0.5, ls=":"); axA.axvline(0, color="#777777", lw=0.5, ls=":")
ann_ps = {
    "CHMP6": (4.05, 3.45), "ELOB": (0.85, 3.65), "UBAP1": (3.95, 2.35), "WDR5": (3.75, 1.35),
    "HDAC3": (0.25, 2.05), "YTHDC1": (1.55, 2.85), "CCT2": (3.55, 0.55),
    "HDAC7": (-2.45, 0.35), "PSMD14": (-4.45, -4.65), "XPO1": (-4.65, -1.35), "SRP68": (-0.65, -3.95),
}
for g, (tx, ty) in ann_ps.items():
    sub = ps_hr[ps_hr["gene"] == g]
    if sub.empty: continue
    x, y = float(sub["hepg2"].iloc[0]), float(sub["rpe1"].iloc[0])
    bold = g in ("CHMP6", "UBAP1", "WDR5", "HDAC3", "HDAC7", "ELOB", "XPO1", "PSMD14")
    clr = "#8B0000" if x > 0 else "#003366"
    axA.annotate(g, (x, y), xytext=(tx, ty), fontsize=6.3, fontstyle="italic", fontweight="bold" if bold else "normal",
                 color=clr, arrowprops=dict(arrowstyle="-", lw=0.45, color="#555555"))
axA.set_xlim(-5.2, 5.4); axA.set_ylim(-5.4, 4.3)
axA.set_xlabel("HepG2 CRISPRi attractor Z-score (n=1,045 shared KOs)"); axA.set_ylabel("RPE1 CRISPRi attractor Z-score")
axA.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.2)
axA.set_title("a  Conserved genetic brakes & suppressors (4-line Perturb-seq)", loc="left", fontweight="bold", pad=8)

# Panel b: FIXED K562 Z-score labels (-1.61 and +0.90 matching exact CSV and text!)
axB = fig.add_subplot(gs[0, 1])
sw_genes = ["CHMP6", "UBAP1", "ELOB", "WDR5", "CCT2", "XPO1", "PSMD14", "PSMC1", "SRP68"]
feat_cols = ["up_drop_top1", "HDAC7", "ITGAV", "ANXA5", "TPM1", "JUN", "DDIT3", "dn_mean"]
feat_lbls = ["UP (drop\ntop1)", "HDAC7", "ITGAV", "ANXA5", "TPM1", "JUN\n(AP-1)", "DDIT3\n(ISR)", "DN\nmetab."]
sub_h = ps_det[ps_det["cell_line"] == "hepg2"].set_index("gene").reindex(sw_genes)
ps_k562 = ps.set_index("gene")["k562"].to_dict()
mat_b = sub_h[feat_cols].values
imB = axB.imshow(mat_b, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
for r_i, g in enumerate(sw_genes):
    for c_i in range(len(feat_cols)):
        v = mat_b[r_i, c_i]
        if np.isfinite(v):
            axB.text(c_i, r_i, f"{v:+.2f}", ha="center", va="center", fontsize=5.8, color="white" if abs(v) > 0.36 else "#111111")
    npos = int(sub_h.loc[g, "n_up_pos"]) if np.isfinite(sub_h.loc[g, "n_up_pos"]) else 0
    tag = f"{npos}/11 UP+" if r_i < 5 else f"{11-npos}/11 UP-"
    if g in ("WDR5", "XPO1") and g in ps_k562:
        tag += f" (K562 {ps_k562[g]:+.2f})"
    axB.text(len(feat_cols) - 0.38, r_i, tag, va="center", ha="left", fontsize=5.8,
             fontweight="bold" if g in ("WDR5", "XPO1", "CHMP6", "ELOB") else "normal",
             color="#8B0000" if r_i < 5 else "#003366")
axB.axhline(4.5, color="#111111", lw=1.3, ls="--")
axB.set_xticks(range(len(feat_cols))); axB.set_xticklabels(feat_lbls, fontsize=6.4)
axB.set_yticks(range(len(sw_genes))); axB.set_yticklabels(sw_genes, fontsize=7.0, fontstyle="italic", fontweight="bold")
axB.set_xlim(-0.5, len(feat_cols) + 2.45)
cbB = fig.colorbar(imB, ax=axB, fraction=0.032, pad=0.02); cbB.set_label("HepG2 CRISPRi Δexpr", fontsize=6.6)
axB.set_title("b  Gene-level CRISPRi effects & non-epithelial sign reversal", loc="left", fontweight="bold", pad=8)

# Panel c: Full Tahoe-100M screen (with Daptomycin explicitly labeled!)
axC = fig.add_subplot(gs[1, 0])
tdf = tah.copy()
tdf["mlog10_fdr"] = -np.log10(np.clip(tdf["fdr_up"], 1e-10, 1.0))
nc_sup = (tdf["vis_med_up_stat"] < -0.25) & (tdf["fdr_up"] < 0.01) & (tdf["acute_cc_isr_neutral"] == True)
cy_sup = (tdf["vis_med_up_stat"] < -0.25) & (tdf["fdr_up"] < 0.01) & (tdf["acute_cc_isr_neutral"] == False)
ind = (tdf["vis_med_up_stat"] > 0.25) & (tdf["fdr_up"] < 0.01)
ns_t = ~(nc_sup | cy_sup | ind)
axC.scatter(tdf.loc[ns_t, "vis_med_up_stat"], tdf.loc[ns_t, "mlog10_fdr"], s=9, c="#CCCCCC", alpha=0.55, edgecolors="none")
axC.scatter(tdf.loc[nc_sup, "vis_med_up_stat"], tdf.loc[nc_sup, "mlog10_fdr"], s=28, c="#0072B2", alpha=0.92, edgecolors="#111111", lw=0.45, label="Acute CC/ISR-neutral suppressor")
axC.scatter(tdf.loc[cy_sup, "vis_med_up_stat"], tdf.loc[cy_sup, "mlog10_fdr"], s=24, c="#7B68EE", alpha=0.85, marker="^", edgecolors="#111111", lw=0.35, label="CC-arresting / ISR-elevating")
axC.scatter(tdf.loc[ind, "vis_med_up_stat"], tdf.loc[ind, "mlog10_fdr"], s=26, c="#D55E00", alpha=0.90, edgecolors="#111111", lw=0.4, label="58-UP inducer")
axC.axvline(0, color="#444444", lw=0.7, ls=":"); axC.axhline(2.0, color="#888888", lw=0.6, ls="--")
ann_t = {
    "Panobinostat": (-3.55, 7.20), "Belinostat": (-2.45, 7.05), "Bortezomib": (-2.15, 5.45),
    "Selinexor": (-1.85, 4.35), "Cobimetinib": (-1.75, 3.45), "Dexamethasone": (-1.70, 2.55),
    "Clobetasol propionate": (-1.95, 4.85), "Tucidinostat": (0.18, 7.25), "Daptomycin": (1.02, 5.75),
    "Rapamycin": (0.85, 4.25), "Trametinib (DMSO_TF solvate)": (-1.70, 1.55),
}
short_lbl = {"Clobetasol propionate": "Clobetasol (GR)", "Trametinib (DMSO_TF solvate)": "Trametinib (MEK)",
             "Tucidinostat": "Tucidinostat\n(Class-I HDACi)", "Panobinostat": "Panobinostat\n(Pan-HDACi)",
             "Belinostat": "Belinostat\n(Pan-HDACi)", "Daptomycin": "Daptomycin\n(top +inducer)"}
for dr, (tx, ty) in ann_t.items():
    sub = tdf[tdf["drug"] == dr]
    if sub.empty: continue
    x, y = float(sub["vis_med_up_stat"].iloc[0]), float(sub["mlog10_fdr"].iloc[0])
    bold = dr in ("Panobinostat", "Belinostat", "Tucidinostat")
    axC.annotate(short_lbl.get(dr, dr), (x, y), xytext=(tx, ty), fontsize=5.8, fontweight="bold" if bold else "normal",
                 color="#8B0000" if x > 0 else "#003366", arrowprops=dict(arrowstyle="-", lw=0.45, color="#555555"))
axC.set_xlim(-4.20, 2.05); axC.set_ylim(-0.3, 8.25)
axC.set_xlabel("Tahoe-100M strict visceral median 58-UP stat (31 lines, 6 organs)")
axC.set_ylabel(r"$-\log_{10}(\mathrm{BH\text{-}FDR}\ q)$")
axC.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.0)
axC.set_title("c  Tahoe-100M 379-drug screen (31 strict visceral simple-epi lines)", loc="left", fontweight="bold", pad=8)

# Panel d: Paired Same-Cell-Line HDAC-Subtype Bifurcation (n=30 strict visceral lines + export CSV for Source Data!)
gs_d = gs[1, 1].subgridspec(2, 1, height_ratios=[1.28, 0.82], hspace=0.52)
axD1 = fig.add_subplot(gs_d[0])
dfv = tah_c[tah_c["strict_visceral_simple"] == True]
piv = dfv.pivot_table(index="cell_name", columns="drug", values="med_up_stat", aggfunc="median")[["Panobinostat", "Belinostat", "Tucidinostat"]].dropna()
piv.reset_index().to_csv(os.path.join(S18, "fig3d_top_30paired_visceral_hdac.csv"), index=False)
for cname, row in piv.iterrows():
    is_hpne = "HPNE" in cname
    clr = "#009E73" if is_hpne else "#AAAAAA"
    axD1.plot([0, 1, 2], [row["Panobinostat"], row["Belinostat"], row["Tucidinostat"]], color=clr, lw=1.8 if is_hpne else 0.65, alpha=0.95 if is_hpne else 0.45, zorder=5 if is_hpne else 2)
cols_d = ["#0072B2", "#56B4E9", "#D55E00"]
for xi, dr in enumerate(["Panobinostat", "Belinostat", "Tucidinostat"]):
    vals = piv[dr].values
    axD1.boxplot([vals], positions=[xi], widths=0.32, patch_artist=True, showfliers=False,
                 medianprops=dict(color="#111111", lw=1.3), boxprops=dict(facecolor=cols_d[xi], alpha=0.45, lw=0.8),
                 whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7), zorder=3)
    axD1.scatter(np.full(len(vals), xi), vals, s=12, c=cols_d[xi], edgecolors="#222222", lw=0.3, zorder=4)
if "hTERT-HPNE" in piv.index:
    r_h = piv.loc["hTERT-HPNE"]
    axD1.scatter([0, 1, 2], [r_h["Panobinostat"], r_h["Belinostat"], r_h["Tucidinostat"]], s=36, c="#009E73", marker="D", edgecolors="#111111", lw=0.6, zorder=6, label="Non-malignant hTERT-HPNE")
axD1.axhline(0, color="#333333", lw=0.7, ls=":")
axD1.text(0.50, 0.95, "30/30 (100%) paired strict visceral lines:\n" + r"Pano vs Tucid $p = 1.86 \times 10^{-9}$ | Belin vs Tucid $p = 1.86 \times 10^{-9}$",
          transform=axD1.transAxes, ha="center", va="top", fontsize=6.0, fontweight="bold",
          bbox=dict(boxstyle="round,pad=0.22", fc="#FFFDF7", ec="#BBBBBB", lw=0.6))
axD1.set_xticks([0, 1, 2]); axD1.set_xticklabels(["Panobinostat\n(Pan-HDACi)", "Belinostat\n(Pan-HDACi)", "Tucidinostat\n(Class-I only)"], fontsize=6.8)
axD1.set_ylabel("58-UP statistic (n=30 lines)"); axD1.set_ylim(-6.2, 3.4)
axD1.legend(loc="lower right", frameon=True, fontsize=6.0)
axD1.set_title("d  Opposing HDAC-subtype bifurcation & hallmark gene reversal", loc="left", fontweight="bold", pad=6)

axD2 = fig.add_subplot(gs_d[1])
hm_drugs = ["Panobinostat", "Belinostat", "Tucidinostat", "Cobimetinib", "Clobetasol propionate", "GSK1059615"]
hm_short = ["Panobinostat", "Belinostat", "Tucidinostat", "Cobimetinib", "Clobetasol", "GSK1059615*"]
hm_cols = ["lfc_ITGB6", "lfc_ITGAV", "lfc_LAMC2", "lfc_FOSL1", "lfc_SOX4", "lfc_SERPINE1"]
hm_glbls = ["ITGB6", "ITGAV", "LAMC2", "FOSL1", "SOX4", "SERPINE1"]
hm_mat = tah_hm.set_index("drug").reindex(hm_drugs)[hm_cols].values
imD2 = axD2.imshow(hm_mat, cmap="RdBu_r", vmin=-1.0, vmax=1.0, aspect="auto")
for r_i in range(hm_mat.shape[0]):
    for c_i in range(hm_mat.shape[1]):
        v = hm_mat[r_i, c_i]
        axD2.text(c_i, r_i, f"{v:+.2f}", ha="center", va="center", fontsize=5.7, color="white" if abs(v) > 0.55 else "#111111")
axD2.axhline(1.5, color="#111111", lw=1.0, ls="--"); axD2.axhline(2.5, color="#111111", lw=1.0, ls="--")
axD2.set_xticks(range(len(hm_glbls))); axD2.set_xticklabels(hm_glbls, fontsize=6.6, fontstyle="italic")
axD2.set_yticks(range(len(hm_short))); axD2.set_yticklabels(hm_short, fontsize=6.3)
cbD2 = fig.colorbar(imD2, ax=axD2, fraction=0.032, pad=0.02); cbD2.set_label("Visceral LFC", fontsize=6.4)

save_clean_600dpi(fig, "Figure3_v4_Genetic_Brakes_and_Tahoe100M_Reprogramming")
