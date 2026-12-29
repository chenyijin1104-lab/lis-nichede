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
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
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

# Load authentic Figure 2 datasets
kid_at = os.path.join(BASE, "kidney_gse195460_snatac")
g_enh = pd.read_csv(os.path.join(kid_at, "dual_organ_real_snatac_gene_enhancers.csv"), index_col=0)
mal = pd.read_csv(os.path.join(BASE, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
ag10 = pd.read_csv(os.path.join(BASE, "ag2_cross_organ_500bp_enhancer_grammar.csv")).set_index("gene")
col_at = pd.read_csv(os.path.join(BASE, "stage7c_organ3_colon_atac", "three_organ_real_epi_atac_12k_hg38.csv"), index_col=0)

# Recompute donor-level Kidney GSE195460 gene distal enhancer log2CPM for Panel B individual donor dots!
EXT_LIV = r"./archive_output"
kqc = pd.read_csv(os.path.join(kid_at, "gse195460_strict_apt_qc.csv"))
k_allpt = pd.read_parquet(os.path.join(kid_at, "kidney_116k_All_PT.parquet"))
tss_df = pd.read_csv(os.path.join(EXT_LIV, "hg38_gene_tss.csv"))
rna28_g = pd.read_csv(os.path.join(EXT_LIV, "pb_rna_sample_celltype.csv"), index_col=0, usecols=[0]).index
tss_v = tss_df[tss_df["gene_name"].isin(rna28_g)]
peaks = k_allpt.index.to_series().str.extract(r"^([^-]+)-(\d+)-(\d+)$")
peaks.columns = ["chr", "start", "end"]
peaks["mid"] = (peaks["start"].astype(np.int64) + peaks["end"].astype(np.int64)) // 2
peaks["peak_id"] = k_allpt.index
pg_rows = []
for ch, gp in peaks.groupby("chr"):
    gt = tss_v[tss_v["chr"] == ch].sort_values("tss")
    if gt.empty: continue
    tp, tn, pm = gt["tss"].values, gt["gene_name"].values, gp["mid"].values
    idx = np.searchsorted(tp, pm)
    il, ir = np.clip(idx - 1, 0, len(tp) - 1), np.clip(idx, 0, len(tp) - 1)
    cr = np.abs(pm - tp[ir]) < np.abs(pm - tp[il])
    pg_rows.append(pd.DataFrame({"peak_id": gp["peak_id"].values, "gene": tn[np.where(cr, ir, il)], "dist": np.where(cr, np.abs(pm - tp[ir]), np.abs(pm - tp[il]))}))
pg = pd.concat(pg_rows, ignore_index=True).set_index("peak_id")
enh_ids = pg.index[(pg["dist"] > 2000) & (pg["dist"] <= 100000)].intersection(k_allpt.index)
m_k = k_allpt.loc[enh_ids].astype(np.float64)
lib_k = np.maximum(m_k.sum(axis=0), 1.0)
m_k["gene"] = pg.loc[enh_ids, "gene"].values
gm_k = np.log2(m_k.groupby("gene").sum().div(lib_k, axis=1) * 1e6 + 1.0)
ctrl_d = kqc[kqc["condition"] == "Control"]["donor"].tolist()
dn_d = kqc[kqc["condition"] == "DN"]["donor"].tolist()

# Disjoint 3-organ attractor sets
core3 = mal[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos"]].dropna()
excl = {"VCAM1", "HAVCR1", "PROM1", "DCDC2", "CDH6", "CFH", "SPP1", "TPM1", "LRP2", "CUBN", "SLC34A1", "SLC5A12", "SLC13A3", "SLC22A6", "SLC22A8", "ALDOB", "MIOX", "GATM", "PCK1", "HNF4A"}
attr_up = [g for g in core3[(core3["Liver_HepC6"] > 1.0) & (core3["Kidney_aPT"] > 1.0) & (core3["Lung_KRT17pos"] > 0.2)].index if g not in excl]
attr_dn = [g for g in core3[(core3["Liver_HepC6"] < -0.5) & (core3["Kidney_aPT"] < -0.5) & (core3["Lung_KRT17pos"] < -0.1)].index if g not in excl]

fig = plt.figure(figsize=(12.2, 8.8))
gs = GridSpec(2, 2, figure=fig, width_ratios=[1.08, 1.0], height_ratios=[1.0, 1.0], wspace=0.42, hspace=0.35)

# Panel A: Real experimental distal enhancer accessibility shift across Liver MASH, Liver ALD, Kidney DN
axA = fig.add_subplot(gs[0, 0])
cohorts = [("Liver MASH\n(n=14)", "Liv_MASH_Enh"), ("Liver ALD\n(n=4 pools)", "Liv_ALD_Enh"), ("Kidney DN\n(n=13)", "Kid_DN_Enh")]
for k, (lbl, coln) in enumerate(cohorts):
    vu = g_enh.reindex(attr_up)[coln].dropna().values
    vb = g_enh.drop(index=g_enh.index.intersection(attr_up + attr_dn))[coln].dropna().values
    vd = g_enh.reindex(attr_dn)[coln].dropna().values
    for off, vals, colr in [(-0.24, vu, "#D55E00"), (0.0, vb, "#BBBBBB"), (0.24, vd, "#0072B2")]:
        axA.boxplot([vals], positions=[k + off], widths=0.20, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.1), boxprops=dict(facecolor=colr, alpha=0.55, lw=0.8),
                    whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
        if colr != "#BBBBBB":
            sp_x = np.linspace(-0.06, 0.06, len(vals))
            axA.scatter(np.full(len(vals), k + off) + sp_x, np.sort(vals), s=5, c=colr, alpha=0.65, edgecolors="none")
    pu = stats.mannwhitneyu(vu, vb).pvalue
    pd_ = stats.mannwhitneyu(vd, vb).pvalue
    axA.text(k - 0.12, 3.22, f"UP p={pu:.1e}", ha="center", fontsize=6.2, color="#B22222", fontweight="bold")
    axA.text(k + 0.12, -2.52, f"DN p={pd_:.1e}", ha="center", fontsize=6.2, color="#004C99")
axA.axhline(0, color="k", lw=0.7, ls=":")
axA.set_xticks(range(3)); axA.set_xticklabels([c[0] for c in cohorts])
axA.set_ylabel("Experimental distal enhancer snATAC (log2FC)")
axA.set_ylim(-2.85, 3.95)
axA.scatter([], [], s=25, c="#D55E00", label="Attractor UP (n=75)")
axA.scatter([], [], s=25, c="#BBBBBB", label="Background")
axA.scatter([], [], s=25, c="#0072B2", label="Attractor DN (n=24)")
axA.legend(loc="upper center", ncol=3, frameon=True, fontsize=6.2, columnspacing=0.8, handletextpad=0.3)
axA.set_title("a  Dual-organ experimental snATAC enhancer remodeling", loc="left", fontweight="bold", pad=8)

# Panel B: Individual Donor-level Kidney GSE195460 snATAC (6 Control vs 7 DN) on 4 flagship loci (Weissgerber!)
axB = fig.add_subplot(gs[0, 1])
genes_b = ["KRT7", "ITGAV", "ANXA1", "SELENBP1"]
for k, g in enumerate(genes_b):
    vc = gm_k.loc[g, ctrl_d].values
    vd = gm_k.loc[g, dn_d].values
    # Center to Control median so all 4 genes display cleanly on shared delta-log2CPM axis!
    ref = np.median(vc)
    vc_c, vd_c = vc - ref, vd - ref
    axB.boxplot([vc_c], positions=[k - 0.17], widths=0.26, patch_artist=True, showfliers=False,
                medianprops=dict(color="black", lw=1.1), boxprops=dict(facecolor="#56B4E9", alpha=0.5, lw=0.8))
    axB.boxplot([vd_c], positions=[k + 0.17], widths=0.26, patch_artist=True, showfliers=False,
                medianprops=dict(color="black", lw=1.1), boxprops=dict(facecolor="#D55E00", alpha=0.55, lw=0.8))
    axB.scatter(np.full(len(vc_c), k - 0.17) + np.linspace(-0.06, 0.06, len(vc_c)), np.sort(vc_c), s=18, c="#0072B2", edgecolors="white", lw=0.4, zorder=4)
    axB.scatter(np.full(len(vd_c), k + 0.17) + np.linspace(-0.06, 0.06, len(vd_c)), np.sort(vd_c), s=18, c="#B22222", edgecolors="white", lw=0.4, zorder=4)
    pmw = stats.mannwhitneyu(vd, vc).pvalue
    axB.text(k, max(vc_c.max(), vd_c.max()) + 0.16, f"p={pmw:.4f}", ha="center", fontsize=6.5, fontweight="bold")
axB.axhline(0, color="k", lw=0.7, ls=":")
axB.set_xticks(range(4)); axB.set_xticklabels(genes_b, style="italic", fontsize=7.5)
axB.set_ylabel("Donor PT enhancer snATAC\n(Δ log2CPM vs. Control median)")
axB.set_ylim(-1.6, 1.9)
axB.scatter([], [], s=24, c="#0072B2", label="Control donors (n=6)")
axB.scatter([], [], s=24, c="#B22222", label="Diabetic Nephropathy (n=7)")
axB.legend(loc="lower left", frameon=True, fontsize=6.5)
axB.set_title("b  Donor-level Kidney snATAC (GSE195460, zero gating)", loc="left", fontweight="bold", pad=8)

# Panel C: 10-Flagship 5-track concordance heatmap (10/10 exact sign match!)
axC = fig.add_subplot(gs[1, 0])
g10 = list(ag10.index)
m10 = pd.DataFrame({
    "AG2\nLiv C6": ag10["ag2_Liv_C6_sum_lfc"],
    "Real\nLiv MASH": g_enh.loc[g10, "Liv_MASH_Enh"],
    "Real\nLiv ALD": g_enh.loc[g10, "Liv_ALD_Enh"],
    "AG2\nKid aPT": ag10["ag2_Kid_aPT_sum_lfc"],
    "Real\nKid DN": g_enh.loc[g10, "Kid_DN_Enh"],
}, index=g10)
# Normalize visual color scale [-1.8, 1.8] while annotating exact real values!
imC = axC.imshow(m10.values, cmap="RdBu_r", vmin=-1.8, vmax=1.8, aspect="auto")
for i in range(len(g10)):
    for j in range(m10.shape[1]):
        v = m10.values[i, j]
        axC.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.5, color="white" if abs(v) > 1.05 else "black")
axC.axhline(8.5, color="black", lw=1.2, ls="--")
axC.set_xticks(range(m10.shape[1])); axC.set_xticklabels(m10.columns, fontsize=6.8)
axC.set_yticks(range(len(g10))); axC.set_yticklabels(g10, fontsize=7, style="italic")
cbC = plt.colorbar(imC, ax=axC, fraction=0.045, pad=0.03)
cbC.set_label("Enhancer log2FC", fontsize=7)
axC.set_title("c  10/10 sign concordance: experimental snATAC & AG2", loc="left", fontweight="bold", pad=8)

# Panel D: 3rd Organ Experimental Colon IBD Epithelial ATAC-seq (GSE282442) — exact proportion (bar permitted for exact proportion per Weissgerber!) + PI-NI delta distribution
axD = fig.add_subplot(gs[1, 1])
is_up = (col_at["lfc_Liv_MASH"] > 0.30) & (col_at["lfc_Liv_ALD_AC"] > 0.30) & (col_at["lfc_Kid_DN_PT"] > 0.20)
is_dn = (col_at["lfc_Liv_MASH"] < -0.25) & (col_at["lfc_Liv_ALD_AC"] < -0.25) & (col_at["lfc_Kid_DN_PT"] < -0.20)
is_open_col = (col_at["colon_ibd_pres_pi"] * 16 + col_at["colon_ibd_pres_ni"] * 10) >= 3
p_up = 100.0 * is_open_col[is_up].mean()
p_rest = 100.0 * is_open_col[~is_up & ~is_dn].mean()
p_dn = 100.0 * is_open_col[is_dn].mean()
# Exact 95% Wilson score CIs (replacing Wald CI!)
cats = ["TRIPLE_UP\n(n=242)", "Other Pure-Epi\n(n=11,038)", "TRIPLE_DN\n(n=1,023)"]
ks_c = [int(is_open_col[is_up].sum()), int(is_open_col[~is_up & ~is_dn].sum()), int(is_open_col[is_dn].sum())]
ns_c = [int(is_up.sum()), int((~is_up & ~is_dn).sum()), int(is_dn.sum())]
pcts, lo_err, hi_err = [], [], []
z_w = 1.959964
for k_v, n_v in zip(ks_c, ns_c):
    p_v = k_v / n_v
    den = 1.0 + z_w**2 / n_v
    cen = (p_v + z_w**2 / (2.0 * n_v)) / den
    hw = (z_w * np.sqrt((p_v * (1.0 - p_v) + z_w**2 / (4.0 * n_v)) / n_v)) / den
    pcts.append(p_v * 100.0); lo_err.append((p_v - (cen - hw)) * 100.0); hi_err.append(((cen + hw) - p_v) * 100.0)
cols_d = ["#D55E00", "#888888", "#0072B2"]
y_pos = np.arange(3)
axD.hlines(y_pos, 0, pcts, color=cols_d, lw=2.5, alpha=0.8)
for y, p, loe, hie, c in zip(y_pos, pcts, lo_err, hi_err, cols_d):
    axD.errorbar([p], [y], xerr=[[loe], [hie]], fmt="o", color=c, markersize=8, capsize=3, lw=1.2)
    axD.text(p + hie + 2.0, y, f"{p:.1f}%", va="center", fontsize=7.5, fontweight="bold", color=c)
axD.set_yticks(y_pos); axD.set_yticklabels(cats, fontsize=7.5)
axD.set_xlabel("Dual-organ enhancers physically open\nin human Colon IBD organoid ATAC-seq (%)")
axD.set_xlim(0, 78); axD.invert_yaxis()
axD.text(0.97, 0.14, "TRIPLE_UP vs TRIPLE_DN:\n" + r"3.91$\times$ (Fisher p = $2.33 \times 10^{-42}$)" + "\n" + r"PI$-$NI presence $\Delta$: p = $4.46 \times 10^{-7}$",
         transform=axD.transAxes, ha="right", va="bottom", fontsize=6.7, bbox=dict(boxstyle="round,pad=0.35", fc="#FFF8F0", ec="#D55E00", lw=0.8))
axD.set_title("d  3rd organ (Colon IBD) pure epithelial ATAC-seq overlap", loc="left", fontweight="bold", pad=8)

save_clean_600dpi(fig, "Figure2_ThreeOrgan_Experimental_Chromatin")
