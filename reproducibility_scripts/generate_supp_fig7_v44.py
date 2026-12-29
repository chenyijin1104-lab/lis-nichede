import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from PIL import Image

WS = r"."
S17 = os.path.join(WS, "results", "stage17_v42_verified_repairs")
S19 = os.path.join(WS, "results", "stage19_v44_spatial_benchmark")
FIG_DIR = os.path.join(WS, "figures_v4")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9.2, "axes.labelsize": 8,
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

master = pd.read_csv(os.path.join(S19, "v44_master_thirdparty_benchmark_18biopsies.csv")).set_index("method_id")
rt_m = pd.read_csv(os.path.join(S19, "v44_master_per_biopsy_runtime_18biopsies.csv"))
gate_df = pd.read_csv(os.path.join(S19, "v44_sensitivity_gate_threshold.csv"))
rad_df = pd.read_csv(os.path.join(S19, "v44_sensitivity_radius_grid.csv"))
cos_df = pd.read_csv(os.path.join(S19, "v44_cosmx17_isolation_buffer_sweep.csv"))

# Gene-level matrices for Panel b
g_base = pd.read_csv(os.path.join(S17, "gse286184_v42_18dedup_50genes.csv")).set_index("gene")
g_pr = pd.read_csv(os.path.join(S19, "v44_proseg_50genes.csv"))
g_ov = pd.read_csv(os.path.join(S19, "v44_ovrlpy_squidpy_50genes.csv"))
g_rv = pd.read_csv(os.path.join(S19, "v44_resolvi_50genes.csv")).set_index("gene")
g_sc = pd.read_csv(os.path.join(S19, "v44_scar_50genes.csv")).set_index("gene")

fig = plt.figure(figsize=(16.0, 11.4))
gs = GridSpec(2, 2, figure=fig, height_ratios=[1.08, 1.0], width_ratios=[1.12, 1.0], wspace=0.34, hspace=0.34)

# =========================================================================
# Panel a: Paired Standalone vs +LIS-Gate Benchmark (Precision & Active-6 F1)
# =========================================================================
axA = fig.add_subplot(gs[0, 0])
pairs = [
    ("LIS-NicheDE (Matrix-Only)", "Raw_FullCell", "LIS_NicheDE_MatrixOnly"),
    ("Physical Nucleus-Only", "NucleusOnly_Unfiltered", "NucleusOnly_plus_LISGate"),
    ("Proseg v3.2.0 (Expected)", "Proseg_v32_Expected_MatchedCells", "Proseg_v32_Expected_MatchedCells_plus_LISGate"),
    ("Proseg v3.2.0 (Hard)", "Proseg_v32_Hard_MatchedCells", "Proseg_v32_Expected_MatchedCells_plus_LISGate"),
    ("ovrlpy v0.2.1 (VSI<0.7)", "ovrlpy_VSI07_CellFilter", "ovrlpy_VSI07_CellFilter_plus_LISGate"),
    ("scAR (UNASSIGNED NB)", "scAR_AmbientVAE_NB", "scAR_AmbientVAE_NB_plus_LISGate"),
    ("ResolVI (scvi-tools v1.4.2)", "ResolVI_NatureMethods2026", "ResolVI_NatureMethods2026_plus_LISGate"),
    ("15-um Spatial-Lag OLS", "Squidpy_15um_LagResid", "Squidpy_15um_LagResid_plus_LISGate"),
]
y_pos = np.arange(len(pairs))[::-1]
for idx, (lbl, m_raw, m_lis) in enumerate(pairs):
    y = y_pos[idx]
    f_raw = float(master.loc[m_raw, "F1_active6"])
    fp_raw = int(master.loc[m_raw, "AllNeg17_FP"])
    ecm_raw = int(master.loc[m_raw, "ECM_5_FP"])
    f_lis = float(master.loc[m_lis, "F1_active6"])
    fp_lis = int(master.loc[m_lis, "AllNeg17_FP"])

    # Connecting dumbbell line
    if lbl != "Proseg v3.2.0 (Hard)":
        c_ln = "#009E73" if f_lis >= f_raw else "#CC79A7"
        axA.plot([f_raw, f_lis], [y, y], color=c_ln, lw=1.6, alpha=0.8, zorder=2)

    # Standalone dot (colored by ECM FP burden)
    c_raw = "#D55E00" if ecm_raw == 5 else ("#E69F00" if ecm_raw >= 3 else "#56B4E9")
    axA.scatter([f_raw], [y], s=58, color=c_raw, edgecolors="#111111", lw=0.7, zorder=4,
                label="Standalone (ECM FP=5/5)" if idx == 0 else ("Standalone (ECM FP=3/5)" if idx == 6 else ("Standalone (ECM FP=1/5)" if idx == 7 else None)))

    # +LIS-Gate diamond
    if lbl != "Proseg v3.2.0 (Hard)":
        axA.scatter([f_lis], [y], s=66, marker="D", color="#0072B2" if f_lis > 0 else "#777777",
                    edgecolors="#111111", lw=0.7, zorder=5,
                    label="+ LIS-Gate (0/17 Neg FP)" if idx == 0 else None)

    # Compact exact annotations (non-overlapping left/right)
    if f_lis >= f_raw and lbl != "Proseg v3.2.0 (Hard)":
        axA.text(f_raw - 0.025, y, f"{f_raw:.3f} ({ecm_raw}/5 ECM, {fp_raw}/17)", ha="right", va="center", fontsize=5.8, color="#333333")
        axA.text(f_lis + 0.025, y, f"{f_lis:.3f} (0/17 FP)", ha="left", va="center", fontsize=6.0, fontweight="bold", color="#004C78")
    elif lbl == "Proseg v3.2.0 (Hard)":
        axA.text(f_raw - 0.025, y, f"{f_raw:.3f} ({ecm_raw}/5 ECM, {fp_raw}/17)", ha="right", va="center", fontsize=5.8, color="#333333")
    else:
        axA.text(f_raw + 0.025, y, f"{f_raw:.3f} ({ecm_raw}/5 ECM, {fp_raw}/17)", ha="left", va="center", fontsize=5.8, color="#333333")
        axA.text(f_lis + 0.025 if f_lis == 0 else f_lis - 0.025, y + (0.28 if f_lis == 0 else 0),
                 f"+LIS: {f_lis:.3f} (0/17)" if f_lis == 0 else f"{f_lis:.3f} (0/17)",
                 ha="left" if f_lis == 0 else "right", va="center", fontsize=5.6, color="#7A3E63")

axA.axvline(0.800, color="#0072B2", lw=0.8, ls=":", alpha=0.7)
axA.set_yticks(y_pos)
axA.set_yticklabels([p[0] for p in pairs], fontsize=7.0)
axA.set_xlim(-0.04, 1.18)
axA.set_ylim(-1.45, len(pairs) - 0.30)
axA.set_xlabel("Active-6 F1 score across 18 deduplicated kidney Xenium biopsies (GSE286184)")
axA.legend(loc="lower center", frameon=True, fontsize=5.6, ncol=2, bbox_to_anchor=(0.50, 0.01))
axA.set_title("a  Identical-coordinate third-party benchmark (n = 18 biopsies, 313,693 QC cells)", loc="left", fontweight="bold", pad=8)

# =========================================================================
# Panel b: Gene-Level Median Paired Delta Heatmap (12 Focal Genes x 8 Tools)
# =========================================================================
axB = fig.add_subplot(gs[0, 1])
genes_b = ["COL1A1", "FN1", "PDGFRB", "POSTN", "TGFB1", "LAMC2", "IL18", "TNFAIP2", "C3", "JUN", "ETS1", "VCAM1"]
m_cols = [
    ("Raw", g_base["full_med_delta"], g_base["full_q"], g_base["log2_epi_fib_full"], False),
    ("NucOnly", g_base["nuc_med_delta"], g_base["nuc_q"], g_base["log2_epi_fib_full"], False),
    ("Proseg\n(Exp)", g_pr[g_pr["method"]=="Proseg_v32_Expected_MatchedCells"].set_index("gene")["med_delta"],
                      g_pr[g_pr["method"]=="Proseg_v32_Expected_MatchedCells"].set_index("gene")["q"],
                      g_pr[g_pr["method"]=="Proseg_v32_Expected_MatchedCells"].set_index("gene")["log2_ef"], False),
    ("ovrlpy\nVSI<0.7", g_ov[g_ov["method"]=="ovrlpy_VSI07_CellFilter"].set_index("gene")["med_delta"],
                        g_ov[g_ov["method"]=="ovrlpy_VSI07_CellFilter"].set_index("gene")["q"],
                        g_ov[g_ov["method"]=="ovrlpy_VSI07_CellFilter"].set_index("gene")["log2_ef"], False),
    ("ResolVI\nVAE", g_rv["med_delta"], g_rv["q"], g_rv["log2_ef"], False),
    ("scAR\n(NB)", g_sc["med_delta"], g_sc["q"], g_sc["log2_ef"], False),
    ("SpatialLag\n15 um", g_ov[g_ov["method"]=="Squidpy_15um_LagResid"].set_index("gene")["med_delta"],
                          g_ov[g_ov["method"]=="Squidpy_15um_LagResid"].set_index("gene")["q"],
                          g_ov[g_ov["method"]=="Squidpy_15um_LagResid"].set_index("gene")["log2_ef"], False),
    ("LIS-NicheDE\n(Matrix)", g_base["full_med_delta"], g_base["full_q"], g_base["log2_epi_fib_full"], True),
    ("scAR +\nLIS-Gate", g_sc["med_delta"], g_sc["q"], g_sc["log2_ef"], True),
]
mat = np.zeros((len(genes_b), len(m_cols)))
qmat = np.ones((len(genes_b), len(m_cols)))
lrmat = np.zeros((len(genes_b), len(m_cols)))
for ci, (_, ds, qs, lrs, _) in enumerate(m_cols):
    mat[:, ci] = [float(ds.loc[g]) for g in genes_b]
    qmat[:, ci] = [float(qs.loc[g]) for g in genes_b]
    lrmat[:, ci] = [float(lrs.loc[g]) for g in genes_b]

im = axB.imshow(mat, cmap="RdBu_r", vmin=-0.55, vmax=0.55, aspect="auto")
for ri in range(len(genes_b)):
    for ci, (_, _, _, _, is_gated) in enumerate(m_cols):
        val, qv, lr = mat[ri, ci], qmat[ri, ci], lrmat[ri, ci]
        if is_gated and lr <= 0.0:
            g_col = "#F5F5F5" if abs(val) > 0.32 else "#333333"
            axB.text(ci, ri, "gated", ha="center", va="center", fontsize=5.3, color=g_col, style="italic", fontweight="bold")
        else:
            star = "***" if qv < 1e-3 else ("**" if qv < 1e-2 else ("*" if qv < 0.05 else ""))
            if val > 0 and star:
                txt_col = "white" if abs(val) > 0.34 else "#111111"
                axB.text(ci, ri, star, ha="center", va="center", fontsize=7.5, fontweight="bold", color=txt_col)
            elif val < 0 and qv < 0.05:
                axB.text(ci, ri, "(-)", ha="center", va="center", fontsize=5.2, color="#003366")

axB.axhline(4.5, color="#111111", lw=1.4)
axB.set_yticks(np.arange(len(genes_b)))
axB.set_yticklabels([f"$\\it{{{g}}}$" for g in genes_b], fontsize=6.8)
axB.set_xticks(np.arange(len(m_cols)))
axB.set_xticklabels([c[0] for c in m_cols], fontsize=6.0)
cb = fig.colorbar(im, ax=axB, fraction=0.036, pad=0.02)
cb.set_label("Median Near - Far log1p delta", fontsize=6.6)
cb.ax.tick_params(labelsize=6.0)
axB.text(0.01, 1.01, "Top 5: Canonical ECM controls   |   Bottom 7: Tubular injury targets (* q<0.05 positive)",
         transform=axB.transAxes, fontsize=5.5, color="#444444")
axB.set_title("b  Gene-level spillover vs. target retention across tools", loc="left", fontweight="bold", pad=14)

# =========================================================================
# Panel c: Parameter Sensitivity (Top: Xenium Gate + Radius; Bottom: CosMx 17D)
# =========================================================================
gsC = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], height_ratios=[1.1, 1.0], hspace=0.46)
axC1 = fig.add_subplot(gsC[0, 0])
g_mat = gate_df[(gate_df["mode"] == "LIS_MatrixOnly") & (gate_df["gate_log2_ef"] != "Unfiltered")].copy()
g_mat["thr"] = g_mat["gate_log2_ef"].astype(float)
g_mat = g_mat.sort_values("thr")
axC1.plot(g_mat["thr"], g_mat["F1_active6"], "-o", color="#0072B2", lw=1.6, ms=4.5, label="LIS-NicheDE Active-6 F1")
axC1.plot(g_mat["thr"], g_mat["AllNeg17_FPR_pct"] / 100.0, "--s", color="#D55E00", lw=1.4, ms=4.0, label="AllNeg-17 FPR (proportion)")
axC1.axvline(0.0, color="#111111", lw=1.0, ls=":")
axC1.axvspan(-1.0, -0.1, color="#009E73", alpha=0.10, label="Zero-FP plateau (F1=0.909)")
axC1.annotate("Prespecified default\nlog2(Epi/Fib) > 0.0\n(F1=0.800, 0/17 FP)", xy=(0.0, 0.80), xytext=(0.35, 0.72),
              fontsize=5.6, arrowprops=dict(arrowstyle="->", lw=0.7, color="#111111"),
              bbox=dict(boxstyle="round,pad=0.18", fc="#FFFDF7", ec="#AAAAAA", lw=0.6))
axC1.text(0.015, 0.14, "Xenium 8-window radius grid (10,40)-(30,100) um:\n0/17 Neg FP in 8/8 windows; F1=0.800 plateau (15,60)-(25,80) um",
          transform=axC1.transAxes, fontsize=5.3, bbox=dict(boxstyle="round,pad=0.18", fc="#F4F8FB", ec="#B0C4DE", lw=0.6))
axC1.set_xlim(-1.62, 1.62); axC1.set_ylim(-0.05, 1.05)
axC1.set_xlabel("Empirical gate threshold log2(Epi/Fib mean ratio)")
axC1.set_ylabel("F1 / FPR")
axC1.legend(loc="upper right", frameon=True, fontsize=5.3)
axC1.set_title("c  Parameter sensitivity: Xenium gate/radii (top) & 17-donor CosMx buffers (bottom)", loc="left", fontweight="bold", pad=7)

axC2 = fig.add_subplot(gsC[1, 0])
x_buf = np.arange(len(cos_df))
buf_lbls = [f"({int(r.r_lesion_excl_um)},{int(r.r_immune_excl_um)})" for _, r in cos_df.iterrows()]
axC2.plot(x_buf, cos_df["med_pt_retained_pct"], "-o", color="#0072B2", lw=1.6, ms=4.8, label="% PT retained")
axC2.set_ylabel("% PT retained", color="#0072B2")
axC2.tick_params(axis="y", labelcolor="#0072B2")
axC2.set_ylim(0, 128)
axC2_r = axC2.twinx()
axC2_r.spines["top"].set_visible(False)
axC2_r.plot(x_buf, -np.log10(cos_df["TPM1_q"]), "--D", color="#D55E00", lw=1.5, ms=4.5, label="TPM1 -log10(BH q)")
axC2_r.axhline(-np.log10(0.05), color="#D55E00", lw=0.8, ls=":")
axC2_r.set_ylabel("TPM1 -log10(q)", color="#D55E00")
axC2_r.tick_params(axis="y", labelcolor="#D55E00")
axC2_r.set_ylim(0, 3.45)
y_lbl_offsets = [(0, 6.0), (0, 21.0), (0, 8.0), (0.18, 12.0), (0, 8.0), (0, 8.0)]
for xi, (_, r) in enumerate(cos_df.iterrows()):
    dx_o, dy_o = y_lbl_offsets[xi]
    axC2.text(xi + dx_o, r["med_pt_retained_pct"] + dy_o, f"n={int(r['n_donors'])}, {int(r['targets_q_lt_005'])} q<.05",
              ha="center", va="bottom", fontsize=5.0, color="#222222")
axC2.axvline(3, color="#111111", lw=0.9, ls=":")
axC2.text(3.08, 108, "Default\n(30,20) um", fontsize=5.4, fontweight="bold", color="#222222")
axC2.text(0.015, 0.06, "Post-LIS stromal FP = 0/14 across all 6 buffers (pre-gate: 6-8/14 FP)",
          transform=axC2.transAxes, fontsize=5.3, bbox=dict(boxstyle="round,pad=0.16", fc="#FFFDF7", ec="#BBBBBB", lw=0.6))
axC2.set_xticks(x_buf); axC2.set_xticklabels(buf_lbls, fontsize=6.4)
axC2.set_xlabel("CosMx lateral-isolation buffer (lesion, immune) um (GSE325587, 17 donors)")

# =========================================================================
# Panel d: Log-Scale Per-Biopsy Runtime & Memory Scaling (n = 18 Biopsies)
# =========================================================================
axD = fig.add_subplot(gs[1, 1])
mols_m = rt_m["n_mols_qv20"].values / 1e6

series = [
    ("Proseg v3.2.0 (12-thread Rust)", rt_m["proseg_sec"].values, "#8B0000", "s", "Total 6,064 s | 3.82 GB"),
    ("ovrlpy v0.2.1 (3D overlap CPU)", rt_m["ovrlpy_sec"].values, "#D55E00", "^", "Total 1,499 s | 3.94 GB"),
    ("15-um Spatial-Lag OLS (CPU)", rt_m["squidpy_lag_sec"].values, "#E69F00", "v", "Total 1.97 s | 34.5 MB"),
    ("Physical Nucleus-Only (CPU)", rt_m["nuc_matrix_build_sec"].values, "#56B4E9", "o", "Total 1.78 s | 44.1 MB"),
    ("LIS-NicheDE (Matrix-Only CPU)", rt_m["lis_kdtree_gate_sec"].values, "#0072B2", "D", "Total 0.131 s | 3.5 MB"),
]
for lbl, yv, col, mk, meta_s in series:
    axD.scatter(mols_m, yv, s=26, color=col, marker=mk, edgecolors="#111111", lw=0.35, alpha=0.9, zorder=4,
                label=f"{lbl} ({meta_s})")
    # Fit smooth log-log scaling trend
    ord_i = np.argsort(mols_m)
    coef = np.polyfit(np.log10(mols_m[ord_i]), np.log10(yv[ord_i]), 1)
    xg = np.linspace(mols_m.min(), mols_m.max(), 40)
    axD.plot(xg, 10 ** np.polyval(coef, np.log10(xg)), color=col, lw=1.1, alpha=0.7, zorder=3)

# Cohort-level GPU mean/biopsy markers (ResolVI & scAR trained jointly across 18 biopsies on RTX 4050 GPU)
med_m = float(np.median(mols_m))
rv_mean = float(master.loc["ResolVI_NatureMethods2026", "total_18biopsy_sec"]) / 18.0
sc_mean = float(master.loc["scAR_AmbientVAE_NB", "total_18biopsy_sec"]) / 18.0
axD.axhline(rv_mean, color="#CC79A7", lw=1.0, ls="--", alpha=0.8)
axD.scatter([med_m], [rv_mean], s=70, marker="*", color="#CC79A7", edgecolors="#111111", lw=0.5, zorder=6,
            label=f"ResolVI GPU mean/biopsy (Total 1,177 s | 446 MB)")
axD.axhline(sc_mean, color="#009E73", lw=1.0, ls=":", alpha=0.85)
axD.scatter([med_m * 1.35], [sc_mean], s=70, marker="P", color="#009E73", edgecolors="#111111", lw=0.5, zorder=6,
            label=f"scAR GPU mean/biopsy (Total 894 s | 203 MB)")

axD.set_xscale("log"); axD.set_yscale("log")
axD.set_xlim(0.065, 3.6); axD.set_ylim(6e-4, 4.5e3)
axD.set_xlabel("Quality-filtered transcripts per biopsy (millions, qv >= 20, log scale)")
axD.set_ylabel("Wall-clock runtime per biopsy (seconds, log scale)")
axD.text(0.025, 0.965, "Speedup vs. LIS-NicheDE (0.131 s total):\nProseg v3.2.0: 46,288x  |  ovrlpy v0.2.1: 11,447x\nResolVI (GPU): 8,987x   |  scAR (GPU): 6,827x",
         transform=axD.transAxes, va="top", fontsize=5.3,
         bbox=dict(boxstyle="round,pad=0.20", fc="#FFFDF7", ec="#BBBBBB", lw=0.6))
axD.legend(loc="center", bbox_to_anchor=(0.50, 0.50), frameon=True, fontsize=4.9, ncol=1, framealpha=0.95)
axD.set_title("d  Per-biopsy runtime & peak memory scaling (18 biopsies)", loc="left", fontweight="bold", pad=8)

save_clean_600dpi(fig, "Supplementary_Figure7_ThirdParty_Spatial_Benchmark")
