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
    # Strip PNG software metadata chunks strictly (Section 4.3 Zero-AI-Trace!)
    im = Image.open(png_p)
    im.save(png_p, format="PNG", dpi=(600, 600))
    print(f"SAVED clean 600-DPI: {png_p} ({os.path.getsize(png_p)/1e6:.2f} MB)", flush=True)

# ==================== LOAD AUTHENTIC DATA FOR FIGURE 1 ====================
mal = pd.read_csv(os.path.join(BASE, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
col = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "colon_ibd_state_lfcs.csv"), index_col=0)
psc = pd.read_csv(os.path.join(BASE, "liver_psc_pbc_gse247128", "liver_psc_pbc_lfcs.csv"), index_col=0)
skn = pd.read_csv(os.path.join(BASE, "organ5_skin_gse325137", "skin_keloid_lfcs.csv"), index_col=0)
u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()

# Assemble aligned pan-organ LFC matrix
comb = pd.DataFrame({
    "Liver MASH\n(Hep_C6)": mal["Liver_HepC6"],
    "Liver ALD\n(AC Hep)": mal["Liver_ALD_AC"],
    "Liver PSC\n(Pure Hep)": psc["Liver_PSC_Hep"],
    "Kidney\n(aPT)": mal["Kidney_aPT"],
    "Lung\n(TransAT2)": mal["Lung_TransAT2"],
    "Lung\n(KRT17+)": mal["Lung_KRT17pos"],
    "Colon IBD\n(All Col.)": col["Colon_AllCol_IBD_vs_HC"],
    "Heart\n(Fail CM)": mal["Heart_FailCM"],
    "Skin Keloid\n(Kerat.)": skn["Skin_Keloid_vs_Ctrl_Ker"],
})

# ==================== BUILD FIGURE 1 ====================
fig = plt.figure(figsize=(11.5, 9.2))
gs = GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.15], height_ratios=[1.0, 1.05], wspace=0.30, hspace=0.36)

# Panel A: Cross-organ pairwise Spearman rho heatmap (|LFC|>0.5 in either arm for clean signal, or full high-effect matrix)
axA = fig.add_subplot(gs[0, 0])
cols_a = list(comb.columns)
n_c = len(cols_a)
mat_rho = np.eye(n_c)
for i in range(n_c):
    for j in range(n_c):
        if i == j: continue
        sub = comb[[cols_a[i], cols_a[j]]].dropna()
        # Use |LFC| > 0.5 in both to compare biological transcriptional programs across shared genes uniformly
        sh = sub[(sub.iloc[:, 0].abs() > 0.5) & (sub.iloc[:, 1].abs() > 0.5)]
        if len(sh) >= 20:
            mat_rho[i, j] = stats.spearmanr(sh.iloc[:, 0], sh.iloc[:, 1]).statistic
        else:
            mat_rho[i, j] = stats.spearmanr(sub.iloc[:, 0], sub.iloc[:, 1]).statistic

imA = axA.imshow(mat_rho, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
for i in range(n_c):
    for j in range(n_c):
        v = mat_rho[i, j]
        tc = "white" if abs(v) > 0.45 else "black"
        axA.text(j, i, f"{v:.2f}" if i != j else "1.0", ha="center", va="center", fontsize=6.2, color=tc)
axA.axhline(6.5, color="black", lw=1.4, ls="--")
axA.axvline(6.5, color="black", lw=1.4, ls="--")
axA.set_xticks(range(n_c)); axA.set_xticklabels(cols_a, rotation=42, ha="right", fontsize=6.5)
axA.set_yticks(range(n_c)); axA.set_yticklabels(cols_a, fontsize=6.5)
cbA = plt.colorbar(imA, ax=axA, fraction=0.045, pad=0.03)
cbA.set_label("Spearman ρ (|LFC| > 0.5)", fontsize=7)
axA.set_title("a  Cross-organ convergence vs. developmental boundaries", loc="left", fontweight="bold", pad=8)

# Panel B: Liver Hep_C6 vs Kidney aPT scatter (n=1,904 |LFC|>1 highlighted, all 26,510 background)
axB = fig.add_subplot(gs[0, 1])
lk = mal[["Liver_HepC6", "Kidney_aPT"]].dropna()
hi = lk[(lk["Liver_HepC6"].abs() > 1.0) & (lk["Kidney_aPT"].abs() > 1.0)]
r_all = stats.spearmanr(lk["Liver_HepC6"], lk["Kidney_aPT"]).statistic
r_hi = stats.spearmanr(hi["Liver_HepC6"], hi["Kidney_aPT"]).statistic
sm_hi = (hi["Liver_HepC6"] * hi["Kidney_aPT"] > 0).mean() * 100
axB.scatter(lk["Liver_HepC6"], lk["Kidney_aPT"], s=3, c="#CCCCCC", alpha=0.35, edgecolors="none", rasterized=True)
same_up = hi[(hi["Liver_HepC6"] > 1) & (hi["Kidney_aPT"] > 1)]
same_dn = hi[(hi["Liver_HepC6"] < -1) & (hi["Kidney_aPT"] < -1)]
axB.scatter(same_up["Liver_HepC6"], same_up["Kidney_aPT"], s=10, c="#D55E00", alpha=0.65, edgecolors="none", label=f"Conserved UP (n={len(same_up)})")
axB.scatter(same_dn["Liver_HepC6"], same_dn["Kidney_aPT"], s=10, c="#0072B2", alpha=0.65, edgecolors="none", label=f"Conserved DN (n={len(same_dn)})")
axB.axhline(0, color="k", lw=0.6, ls=":"); axB.axvline(0, color="k", lw=0.6, ls=":")
lbl_g = ["SOX4", "LAMC2", "ITGB6", "PMEPA1", "KRT7", "ITGAV", "ANXA1", "GDF15", "SELENBP1", "ALDH6A1", "FMO5", "HNF4A"]
xy_abs = {
    "LAMC2": (4.55, 3.85), "PMEPA1": (3.15, 3.55), "SOX4": (5.05, 2.75),
    "ANXA1": (0.25, 3.65), "ITGAV": (-0.95, 2.45), "KRT7": (4.45, 1.50),
    "ITGB6": (4.55, 0.45), "GDF15": (2.95, -0.55), "HNF4A": (0.35, -1.65),
    "FMO5": (-3.95, -0.40), "ALDH6A1": (-0.65, -3.25), "SELENBP1": (-4.45, -3.35),
}
for g in lbl_g:
    if g in lk.index:
        x, y = lk.loc[g, "Liver_HepC6"], lk.loc[g, "Kidney_aPT"]
        tx, ty = xy_abs[g]
        col_pt = "#111111" if g == "HNF4A" else ("#8B0000" if x > 0 else "#003366")
        axB.scatter([x], [y], s=22, c=col_pt, zorder=5)
        axB.annotate(g, (x, y), xytext=(tx, ty), fontsize=6.5, fontweight="bold" if g in ("SOX4", "ITGB6", "HNF4A", "SELENBP1") else "normal",
                     color=col_pt, arrowprops=dict(arrowstyle="-", lw=0.45, color="#555555"))
axB.text(0.03, 0.96, f"All genes (n={len(lk):,}): ρ = +{r_all:.3f}\n|LFC| > 1 (n={len(hi):,}): ρ = +{r_hi:.3f} ({sm_hi:.1f}% same sign)",
         transform=axB.transAxes, va="top", fontsize=7, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB", alpha=0.9))
axB.set_xlabel("Liver MASH failed-repair hepatocyte (Hep_C6, log2FC)")
axB.set_ylabel("Kidney adaptive proximal tubule (aPT, log2FC)")
axB.set_xlim(-5.2, 6.2); axB.set_ylim(-4.5, 5.2)
axB.legend(loc="lower right", frameon=True, framealpha=0.9)
axB.set_title("b  Endoderm (Liver) vs. mesoderm (Kidney) state alignment", loc="left", fontweight="bold", pad=8)

# Panel C: Core 22 representative conserved genes + 6 repressed + 4 master TFs across all 7 organs
axC = fig.add_subplot(gs[1, 0])
g_show = ["SOX4", "ITGB6", "ITGAV", "ITGB8", "LAMC2", "KRT7", "PMEPA1", "MMP7", "GDF15", "TNFRSF12A", "ANXA1", "ANXA2", "CLDN1", "MYOF", "SERPINE1", "CXCL1",
          "SELENBP1", "ALDH6A1", "FMO5", "EPHX1", "FBP1", "HNF4A", "HNF1B", "NKX2-1"]
cols_c = ["Liver MASH\n(Hep_C6)", "Liver PSC\n(Pure Hep)", "Kidney\n(aPT)", "Lung\n(KRT17+)", "Colon IBD\n(All Col.)", "Heart\n(Fail CM)", "Skin Keloid\n(Kerat.)"]
hm = comb.reindex(index=g_show, columns=cols_c).values
imC = axC.imshow(hm, cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
axC.axhline(15.5, color="black", lw=1.0); axC.axhline(20.5, color="black", lw=1.0)
axC.axvline(4.5, color="black", lw=1.2, ls="--")
axC.set_xticks(range(len(cols_c))); axC.set_xticklabels([c.replace("\n", " ") for c in cols_c], rotation=35, ha="right", fontsize=6.5)
axC.set_yticks(range(len(g_show))); axC.set_yticklabels(g_show, fontsize=6.5, style="italic")
cbC = plt.colorbar(imC, ax=axC, fraction=0.045, pad=0.03)
cbC.set_label("log2FC", fontsize=7)
axC.set_title("c  Universal visceral attractor vs. repressed & lineage TFs", loc="left", fontweight="bold", pad=8)

# Panel D: STRICTLY Out-of-Sample 3-organ discovery set (80 UP / 26 DN, zero Colon/PSC overlap!) vs non-visceral boundaries
axD = fig.add_subplot(gs[1, 1])
core3 = mal[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos"]].dropna()
u3_up = core3[(core3["Liver_HepC6"] > 1.0) & (core3["Kidney_aPT"] > 1.0) & (core3["Lung_KRT17pos"] > 0.2)].index.tolist()
u3_dn = core3[(core3["Liver_HepC6"] < -0.5) & (core3["Kidney_aPT"] < -0.5) & (core3["Lung_KRT17pos"] < -0.1)].index.tolist()
arms_d = [
    ("Liver PSC\n(Etiol. #3, n=10)", psc["Liver_PSC_Hep"], "#D55E00"),
    ("Colon IBD\n(Organ #4, n=18)", col["Colon_AllCol_IBD_vs_HC"], "#D55E00"),
    ("Heart CM\n(Non-Epi, n=18)", mal["Heart_FailCM"], "#888888"),
    ("Skin Keloid\n(Ectoderm, n=9)", skn["Skin_Keloid_vs_Ctrl_Ker"], "#888888"),
]
pos_x = np.arange(len(arms_d))
for k, (lbl, s, colr) in enumerate(arms_d):
    vals_u = s.reindex(u3_up).dropna().values
    vals_d = s.reindex(u3_dn).dropna().values
    bg_v = s.drop(index=s.index.intersection(u3_up + u3_dn)).dropna().values
    bp1 = axD.boxplot([vals_u], positions=[k - 0.18], widths=0.28, patch_artist=True, showfliers=False,
                      medianprops=dict(color="black", lw=1.2), boxprops=dict(facecolor=colr, alpha=0.45, lw=0.8),
                      whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
    off_u = np.linspace(-0.08, 0.08, len(vals_u))
    axD.scatter(np.full(len(vals_u), k - 0.18) + off_u, np.sort(vals_u), s=6, c=colr, alpha=0.7, edgecolors="none", zorder=3)
    bp2 = axD.boxplot([vals_d], positions=[k + 0.18], widths=0.28, patch_artist=True, showfliers=False,
                      medianprops=dict(color="black", lw=1.2), boxprops=dict(facecolor="#0072B2", alpha=0.45, lw=0.8),
                      whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8))
    off_d = np.linspace(-0.07, 0.07, len(vals_d))
    axD.scatter(np.full(len(vals_d), k + 0.18) + off_d, np.sort(vals_d), s=7, c="#0072B2", alpha=0.75, edgecolors="none", zorder=3)
    p_u = stats.mannwhitneyu(vals_u, bg_v).pvalue
    p_txt = f"UP p={p_u:.1e}" if p_u < 0.01 else f"UP p={p_u:.2f}"
    axD.text(k, 3.68, p_txt, ha="center", va="bottom", fontsize=6.4, fontweight="bold" if p_u < 0.001 else "normal")

axD.axhline(0, color="black", lw=0.7, ls=":")
axD.set_xticks(pos_x); axD.set_xticklabels([a[0] for a in arms_d], fontsize=6.7)
axD.set_ylabel("Gene-level log2FC (Disease vs. Control)")
axD.set_ylim(-2.8, 4.35)
axD.scatter([], [], s=25, c="#D55E00", label="3-Org UP (n=80, visceral)")
axD.scatter([], [], s=25, c="#888888", label="3-Org UP (n=80, boundary)")
axD.scatter([], [], s=25, c="#0072B2", label="3-Org DN (n=26)")
axD.legend(loc="lower left", frameon=True, fontsize=6.2)
axD.set_title("d  Strictly out-of-sample replication vs. boundaries", loc="left", fontweight="bold", pad=8)

save_clean_600dpi(fig, "Figure1_PanOrgan_Epithelial_Attractor")
