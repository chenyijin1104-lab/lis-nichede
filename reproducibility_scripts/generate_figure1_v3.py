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
FIG_DIR = r".\figures_v3"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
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

mal = pd.read_csv(os.path.join(BASE, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
col = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "colon_ibd_state_lfcs.csv"), index_col=0)
psc = pd.read_csv(os.path.join(BASE, "liver_psc_pbc_gse247128", "liver_psc_pbc_lfcs.csv"), index_col=0)
skn = pd.read_csv(os.path.join(BASE, "organ5_skin_gse325137", "skin_keloid_lfcs.csv"), index_col=0)
u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()
mp3ca = pd.read_csv(os.path.join(BASE, "stage12_perturbseq_pilot", "gavish_3ca_41mp_orthogonality.csv"))
hdac_df = pd.read_csv(os.path.join(BASE, "stage14_hdac7_wdr5_escrt_deepdive", "layer1_hdac_family_and_switches_6organs_lfc.csv"), index_col=0)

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

fig = plt.figure(figsize=(13.2, 9.8))
gs = GridSpec(2, 2, figure=fig, width_ratios=[1.05, 1.15], height_ratios=[1.0, 1.05], wspace=0.34, hspace=0.40)

axA = fig.add_subplot(gs[0, 0])
cols_a = list(comb.columns); n_c = len(cols_a); mat_rho = np.eye(n_c)
for i in range(n_c):
    for j in range(n_c):
        if i == j: continue
        sub = comb[[cols_a[i], cols_a[j]]].dropna()
        sh = sub[(sub.iloc[:, 0].abs() > 0.5) & (sub.iloc[:, 1].abs() > 0.5)]
        mat_rho[i, j] = stats.spearmanr(sh.iloc[:, 0], sh.iloc[:, 1]).statistic if len(sh) >= 20 else stats.spearmanr(sub.iloc[:, 0], sub.iloc[:, 1]).statistic
imA = axA.imshow(mat_rho, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
for i in range(n_c):
    for j in range(n_c):
        v = mat_rho[i, j]
        axA.text(j, i, f"{v:.2f}" if i != j else "1.0", ha="center", va="center", fontsize=6.0, color="white" if abs(v) > 0.45 else "black")
axA.axhline(6.5, color="#111111", lw=1.4, ls="--"); axA.axvline(6.5, color="#111111", lw=1.4, ls="--")
axA.set_xticks(range(n_c)); axA.set_xticklabels(cols_a, rotation=38, ha="right", fontsize=6.5)
axA.set_yticks(range(n_c)); axA.set_yticklabels(cols_a, fontsize=6.5)
cbA = fig.colorbar(imA, ax=axA, fraction=0.042, pad=0.02); cbA.set_label("Spearman ρ (|log2FC| > 0.5)", fontsize=7)
axA.set_title("a  Cross-organ parenchymal convergence & lineage boundaries", loc="left", fontweight="bold", pad=8)

axB = fig.add_subplot(gs[0, 1])
lk = mal[["Liver_HepC6", "Kidney_aPT"]].dropna()
bg = lk.index.difference(u4_up + u4_dn)
axB.scatter(lk.loc[bg, "Liver_HepC6"], lk.loc[bg, "Kidney_aPT"], s=4, c="#D6D6D6", alpha=0.45, edgecolors="none", rasterized=True)
up_p = lk.index.intersection(u4_up); dn_p = lk.index.intersection(u4_dn)
axB.scatter(lk.loc[up_p, "Liver_HepC6"], lk.loc[up_p, "Kidney_aPT"], s=20, c="#D55E00", alpha=0.9, edgecolors="white", lw=0.35, label="58-UP core")
axB.scatter(lk.loc[dn_p, "Liver_HepC6"], lk.loc[dn_p, "Kidney_aPT"], s=20, c="#0072B2", alpha=0.9, edgecolors="white", lw=0.35, label="16-DN metabolic")
axB.axhline(0, color="#666666", lw=0.6, ls=":"); axB.axvline(0, color="#666666", lw=0.6, ls=":")
ann_b = {"ITGB6": (3.1, 4.3), "LAMC2": (3.7, 2.3), "KRT7": (4.5, 4.9), "HDAC7": (2.5, 0.55),
         "ITGAV": (2.7, 1.45), "SOX4": (1.5, 3.8), "ANXA1": (4.2, 3.2), "SELENBP1": (-2.4, -2.5), "HNF4A": (-0.9, -2.6)}
for g, (tx, ty) in ann_b.items():
    if g in lk.index:
        x, y = lk.loc[g, "Liver_HepC6"], lk.loc[g, "Kidney_aPT"]
        axB.annotate(g, (x, y), xytext=(tx, ty), fontsize=6.5, fontweight="bold" if g in ("HDAC7", "ITGB6", "HNF4A") else "normal",
                     fontstyle="italic", color="#8B0000" if g == "HDAC7" else "#111111",
                     arrowprops=dict(arrowstyle="-", lw=0.45, color="#555555"))
axB.text(0.03, 0.96, "27,033 shared genes: ρ = +0.322\n|log2FC|>1 both (n=420): ρ = +0.651\n91.4% same sign across germ layers",
         transform=axB.transAxes, va="top", fontsize=6.5, bbox=dict(boxstyle="round,pad=0.25", fc="#FFFDF7", ec="#BBBBBB", lw=0.6))
axB.set_xlim(-3.8, 6.2); axB.set_ylim(-4.2, 6.0)
axB.set_xlabel("Endoderm: Liver MASH Hep_C6 (log2FC)"); axB.set_ylabel("Mesoderm: Kidney CKD aPT (log2FC)")
axB.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=6.5)
axB.set_title("b  Germ-layer convergence (endoderm liver vs. mesoderm kidney)", loc="left", fontweight="bold", pad=8)

axC = fig.add_subplot(gs[1, 0])
top6 = mp3ca.sort_values("Jaccard", ascending=False).head(6)
key_zeros = mp3ca[mp3ca["MP"].isin(["EPITHELIAL_STRESS", "EPITHELIAL_EPISEN", "EPITHELIAL_CELL_CYCLE", "MACROPHAGES_UNFOLDED_PROTEIN_RESPONSE"])]
sub3 = pd.concat([top6, key_zeros]).drop_duplicates("MP").sort_values("Jaccard", ascending=True)
lbl_map = {
    "EPITHELIAL_EMT_LIKE_2": "Epithelial EMT-II (MP13)", "EPITHELIAL_EPI3": "Epithelial Epi3",
    "FIBROBLASTS_CAF_9": "Fibroblast CAF-9", "FIBROBLASTS_CAF_6": "Fibroblast CAF-6",
    "EPITHELIAL_EPI_2": "Epithelial Epi2", "EPITHELIAL_EMT_LIKE_1": "Epithelial EMT-I",
    "EPITHELIAL_STRESS": "Epithelial Stress", "EPITHELIAL_EPISEN": "Epithelial Senescence (EpiSen)",
    "EPITHELIAL_CELL_CYCLE": "Epithelial Cell Cycle", "MACROPHAGES_UNFOLDED_PROTEIN_RESPONSE": "Unfolded Protein Response (UPR)"
}
y_pos = np.arange(len(sub3))
cols_c = ["#D55E00" if j > 0.08 else ("#E69F00" if j > 0 else "#0072B2") for j in sub3["Jaccard"]]
axC.hlines(y_pos, 0, sub3["Jaccard"], color=cols_c, lw=2.0, alpha=0.85)
axC.scatter(sub3["Jaccard"], y_pos, s=36, c=cols_c, edgecolors="#222222", lw=0.4, zorder=4)
for yi, (_, row) in enumerate(sub3.iterrows()):
    axC.text(row["Jaccard"] + 0.0025, yi, f"{int(row['UP_overlap'])}/58 (J={row['Jaccard']:.3f})", va="center", fontsize=6.3, color="#222222")
axC.set_yticks(y_pos); axC.set_yticklabels([lbl_map.get(m, m) for m in sub3["MP"]], fontsize=6.6)
axC.set_xlim(0, 0.185); axC.set_xlabel("Jaccard overlap with 58-UP visceral attractor (108 Gavish 3CA MPs)")
axC.axvline(0.1134, color="#D55E00", lw=0.7, ls="--", alpha=0.5)
axC.set_title("c  Orthogonality to 108 3CA pan-cancer meta-programs", loc="left", fontweight="bold", pad=8)

gs_d = gs[1, 1].subgridspec(2, 1, height_ratios=[1.25, 0.85], hspace=0.54)
axD1 = fig.add_subplot(gs_d[0])
arms = [
    ("Liver PSC\n(Pure Hep)", psc["Liver_PSC_Hep"], "#D55E00"),
    ("Colon IBD\n(All Col.)", col["Colon_AllCol_IBD_vs_HC"], "#E69F00"),
    ("Heart\n(Fail CM)", mal["Heart_FailCM"], "#7F7F7F"),
    ("Skin Keloid\n(Kerat.)", skn["Skin_Keloid_vs_Ctrl_Ker"], "#56B4E9"),
]
core3 = mal[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos"]].dropna()
u3_up = core3[(core3["Liver_HepC6"] > 1.0) & (core3["Kidney_aPT"] > 1.0) & (core3["Lung_KRT17pos"] > 0.2)].index.tolist()
for idx, (nm, ser, clr) in enumerate(arms):
    vals = ser.reindex(u3_up).dropna().values
    axD1.boxplot([vals], positions=[idx], widths=0.42, patch_artist=True, showfliers=False,
                 medianprops=dict(color="#111111", lw=1.2), boxprops=dict(facecolor=clr, alpha=0.35, lw=0.8),
                 whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7))
    axD1.scatter(idx + det_jitter(len(vals)), vals, s=7, c=clr, alpha=0.75, edgecolors="none")
    axD1.text(idx, 3.18, f"med={np.median(vals):+.2f}", ha="center", fontsize=6.2, fontweight="bold" if idx < 2 else "normal")
axD1.axhline(0, color="#333333", lw=0.7, ls=":")
axD1.set_xticks(range(len(arms))); axD1.set_xticklabels([a[0] for a in arms], fontsize=6.8)
axD1.set_ylim(-1.6, 3.65); axD1.set_ylabel("3-organ 80-UP log2FC")
axD1.set_title("d  Out-of-sample replication & HDAC1–11 isoform uniqueness", loc="left", fontweight="bold", pad=6)

axD2 = fig.add_subplot(gs_d[1])
hdac_genes = ["HDAC7", "HDAC9", "HDAC2", "HDAC3", "HDAC1", "HDAC4", "HDAC5", "HDAC6", "HDAC8", "HDAC10", "HDAC11"]
h_cols = ["Liver_HepC6", "Liver_ALD_AC", "PSC_Liver_PSC_Hep", "Kidney_aPT", "Lung_KRT17pos", "Colon_Colon_InflamCol_", "Colon_Colon_LamininCol"]
h_lbls = ["Liv MASH", "Liv ALD", "Liv PSC", "Kid aPT", "Lng KRT17", "Col Infl", "Col Lam"]
h_mat = hdac_df.reindex(hdac_genes)[h_cols].values.T
cmap_h = plt.cm.RdBu_r.copy(); cmap_h.set_bad(color="#E0E0E0")
imD2 = axD2.imshow(np.ma.masked_invalid(h_mat), cmap=cmap_h, vmin=-2.0, vmax=2.0, aspect="auto")
axD2.set_xticks(range(len(hdac_genes))); axD2.set_xticklabels(hdac_genes, rotation=32, ha="right", fontsize=6.4, fontstyle="italic")
axD2.set_yticks(range(len(h_lbls))); axD2.set_yticklabels(h_lbls, fontsize=5.8)
axD2.add_patch(plt.Rectangle((-0.5, -0.5), 1.0, len(h_lbls), fill=False, edgecolor="#111111", lw=1.4))
for r_i in range(h_mat.shape[0]):
    for c_i in range(h_mat.shape[1]):
        v = h_mat[r_i, c_i]
        if c_i == 0 and np.isfinite(v):
            axD2.text(0, r_i, f"{v:+.1f}", ha="center", va="center", fontsize=5.2, color="white" if abs(v) > 1.0 else "black", fontweight="bold")
        elif not np.isfinite(v):
            axD2.text(c_i, r_i, "NA", ha="center", va="center", fontsize=4.8, color="#666666")
cbD2 = fig.colorbar(imD2, ax=axD2, fraction=0.032, pad=0.02); cbD2.set_label("log2FC (grey=NA)", fontsize=6.2)

save_clean_600dpi(fig, "Figure1_v3_Visceral_Attractor_and_Orthogonality")
