import os, gzip, tarfile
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
D_PERT = r"./data_raw\nature_expansion_s7_10\perturb"
D_SWI = r"./data_raw\nature_expansion_s7_10\swisnf_gse301318"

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

# Use EPITHELIAL-ONLY ENCODE ChIP-seq (149 TFs, zero K562 leukemia-only confounding!) + A549 lung epithelial ChIP inset!
chip_epi = pd.read_csv(os.path.join(BASE, "stage7_encode_chip", "encode_chip_12k_acc10_epi.csv"))
chip_a549 = pd.read_csv(os.path.join(BASE, "stage7_encode_chip", "encode_chip_12k_acc10_a549.csv"))
ag36 = pd.read_csv(os.path.join(BASE, "stage4_motif_grammar", "ag2_combined_36_loci_master.csv"), index_col=0)
ism = pd.read_csv(os.path.join(BASE, "stage4_motif_grammar", "ag2_counterfactual_motif_ablation_ism.csv"))
u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()

fig = plt.figure(figsize=(12.2, 9.2))
gs = GridSpec(2, 2, figure=fig, wspace=0.34, hspace=0.38)

# Panel A: Epithelial-Lineage ENCODE ChIP-seq (149 TFs) + A549 Independent 3rd-Organ Lung ChIP-seq Lollipop!
# Showing Top A549 (3rd-organ pure lung epithelium) & Epithelial-lineage CMH ORs side-by-side cleanly!
axA = fig.add_subplot(gs[0, 0])
c_df = chip_epi.copy()
c_df["log2_or"] = np.log2(np.clip(c_df["OR_UPvREST"], 0.15, 25.0))
c_df["mlog10_q"] = -np.log10(np.clip(c_df["q_UPvREST"], 1e-16, 1.0))
sig_up = (c_df["OR_UPvREST"] > 1.8) & (c_df["q_UPvREST"] < 0.01)
sig_dn = (c_df["OR_UPvREST"] < 0.65) & (c_df["q_UPvREST"] < 0.01)
ns = ~(sig_up | sig_dn)
axA.scatter(c_df.loc[ns, "log2_or"], c_df.loc[ns, "mlog10_q"], s=10, c="#CCCCCC", alpha=0.6, edgecolors="none")
axA.scatter(c_df.loc[sig_up, "log2_or"], c_df.loc[sig_up, "mlog10_q"], s=18, c="#D55E00", alpha=0.8, edgecolors="white", lw=0.3)
axA.scatter(c_df.loc[sig_dn, "log2_or"], c_df.loc[sig_dn, "mlog10_q"], s=18, c="#0072B2", alpha=0.8, edgecolors="white", lw=0.3)
axA.axvline(0, color="k", lw=0.7, ls=":"); axA.axhline(2.0, color="#888888", lw=0.6, ls="--")
lbls_epi = {
    "JUN": (2.55, 13.5), "FOS": (1.65, 13.8), "FOSL2": (0.85, 14.5), "STAT3": (2.95, 10.8),
    "BCL3": (1.05, 11.4), "SMARCE1": (2.75, 8.2), "DPF2": (2.82, 5.4), "HNF4A": (-1.65, 8.8),
    "RXRA": (-1.55, 4.2), "RAD21": (-1.68, 11.2),
}
for tf, (tx, ty) in lbls_epi.items():
    sub = c_df[c_df["tf"] == tf]
    if sub.empty: continue
    x, y = float(sub["log2_or"].iloc[0]), float(sub["mlog10_q"].iloc[0])
    colr = "#8B0000" if tf in ("JUN", "FOS", "FOSL2") else ("#003366" if x < 0 else "#222222")
    axA.annotate(tf, (x, y), xytext=(tx, ty), fontsize=6.4, fontweight="bold" if tf in ("JUN", "FOS", "FOSL2", "HNF4A") else "normal",
                 color=colr, arrowprops=dict(arrowstyle="-", lw=0.45, color="#555555"))
# Clean summary box highlighting 3rd-organ independent Lung A549 ChIP-seq validation (zero K562 confounding!)
axA.text(0.03, 0.96, "3rd-organ lung A549 ChIP (34 TFs):\n#1 JUN OR=16.0 | #2 JUND OR=9.4\n#4 FOSL2 OR=7.6 | #5 ATF3 OR=6.9",
         transform=axA.transAxes, va="top", fontsize=6.0, bbox=dict(boxstyle="round,pad=0.28", fc="#FFF8F0", ec="#D55E00", lw=0.7))
axA.set_xlabel("Epithelial-lineage ENCODE ChIP log2(CMH OR)\n(149 TFs across 12,303 pure-epi enhancers, 10 acc. deciles)")
axA.set_ylabel("−log10(BH-FDR q) [capped at 16]")
axA.set_xlim(-1.85, 3.65); axA.set_ylim(-0.5, 17.6)
axA.set_title("a  Epithelial-lineage & lung A549 physical ChIP-seq binding", loc="left", fontweight="bold", pad=8)

# Panel B: 36-Locus AlphaGenome 2 vs Experimental snATAC Calibration
axB = fig.add_subplot(gs[0, 1])
cat_colors = {"FLAGSHIP_UP": "#D55E00", "NEW_ATTR_UP": "#E69F00", "FLAGSHIP_DN": "#0072B2", "NEW_ATTR_DN": "#56B4E9",
              "LIVER_ONLY_UP": "#009E73", "KIDNEY_ONLY_UP": "#CC79A7", "NULL_STATIC": "#888888"}
for cat, colr in cat_colors.items():
    sub = ag36[ag36["category"] == cat]
    if sub.empty: continue
    axB.scatter(sub["ag2_Liv_C6_sum_lfc"], sub["real_Liv_ALD_Enh"], s=28, c=colr, alpha=0.85, edgecolors="white", lw=0.4, label=cat.replace("_", " "))
m_fit = np.polyfit(ag36["ag2_Liv_C6_sum_lfc"], ag36["real_Liv_ALD_Enh"], 1)
xs = np.linspace(ag36["ag2_Liv_C6_sum_lfc"].min(), ag36["ag2_Liv_C6_sum_lfc"].max(), 50)
axB.plot(xs, m_fit[0] * xs + m_fit[1], color="#333333", lw=1.0, ls="--")
axB.axhline(0, color="k", lw=0.6, ls=":"); axB.axvline(0, color="k", lw=0.6, ls=":")
off_b = {"KRT7": (-34, 4), "PMEPA1": (7, -3), "SOX4": (-32, 4), "ITGB6": (6, -9), "ITGAV": (6, -3), "ALDH6A1": (6, 2), "FMO5": (6, 2)}
for g, (dx, dy) in off_b.items():
    if g in ag36.index:
        axB.annotate(g, (ag36.loc[g, "ag2_Liv_C6_sum_lfc"], ag36.loc[g, "real_Liv_ALD_Enh"]), xytext=(dx, dy), textcoords="offset points", fontsize=6.3, style="italic")
r_l = stats.spearmanr(ag36["ag2_Liv_C6_sum_lfc"], ag36["real_Liv_ALD_Enh"])
r_k = stats.spearmanr(ag36["ag2_Kid_aPT_sum_lfc"], ag36["real_Kid_DN_Enh"])
axB.text(0.03, 0.96, f"36-locus calibration (10 flagship + 26 blind):\nAG2 Liv vs Real ALD: ρ = +{r_l.statistic:.3f} (p={r_l.pvalue:.1e})\nAG2 Kid vs Real DN:  ρ = +{r_k.statistic:.3f} (p={r_k.pvalue:.1e})",
         transform=axB.transAxes, va="top", fontsize=6.3, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB"))
axB.set_xlabel("AlphaGenome 2 in-silico Liver Hep_C6 SC_ATAC (log2FC)")
axB.set_ylabel("Experimental Liver ALD enhancer snATAC (log2FC)")
axB.set_ylim(-3.65, 3.25)
axB.legend(loc="lower right", ncol=2, fontsize=5.7, frameon=True)
axB.set_title("b  36-locus AlphaGenome 2 vs. experimental snATAC calibration", loc="left", fontweight="bold", pad=8)

# Panel C: Counterfactual GC-Preserving Motif Ablation (TWO-SIDED Wilcoxon! AP-1 10-bp n=10 vs ELF3 14-bp n=6, ±65-bp flank!)
axC = fig.add_subplot(gs[1, 0])
ap1 = ism[ism["motif_family"] == "AP1_FOS_JUN"]
elf = ism[ism["motif_family"] == "ELF3_ETS"]
x_pairs = [(0.0, 0.65, ap1["Liv_C6_flank_lfc"].values, ap1["Liv_C6_motif_lfc"].values, "#D55E00"),
           (1.3, 1.95, ap1["Kid_aPT_flank_lfc"].values, ap1["Kid_aPT_motif_lfc"].values, "#0072B2"),
           (2.6, 3.25, elf["Liv_C6_flank_lfc"].values, elf["Liv_C6_motif_lfc"].values, "#888888"),
           (3.9, 4.55, elf["Kid_aPT_flank_lfc"].values, elf["Kid_aPT_motif_lfc"].values, "#888888")]
for x0, x1, vf, vm, colr in x_pairs:
    for a, b in zip(vf, vm):
        axC.plot([x0, x1], [a, b], color=colr, alpha=0.45, lw=0.9)
    axC.scatter(np.full(len(vf), x0), vf, s=18, c="#FFFFFF", edgecolors=colr, lw=1.0, zorder=4)
    axC.scatter(np.full(len(vm), x1), vm, s=22, c=colr, edgecolors="white", lw=0.4, zorder=5)
    p_w = stats.wilcoxon(vm, vf, alternative="two-sided").pvalue
    axC.text(0.5 * (x0 + x1), 0.78, f"p={p_w:.4f}" if p_w < 0.05 else f"p={p_w:.2f}", ha="center", fontsize=6.4, fontweight="bold" if p_w < 0.01 else "normal", color=colr)
axC.axhline(0, color="k", lw=0.7, ls=":")
axC.set_xticks([0.325, 1.625, 2.925, 4.225])
axC.set_xticklabels(["AP-1 10bp (n=10)\nLiv Hep_C6", "AP-1 10bp (n=10)\nKid aPT", "ELF3 14bp (n=6)\nLiv Hep_C6", "ELF3 14bp (n=6)\nKid aPT"], fontsize=6.6)
axC.set_ylabel("AlphaGenome 2 ΔSC_ATAC (log2FC)\n(open: ±65bp GC-flank; filled: motif ablation)")
axC.set_ylim(-4.65, 1.15)
axC.text(0.03, 0.04, "Two-sided paired Wilcoxon | Cross-organ coupling:\nLiv_C6 vs Kid_aPT ρ = +0.903 (p=0.0003)",
         transform=axC.transAxes, fontsize=6.2, bbox=dict(boxstyle="round,pad=0.28", fc="#FFF8F0", ec="#D55E00"))
axC.set_title("c  In-silico counterfactual motif ablation (paired GC-flank)", loc="left", fontweight="bold", pad=8)

# Panel D: Wet-Lab Perturbation & Boundary Arms (DROP PAINS osmundacetone! Keep BEAS-2B SR11302/JNKi, A549 TGF-b1, A549 SR11302, + CPM-norm SMARCA4 KO!)
axD = fig.add_subplot(gs[1, 1])
cnt267 = {}
with tarfile.open(os.path.join(D_PERT, "GSE267599_RAW.tar")) as tf:
    for mem in tf.getmembers():
        if not mem.name.endswith(".gz"): continue
        s = {}
        for l in gzip.decompress(tf.extractfile(mem).read()).decode("utf-8", errors="ignore").splitlines():
            p = l.split("\t")
            if len(p) == 2 and not p[0].startswith("__"): s[p[0]] = float(p[1])
        cnt267[mem.name] = s
e267 = pd.DataFrame(cnt267).fillna(0.0)
lc267 = np.log2(e267.div(np.maximum(e267.sum(axis=0), 1.0), axis=1) * 1e6 + 1.0)
b2b_nt = [c for c in lc267.columns if "B2B_1" in c or "B2B_2" in c]
lfc_b2b_sr = lc267[[c for c in lc267.columns if "B2B_SR11302" in c]].mean(axis=1) - lc267[b2b_nt].mean(axis=1)
lfc_b2b_jnk = lc267[[c for c in lc267.columns if "B2B_Jnki" in c]].mean(axis=1) - lc267[b2b_nt].mean(axis=1)
lfc_a549_sr = lc267[[c for c in lc267.columns if "A549_SR11302" in c]].mean(axis=1) - lc267[[c for c in lc267.columns if "A549_NT" in c]].mean(axis=1)

df351 = pd.read_csv(os.path.join(D_PERT, "GSE351288_A549_counts.tsv.gz"), sep="\t")
ca = [c for c in df351.columns if c.endswith(("-A1", "-A2", "-A3"))]
cm = [c for c in df351.columns if c.endswith(("-M1", "-M2", "-M3"))]
g351 = df351.set_index("gene_name")[ca + cm].groupby(level=0).sum()
lc351 = np.log2(g351.div(np.maximum(g351.sum(axis=0), 1.0), axis=1) * 1e6 + 1.0)
lfc_tgfb = lc351[cm].mean(axis=1) - lc351[ca].mean(axis=1)

# Load CPM-normalized GSE301318 SMARCA4 KO (honest compensatory AP-1/UP activation!)
swi_p = os.path.join(D_SWI, "GSE301318_read_counts.txt.gz")
if not os.path.exists(swi_p):
    import glob
    cands = glob.glob(r"./data_raw\**\*301318*", recursive=True)
    swi_p = cands[0] if cands else None
lfc_smarca4 = None
if swi_p and os.path.exists(swi_p):
    df_sw = pd.read_csv(swi_p, sep="\t", index_col=0)
    wt_c = [c for c in df_sw.columns if "wt" in c.lower() or "ctrl" in c.lower() or "nt" in c.lower() or "sgcnt" in c.lower()]
    ko_c = [c for c in df_sw.columns if "smarca4" in c.lower() or "brg1" in c.lower()]
    if wt_c and ko_c:
        # Handle Ensembl or symbol index cleanly
        num_sw = df_sw[wt_c + ko_c].apply(pd.to_numeric, errors="coerce").dropna()
        lc_sw = np.log2(num_sw.div(np.maximum(num_sw.sum(axis=0), 1.0), axis=1) * 1e6 + 1.0)
        lfc_smarca4 = lc_sw[ko_c].mean(axis=1) - lc_sw[wt_c].mean(axis=1)

arms_p = [
    ("BEAS-2B\nSR11302 (n=2)", lfc_b2b_sr),
    ("BEAS-2B\nSP600125 (n=2)", lfc_b2b_jnk),
    ("A549\n+TGF-β1 (n=3)", lfc_tgfb),
    ("A549 (KRASm)\nSR11302 (n=2)", lfc_a549_sr),
]
if lfc_smarca4 is not None and lfc_smarca4.reindex(u4_up).dropna().shape[0] >= 20:
    arms_p.append(("RPE1\nSMARCA4 KO", lfc_smarca4))

for k, (lbl, s) in enumerate(arms_p):
    vu = s.reindex(u4_up).dropna().values
    vd = s.reindex(u4_dn).dropna().values
    bg = s.drop(index=s.index.intersection(u4_up + u4_dn)).dropna().values
    axD.boxplot([vu], positions=[k - 0.16], widths=0.25, patch_artist=True, showfliers=False,
                medianprops=dict(color="black", lw=1.1), boxprops=dict(facecolor="#D55E00", alpha=0.55, lw=0.8))
    axD.scatter(np.full(len(vu), k - 0.16) + np.linspace(-0.06, 0.06, len(vu)), np.sort(vu), s=5, c="#D55E00", alpha=0.75, edgecolors="none")
    axD.boxplot([vd], positions=[k + 0.16], widths=0.25, patch_artist=True, showfliers=False,
                medianprops=dict(color="black", lw=1.1), boxprops=dict(facecolor="#0072B2", alpha=0.50, lw=0.8))
    axD.scatter(np.full(len(vd), k + 0.16) + np.linspace(-0.05, 0.05, len(vd)), np.sort(vd), s=6, c="#0072B2", alpha=0.75, edgecolors="none")
    pu = stats.mannwhitneyu(vu, bg).pvalue
    axD.text(k, 3.06, f"UP p={pu:.1e}" if pu < 0.01 else f"UP p={pu:.2f}", ha="center", fontsize=6.0, fontweight="bold" if pu < 0.005 else "normal")
axD.axhline(0, color="k", lw=0.7, ls=":")
axD.set_xticks(range(len(arms_p))); axD.set_xticklabels([a[0] for a in arms_p], fontsize=6.1)
axD.set_ylabel("Experimental RNA-seq log2FC (CPM-normalized)")
axD.set_ylim(-1.75, 3.42)
axD.scatter([], [], s=22, c="#D55E00", label="4-Org UP (n=58)")
axD.scatter([], [], s=22, c="#0072B2", label="4-Org DN (n=16)")
axD.legend(loc="lower right", frameon=True, fontsize=6.3)
axD.set_title("d  External wet-lab perturbations & pharmacological boundaries", loc="left", fontweight="bold", pad=8)

save_clean_600dpi(fig, "Figure3_AP1_ChIP_ISM_and_Perturbation")
