import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image
from scipy import stats
from sklearn.metrics import roc_curve, roc_auc_score
from statsmodels.duration.hazard_regression import PHReg

BASE = r".\results"
FIG_DIR = r".\figures_v3"
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.4,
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

liv = pd.read_csv(os.path.join(BASE, "stage6_clinical", "liver_gse135251_n216_scores.csv"), index_col=0).dropna(subset=["fibrosis", "Attr4_UP_DN", "Secreted10", "COL1A1"])
kid1 = pd.read_csv(os.path.join(BASE, "stage6_clinical", "kidney_gse137570_c1_n24_scores.csv"), index_col=0)
ibd = pd.read_csv(os.path.join(BASE, "stage10_clinical_expansion", "ibd_gse16879_colon_infliximab.csv"), index_col=0)
liv_hdac = pd.read_csv(os.path.join(BASE, "stage14_hdac7_wdr5_escrt_deepdive", "layer4_liver_masld_n216_hdac_clinical.csv"))
kid_sw = pd.read_csv(os.path.join(BASE, "stage14_hdac7_wdr5_escrt_deepdive", "layer4_kidney_ckd_tif_gfr_hdac.csv"))
d_f = pd.read_csv(os.path.join(BASE, "stage6_clinical", "lung_gse70866_GPL14550_ipf_survival.csv"), index_col=0).dropna(subset=["time_d", "event", "age", "sex", "gap", "Secreted10", "Attr4_UP_DN"])
d_l = pd.read_csv(os.path.join(BASE, "stage6_clinical", "lung_gse70866_GPL17077_ipf_survival.csv"), index_col=0).dropna(subset=["time_d", "event", "age", "sex", "gap", "Secreted10", "Attr4_UP_DN"])

fig = plt.figure(figsize=(13.6, 10.0))
gs = GridSpec(2, 2, figure=fig, wspace=0.33, hspace=0.40)

# Panel a: Liver MASH F0-F4 (GSE135251, n=216) + HDAC1-9 F0-F4 inset showing HDAC7 uniqueness!
gs_a = gs[0, 0].subgridspec(2, 1, height_ratios=[1.45, 0.72], hspace=0.46)
axA1 = fig.add_subplot(gs_a[0])
stages = [0, 1, 2, 3, 4]
pal_f = ["#56B4E9", "#80B1D3", "#FDB462", "#E66101", "#B2182B"]
for i, st in enumerate(stages):
    vals = liv[liv["fibrosis"] == st]["Attr4_UP_DN"].values
    axA1.boxplot([vals], positions=[i], widths=0.46, patch_artist=True, showfliers=False,
                 medianprops=dict(color="black", lw=1.2), boxprops=dict(facecolor=pal_f[i], alpha=0.58, lw=0.8))
    axA1.scatter(np.full(len(vals), i) + np.linspace(-0.14, 0.14, len(vals)), np.sort(vals), s=7, c=pal_f[i], alpha=0.75, edgecolors="white", lw=0.2)
axA1.set_xticks(range(5)); axA1.set_xticklabels([f"F{s} (n={(liv['fibrosis']==s).sum()})" for s in stages], fontsize=6.6)
axA1.set_ylabel("Attr4 score (0 collagen)"); axA1.set_ylim(-4.2, 2.75)
axA1.text(0.02, 0.96, "GSE135251 (n=216): " + r"KW $p=8.51\times 10^{-11}$, $\rho=+0.493$" + "\n" + r"F3–4 ROC: EpiInj10 0.817 vs COL1A1 0.701 ($p=1.16\times 10^{-4}$)",
          transform=axA1.transAxes, va="top", fontsize=6.0, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#BBBBBB"))
axA1.set_title("a  Liver MASH staging & HDAC7-unique clinical progression", loc="left", fontweight="bold", pad=6)

axA2 = fig.add_subplot(gs_a[1])
h_iso = ["HDAC7", "HDAC4", "HDAC2", "HDAC1", "HDAC5", "HDAC3", "HDAC9"]
sub_lh = liv_hdac.set_index("gene").reindex(h_iso)
xh = np.arange(len(h_iso))
cols_h = ["#D55E00" if g == "HDAC7" else "#999999" for g in h_iso]
axA2.axhline(0, color="#333333", lw=0.7, ls=":")
axA2.vlines(xh, 0, sub_lh["spearman_rho_F0_F4"], color=cols_h, lw=2.2)
axA2.scatter(xh, sub_lh["spearman_rho_F0_F4"], s=34, c=cols_h, edgecolors="#222222", lw=0.5, zorder=4)
axA2.text(0, sub_lh.loc["HDAC7", "spearman_rho_F0_F4"] + 0.03, "p=0.0010*", ha="center", fontsize=6.1, fontweight="bold", color="#8B0000")
axA2.set_xticks(xh); axA2.set_xticklabels(h_iso, fontsize=6.5, fontstyle="italic")
axA2.set_ylim(-0.12, 0.34); axA2.set_ylabel(r"F0–F4 $\rho$")

# Panel b: Kidney CKD Biopsy (GSE137570 C1 n=24) — Attr4 vs eGFR (top) + Clinical Switch Validation (bottom: HDAC7/XPO1 vs CHMP6/WDR5!)
gs_b = gs[0, 1].subgridspec(2, 1, height_ratios=[1.25, 0.92], hspace=0.48)
axB1 = fig.add_subplot(gs_b[0])
scB = axB1.scatter(kid1["Attr4_UP_DN"], kid1["GFR"], c=kid1["TIF"], cmap="YlOrRd", s=42, edgecolors="#222222", lw=0.5, zorder=4)
m_k = np.polyfit(kid1["Attr4_UP_DN"], kid1["GFR"], 1)
xk = np.linspace(kid1["Attr4_UP_DN"].min(), kid1["Attr4_UP_DN"].max(), 50)
axB1.plot(xk, m_k[0] * xk + m_k[1], color="#333333", lw=1.0, ls="--")
cbB = plt.colorbar(scB, ax=axB1, fraction=0.042, pad=0.02); cbB.set_label("TIF (%)", fontsize=6.3)
axB1.text(0.98, 0.96, r"eGFR $\rho=-0.870$ ($p=3.24\times 10^{-8}$)" + "\nAdj(Age+Sex+COL1A1): p=0.0033\nC2 Prog. AUC=0.917 | DKD AUC=0.975",
          transform=axB1.transAxes, ha="right", va="top", fontsize=5.8, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#BBBBBB"))
axB1.set_xlabel("Visceral epithelial Attr4 score"); axB1.set_ylabel("eGFR (ml/min)")
axB1.set_title("b  Kidney CKD biopsy progression & opposing switch/brake validation", loc="left", fontweight="bold", pad=6)

axB2 = fig.add_subplot(gs_b[1])
sw_k = ["HDAC7", "XPO1", "HDAC3", "WDR5", "CHMP6"]
sub_ks = kid_sw.set_index("gene").reindex(sw_k)
yk = np.arange(len(sw_k))
axB2.axvline(0, color="#222222", lw=0.7, ls=":")
axB2.scatter(sub_ks["rho_TIF_fibrosis"], yk - 0.14, s=36, c="#D55E00", marker="s", edgecolors="#222222", lw=0.4, label="Fibrosis (TIF %)")
axB2.scatter(sub_ks["rho_eGFR"], yk + 0.14, s=36, c="#0072B2", marker="o", edgecolors="#222222", lw=0.4, label="Renal function (eGFR)")
for idx, g in enumerate(sw_k):
    rt, pt, rg, pg = sub_ks.loc[g, ["rho_TIF_fibrosis", "p_TIF", "rho_eGFR", "p_eGFR"]]
    axB2.hlines(idx - 0.14, 0, rt, color="#D55E00", lw=1.4, alpha=0.75)
    axB2.hlines(idx + 0.14, 0, rg, color="#0072B2", lw=1.4, alpha=0.75)
    st_t = "*" if pt < 0.05 else ""; st_g = "*" if pg < 0.05 else ""
    axB2.text(0.84, idx, f"TIF {rt:+.2f}{st_t} | eGFR {rg:+.2f}{st_g}", va="center", ha="left", fontsize=5.6,
              color="#8B0000" if g in ("HDAC7", "XPO1") else ("#003366" if g in ("WDR5", "CHMP6") else "#666666"))
axB2.axhline(1.5, color="#888888", lw=0.7, ls="--"); axB2.axhline(2.5, color="#888888", lw=0.7, ls="--")
axB2.set_yticks(yk); axB2.set_yticklabels(sw_k, fontsize=6.7, fontstyle="italic", fontweight="bold")
axB2.invert_yaxis(); axB2.set_xlim(-0.88, 1.88); axB2.set_ylim(4.65, -0.65); axB2.set_xlabel("CKD biopsy Spearman ρ (GSE137570, n=24)")
axB2.legend(loc="lower right", bbox_to_anchor=(1.0, 1.02), ncol=2, fontsize=5.4, frameon=False, handletextpad=0.25, columnspacing=0.6)

# Panel c: Lung IPF Multicenter Mortality Forest + IPF XPO1 callout
axC = fig.add_subplot(gs[1, 0])
forest_items = []
for lbl, df_s, sc, colr in [
    ("Discovery (Freiburg+Siena, n=112)\nEpiInjury10 [Adj Age+Sex+GAP]", d_f, "Secreted10", "#D55E00"),
    ("External Held-Out (Leuven, n=64)\nEpiInjury10 [Adj Age+Sex+GAP]", d_l, "Secreted10", "#B2182B"),
    ("Discovery (Freiburg+Siena, n=112)\nAttr4 [Adj Age+Sex+GAP]", d_f, "Attr4_UP_DN", "#0072B2"),
    ("External Held-Out (Leuven, n=64)\nAttr4 [Adj Age+Sex+GAP]", d_l, "Attr4_UP_DN", "#888888"),
]:
    xz = (df_s[sc] - df_s[sc].mean()) / df_s[sc].std()
    X = np.column_stack([xz.values, df_s["age"].values, df_s["sex"].values, df_s["gap"].values])
    fit = PHReg(df_s["time_d"].values, X, status=df_s["event"].values).fit()
    b, se, p = float(fit.params[0]), float(fit.bse[0]), float(fit.pvalues[0])
    forest_items.append((lbl, np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), p, colr))
y_f = np.arange(len(forest_items))
axC.axvline(1.0, color="black", lw=0.8, ls="--")
for y, (lbl, hr, lo, hi, p, colr) in zip(y_f, forest_items):
    axC.errorbar([hr], [y], xerr=[[hr - lo], [hi - hr]], fmt="o", color=colr, markersize=6.5, capsize=3, lw=1.4)
    axC.text(hi + 0.06, y, f"HR={hr:.2f} (p={p:.1e})" if p < 0.01 else f"HR={hr:.2f} (p={p:.2f})", va="center", fontsize=6.3, color=colr, fontweight="bold" if p < 0.01 else "normal")
axC.set_yticks(y_f); axC.set_yticklabels([f[0] for f in forest_items], fontsize=6.4)
axC.set_ylim(4.65, -0.55); axC.set_xlim(0.45, 3.85)
axC.set_xlabel("Multivariable Cox Hazard Ratio per 1-SD (95% CI)")
axC.text(0.50, 0.04, "Frozen Cox (Disc. -> Leuven): C-index 0.709 (GAP) -> 0.793 (GAP+EpiInj10)\n"
         + r"IPF GSE32537 (n=119 vs 50 ctrl): Attr4 AUC=0.931; XPO1 d=+0.726 ($p=2.1\times 10^{-4}$)" + "\n"
         + r"LGRC GSE47460 (n=582): ILD AUC=0.737 ($p=1.2\times 10^{-10}$), DLCO $\rho=-0.274$",
         transform=axC.transAxes, ha="center", va="bottom", fontsize=5.8, bbox=dict(boxstyle="round,pad=0.25", fc="#F7FAFC", ec="#888888"))
axC.set_title("c  Lung IPF multicenter mortality & XPO1 validation", loc="left", fontweight="bold", pad=8)

# Panel d: Colon IBD Anti-TNF Prediction & Longitudinal Reversal
axD = fig.add_subplot(gs[1, 1])
resp_c = [c for c in ibd.columns if "response" in c][0]
time_c = [c for c in ibd.columns if "before or after" in c][0]
grps_ibd = [
    ("Control\n(n=6)", ibd[ibd["disease"].str.contains("Control", case=False, na=False)]["Attr4"].values, "#009E73"),
    ("Resp.\nPre-IFX", ibd[ibd[time_c].str.contains("Before", case=False, na=False) & ibd[resp_c].str.contains("Yes", case=False, na=False)]["Attr4"].values, "#56B4E9"),
    ("Resp.\nPost-IFX", ibd[ibd[time_c].str.contains("After", case=False, na=False) & ibd[resp_c].str.contains("Yes", case=False, na=False)]["Attr4"].values, "#0072B2"),
    ("Non-Resp.\nPre-IFX", ibd[ibd[time_c].str.contains("Before", case=False, na=False) & ibd[resp_c].str.contains("No", case=False, na=False)]["Attr4"].values, "#E69F00"),
    ("Non-Resp.\nPost-IFX", ibd[ibd[time_c].str.contains("After", case=False, na=False) & ibd[resp_c].str.contains("No", case=False, na=False)]["Attr4"].values, "#D55E00"),
]
for i, (lbl, vals, colr) in enumerate(grps_ibd):
    axD.boxplot([vals], positions=[i], widths=0.45, patch_artist=True, showfliers=False,
                medianprops=dict(color="black", lw=1.2), boxprops=dict(facecolor=colr, alpha=0.55, lw=0.8))
    axD.scatter(np.full(len(vals), i) + np.linspace(-0.14, 0.14, len(vals)), np.sort(vals), s=13, c=colr, edgecolors="white", lw=0.3, zorder=4)
axD.axhline(0, color="k", lw=0.6, ls=":")
axD.annotate("", xy=(2, -1.85), xytext=(1, -1.85), arrowprops=dict(arrowstyle="<->", color="#0072B2", lw=1.0))
axD.text(1.5, -2.35, "Paired R (n=19)\n" + r"$p = 2.67 \times 10^{-5}$", ha="center", fontsize=6.0, color="#0072B2", fontweight="bold")
axD.annotate("", xy=(3, 1.88), xytext=(1, 1.88), arrowprops=dict(arrowstyle="<->", color="#B2182B", lw=1.0))
axD.text(2.0, 2.02, r"Baseline NR prediction (n=43): AUROC = 0.861 ($p = 5.58 \times 10^{-5}$)", ha="center", fontsize=6.0, color="#B2182B", fontweight="bold")
axD.set_xticks(range(5)); axD.set_xticklabels([f"{g[0]}\n(n={len(g[1])})" if "n=" not in g[0] else g[0] for g in grps_ibd], fontsize=6.4)
axD.set_ylabel("Colonic mucosal Attr4 score"); axD.set_ylim(-3.45, 2.55)
axD.text(0.50, 0.03, "N=49 unique patients (91 biopsies) | Paired NR p=0.0035 | GSE73661 (n=67 W0 UC): non-healer AUC=0.696",
         transform=axD.transAxes, ha="center", va="bottom", fontsize=5.6, bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#BBBBBB"))
axD.set_title("d  Colon IBD anti-TNF resistance & paired reversal (GSE16879)", loc="left", fontweight="bold", pad=8)

save_clean_600dpi(fig, "Figure5_v3_Clinical_Translation_and_Switch_Validation")
