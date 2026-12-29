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

BASE = r".\results"
FIG_DIR = r".\figures"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.6,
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
lgrc = pd.read_csv(os.path.join(BASE, "stage10_clinical_expansion", "lung_gse47460_GPL14550_scores.csv"), index_col=0)

fig = plt.figure(figsize=(11.8, 9.0))
gs = GridSpec(2, 2, figure=fig, wspace=0.30, hspace=0.36)

# Panel A: Liver MASH F0-F4 (GSE135251, n=216) Weissgerber box+points + Inset DeLong ROC (Sec10 vs COL1A1)
axA = fig.add_subplot(gs[0, 0])
stages = [0, 1, 2, 3, 4]
pal_f = ["#56B4E9", "#80B1D3", "#FDB462", "#E66101", "#B2182B"]
for i, st in enumerate(stages):
    vals = liv[liv["fibrosis"] == st]["Attr4_UP_DN"].values
    axA.boxplot([vals], positions=[i], widths=0.45, patch_artist=True, showfliers=False,
                medianprops=dict(color="black", lw=1.2), boxprops=dict(facecolor=pal_f[i], alpha=0.6, lw=0.8))
    axA.scatter(np.full(len(vals), i) + np.linspace(-0.14, 0.14, len(vals)), np.sort(vals), s=8, c=pal_f[i], alpha=0.75, edgecolors="white", lw=0.2)
axA.set_xticks(range(5)); axA.set_xticklabels([f"F{s}\n(n={(liv['fibrosis']==s).sum()})" for s in stages], fontsize=7)
axA.set_ylabel("Visceral epithelial Attr4 score (zero collagen)")
axA.set_ylim(-4.25, 2.75)
axA.text(0.03, 0.96, "GSE135251 (n=216)\n" + r"KW p = $8.51 \times 10^{-11}$ | $\rho$ = +0.493" + "\n" + r"Adj(NAS+COL1A1): p = $8.70 \times 10^{-6}$",
         transform=axA.transAxes, va="top", fontsize=6.2, bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#BBBBBB"))
# ROC inset cleanly placed in lower-right whitespace below F2-F4 boxes
ins = axA.inset_axes([0.56, 0.05, 0.41, 0.28])
y_adv = (liv["fibrosis"] >= 3).astype(int)
fpr1, tpr1, _ = roc_curve(y_adv, liv["Secreted10"])
fpr2, tpr2, _ = roc_curve(y_adv, liv["COL1A1"])
ins.plot(fpr1, tpr1, color="#D55E00", lw=1.4, label=f"EpiInj10 {roc_auc_score(y_adv, liv['Secreted10']):.3f}")
ins.plot(fpr2, tpr2, color="#666666", lw=1.1, ls="--", label=f"COL1A1 {roc_auc_score(y_adv, liv['COL1A1']):.3f}")
ins.plot([0, 1], [0, 1], color="#CCCCCC", lw=0.6)
ins.set_title("F3–4 ROC (DeLong p=1.2e-4)", fontsize=5.8, pad=2)
ins.tick_params(labelsize=5.5); ins.legend(loc="lower right", fontsize=5.2, frameon=False)
axA.set_title("a  Liver MASH biopsy fibrosis staging (GSE135251, n=216)", loc="left", fontweight="bold", pad=8)

# Panel B: Kidney CKD Biopsy eGFR (GSE137570 C1 n=24, rho=-0.870) colored by TIF%
axB = fig.add_subplot(gs[0, 1])
scB = axB.scatter(kid1["Attr4_UP_DN"], kid1["GFR"], c=kid1["TIF"], cmap="YlOrRd", s=45, edgecolors="#222222", lw=0.5, zorder=4)
m_k = np.polyfit(kid1["Attr4_UP_DN"], kid1["GFR"], 1)
xk = np.linspace(kid1["Attr4_UP_DN"].min(), kid1["Attr4_UP_DN"].max(), 50)
axB.plot(xk, m_k[0] * xk + m_k[1], color="#333333", lw=1.1, ls="--")
cbB = plt.colorbar(scB, ax=axB, fraction=0.045, pad=0.03)
cbB.set_label("Tubulointerstitial fibrosis (%)", fontsize=6.8)
axB.text(0.97, 0.96,
         r"GSE137570 C1 (n=24): eGFR $\rho = -0.870$ (p=$3.24 \times 10^{-8}$)" + "\n"
         "  Adj(Age+Sex+COL1A1): Attr4 p=0.0033 (COL1A1 p=0.82)\n"
         "GSE137570 C2 Progression (n=17): EpiInj10 AUROC = 0.917\n"
         "GSE30529 DKD Tubules (n=22): EpiInj10 AUROC = 0.975",
         transform=axB.transAxes, ha="right", va="top", fontsize=5.9, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#BBBBBB", alpha=0.94))
axB.set_xlabel("Visceral epithelial Attr4 score (zero collagen)")
axB.set_ylabel(r"Estimated GFR (ml/min/1.73 m$^2$)")
axB.set_title("b  Kidney CKD renal function & progression (GSE137570/30529)", loc="left", fontweight="bold", pad=8)

# Panel C: Lung IPF Multicenter Mortality (GSE70866 Discovery n=112 + Held-Out Leuven n=64) Forest + LGRC DLCO
axC = fig.add_subplot(gs[1, 0])
# Plot exact Age+Sex+GAP-adjusted Cox HRs & 95% CIs (from statsmodels PHReg on authentic GSE70866 CSVs!)
from statsmodels.duration.hazard_regression import PHReg
d_f = pd.read_csv(os.path.join(BASE, "stage6_clinical", "lung_gse70866_GPL14550_ipf_survival.csv"), index_col=0).dropna(subset=["time_d", "event", "age", "sex", "gap", "Secreted10", "Attr4_UP_DN"])
d_l = pd.read_csv(os.path.join(BASE, "stage6_clinical", "lung_gse70866_GPL17077_ipf_survival.csv"), index_col=0).dropna(subset=["time_d", "event", "age", "sex", "gap", "Secreted10", "Attr4_UP_DN"])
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
    axC.text(hi + 0.06, y, f"HR={hr:.2f} (p={p:.1e})" if p < 0.01 else f"HR={hr:.2f} (p={p:.2f})", va="center", fontsize=6.4, color=colr, fontweight="bold" if p < 0.01 else "normal")
axC.set_yticks(y_f); axC.set_yticklabels([f[0] for f in forest_items], fontsize=6.4)
axC.set_ylim(4.45, -0.55); axC.set_xlim(0.45, 3.70)
axC.set_xlabel("Multivariable Cox Hazard Ratio per 1-SD (95% CI)")
axC.text(0.50, 0.04, "Frozen Cox (Disc. → Leuven): C-index 0.709 (GAP) → 0.793 (GAP+EpiInj10)\n" + r"Lung LGRC (GSE47460, n=582): ILD AUC=0.737 (p=$1.2 \times 10^{-10}$), DLCO $\rho=-0.274$ (p=$3.2 \times 10^{-4}$)",
         transform=axC.transAxes, ha="center", va="bottom", fontsize=5.8, bbox=dict(boxstyle="round,pad=0.28", fc="#F7FAFC", ec="#888888"))
axC.set_title("c  Lung IPF multicenter mortality & LGRC severity", loc="left", fontweight="bold", pad=8)

# Panel D: Colon IBD In-Vivo Anti-TNF (Infliximab, GSE16879, n=91 colon biopsies) Prediction & Reversal!
axD = fig.add_subplot(gs[1, 1])
resp_c = [c for c in ibd.columns if "response" in c][0]
time_c = [c for c in ibd.columns if "before or after" in c][0]
grps_ibd = [
    ("Control\n(n=6)", ibd[ibd["disease"].str.contains("Control", case=False, na=False)]["Attr4"].values, "#009E73"),
    ("Responder\nPre-IFX", ibd[ibd[time_c].str.contains("Before", case=False, na=False) & ibd[resp_c].str.contains("Yes", case=False, na=False)]["Attr4"].values, "#56B4E9"),
    ("Responder\nPost-IFX", ibd[ibd[time_c].str.contains("After", case=False, na=False) & ibd[resp_c].str.contains("Yes", case=False, na=False)]["Attr4"].values, "#0072B2"),
    ("Non-Resp.\nPre-IFX", ibd[ibd[time_c].str.contains("Before", case=False, na=False) & ibd[resp_c].str.contains("No", case=False, na=False)]["Attr4"].values, "#E69F00"),
    ("Non-Resp.\nPost-IFX", ibd[ibd[time_c].str.contains("After", case=False, na=False) & ibd[resp_c].str.contains("No", case=False, na=False)]["Attr4"].values, "#D55E00"),
]
for i, (lbl, vals, colr) in enumerate(grps_ibd):
    axD.boxplot([vals], positions=[i], widths=0.45, patch_artist=True, showfliers=False,
                medianprops=dict(color="black", lw=1.2), boxprops=dict(facecolor=colr, alpha=0.55, lw=0.8))
    axD.scatter(np.full(len(vals), i) + np.linspace(-0.14, 0.14, len(vals)), np.sort(vals), s=13, c=colr, edgecolors="white", lw=0.3, zorder=4)
axD.axhline(0, color="k", lw=0.6, ls=":")
# Annotate key contrasts with TRUE PAIRED Wilcoxon (n=19 paired R, n=23 paired NR; N=49 unique patients, 91 biopsies!)
axD.annotate("", xy=(2, -1.85), xytext=(1, -1.85), arrowprops=dict(arrowstyle="<->", color="#0072B2", lw=1.0))
axD.text(1.5, -2.28, "Paired R (n=19)\n" + r"p = $2.67 \times 10^{-5}$", ha="center", fontsize=6.0, color="#0072B2", fontweight="bold")
axD.annotate("", xy=(3, 1.88), xytext=(1, 1.88), arrowprops=dict(arrowstyle="<->", color="#B2182B", lw=1.0))
axD.text(2.0, 2.00, r"Baseline NR prediction (n=43): AUROC = 0.861 (p = $5.58 \times 10^{-5}$)", ha="center", fontsize=6.1, color="#B2182B", fontweight="bold")
axD.set_xticks(range(5)); axD.set_xticklabels([f"{g[0]}\n(n={len(g[1])})" if "n=" not in g[0] else g[0] for g in grps_ibd], fontsize=6.4)
axD.set_ylabel("Colonic mucosal Attr4 score")
axD.set_ylim(-3.35, 2.52)
axD.text(0.50, 0.03, "N=49 unique patients (91 biopsies) | Paired NR p=0.0035 | GSE73661 (n=67 W0 UC): non-healer AUC=0.696",
         transform=axD.transAxes, ha="center", va="bottom", fontsize=5.6, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#BBBBBB"))
axD.set_title("d  Colon IBD anti-TNF resistance & paired reversal (GSE16879)", loc="left", fontweight="bold", pad=8)

save_clean_600dpi(fig, "Figure5_FourOrgan_Clinical_Translation")
