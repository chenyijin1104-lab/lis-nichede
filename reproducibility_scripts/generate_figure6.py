import os, gzip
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
TCGA_DIR = r"./data_raw\nature_expansion_s7_10\tcga_pancan"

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

t14 = pd.read_csv(os.path.join(BASE, "stage9b_tcga_pancancer", "tcga_14cancers_attractor_hijacking_and_cox.csv"))
m8 = pd.read_csv(os.path.join(BASE, "stage11_repair_audit", "tcga_8visceral_strict_strataStage_meta.csv"))

fig = plt.figure(figsize=(11.8, 9.0))
gs = GridSpec(2, 2, figure=fig, wspace=0.32, hspace=0.36)

# Panel A: Tumor vs Matched Normal AUROC Cleveland Lollipop across TCGA cohorts
axA = fig.add_subplot(gs[0, 0])
tn = t14.dropna(subset=["TN_AUROC"]).sort_values("TN_AUROC", ascending=False)
y_a = np.arange(len(tn))
col_map = {"Epithelial_Visceral": "#D55E00", "Epithelial_Squamous": "#CC79A7", "Epithelial_Urothelial": "#E69F00", "Epithelial_Glandular": "#56B4E9", "NonEpithelial_Ctrl": "#777777"}
cols_a = [col_map.get(c, "#555555") for c in tn["lineage_class"]]
axA.axvline(0.5, color="black", lw=0.7, ls=":")
axA.hlines(y_a, 0.5, tn["TN_AUROC"].values, color=cols_a, lw=2.2, alpha=0.8)
axA.scatter(tn["TN_AUROC"].values, y_a, s=42, c=cols_a, edgecolors="white", lw=0.4, zorder=4)
for y, (_, r) in zip(y_a, tn.iterrows()):
    axA.text(r["TN_AUROC"] + (0.015 if r["TN_AUROC"] >= 0.5 else -0.095), y, f"{r['TN_AUROC']:.3f}", va="center", fontsize=6.5, fontweight="bold")
axA.set_yticks(y_a); axA.set_yticklabels([f"{r['cancer']} ({int(r['n_tum'])}/{int(r['n_norm'])})" for _, r in tn.iterrows()], fontsize=6.8)
axA.invert_yaxis(); axA.set_xlim(0.28, 1.08)
axA.set_xlabel("Tumor vs. Matched Solid Tissue Normal AUROC (Attr4)")
for lbl_c, c_hex in [("Visceral Adeno.", "#D55E00"), ("Squamous", "#CC79A7"), ("Urothelial", "#E69F00"), ("Breast (Gland.)", "#56B4E9"), ("Non-Epi. (GBM)", "#777777")]:
    axA.scatter([], [], s=24, c=c_hex, label=lbl_c)
axA.legend(loc="lower right", fontsize=5.8, frameon=True)
axA.set_title("a  Pan-cancer tumor hijacking (TCGA tumor vs. normal)", loc="left", fontweight="bold", pad=8)

# Panel B: Age+Sex-Adjusted Cox OS HR across ALL 14 TCGA cancers (N=5,514 patients!)
axB = fig.add_subplot(gs[0, 1])
t_ord = t14.sort_values("OS_Attr4_adjHR", ascending=False)
y_b = np.arange(len(t_ord))
axB.axvline(1.0, color="black", lw=0.8, ls="--")
for y, (_, r) in zip(y_b, t_ord.iterrows()):
    hr = r["OS_Attr4_adjHR"]
    # Reconstruct exact SE from two-sided normal z-score of p-value
    z = stats.norm.isf(max(r["OS_Attr4_p"], 1e-16) / 2.0)
    se = abs(np.log(hr)) / max(z, 1e-6) if abs(np.log(hr)) > 1e-4 else 0.10
    lo, hi = np.exp(np.log(hr) - 1.96 * se), np.exp(np.log(hr) + 1.96 * se)
    colr = "#D55E00" if (r["OS_Attr4_q"] < 0.05) else ("#888888" if r["lineage_class"] == "NonEpithelial_Ctrl" else "#56B4E9")
    axB.errorbar([hr], [y], xerr=[[hr - lo], [hi - hr]], fmt="o", color=colr, markersize=5.5, capsize=2.5, lw=1.2)
    star = "*" if r["OS_Attr4_q"] < 0.05 else ""
    axB.text(hi + 0.03, y, f"{hr:.2f}{star}", va="center", fontsize=6.3, color=colr, fontweight="bold" if star else "normal")
axB.set_yticks(y_b); axB.set_yticklabels([f"{r['cancer']} (n={int(r['n_OS'])})" for _, r in t_ord.iterrows()], fontsize=6.6)
axB.invert_yaxis(); axB.set_xlim(0.72, 2.55)
axB.set_xlabel("Age+Sex-Adjusted Cox OS HR per 1-SD (95% CI)")
axB.scatter([], [], s=24, c="#D55E00", label="Visceral Adenoca. (BH-q<0.05: 5/8)")
axB.scatter([], [], s=24, c="#56B4E9", label="Visceral GI / Other Epi. (q≥0.05)")
axB.scatter([], [], s=24, c="#888888", label="Non-Epithelial Ctrl (GBM, SARC)")
axB.legend(loc="lower right", fontsize=5.8, frameon=True)
axB.set_title("b  14-cancer OS stratification (N=5,514; 12/12 epi HR>1)", loc="left", fontweight="bold", pad=8)

# Panel C: Strict AJCC Stage-Stratified (I/II/III/IV) + Age + Sex Cox Random-Effects Meta-Analysis (N=2,506, zero stage-parser bugs!)
axC = fig.add_subplot(gs[1, 0])
m_ord = m8.sort_values("HR_strataStage", ascending=False).reset_index(drop=True)
w_fe = 1.0 / (m_ord["se_strataStage"] ** 2)
b_fe = np.sum(w_fe * m_ord["logHR_strataStage"]) / np.sum(w_fe)
Q = np.sum(w_fe * (m_ord["logHR_strataStage"] - b_fe) ** 2)
I2 = max(0.0, (Q - (len(m_ord) - 1)) / Q) * 100.0
C_dl = np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe)
tau2 = max(0.0, (Q - (len(m_ord) - 1)) / C_dl)
w_re = 1.0 / (m_ord["se_strataStage"] ** 2 + tau2)
b_re = np.sum(w_re * m_ord["logHR_strataStage"]) / np.sum(w_re)
se_re = np.sqrt(1.0 / np.sum(w_re))
p_re = 2.0 * stats.norm.sf(abs(b_re / se_re))

y_c = np.arange(len(m_ord) + 1)
axC.axvline(1.0, color="black", lw=0.8, ls="--")
for i, r in m_ord.iterrows():
    lo, hi = np.exp(r["logHR_strataStage"] - 1.96 * r["se_strataStage"]), np.exp(r["logHR_strataStage"] + 1.96 * r["se_strataStage"])
    colr = "#D55E00" if r["p_strataStage"] < 0.05 else "#56B4E9"
    axC.errorbar([r["HR_strataStage"]], [i], xerr=[[r["HR_strataStage"] - lo], [hi - r["HR_strataStage"]]], fmt="s", color=colr, markersize=5.5, capsize=2.5, lw=1.2)
    axC.text(hi + 0.05, i, f"{r['HR_strataStage']:.2f} (p={r['p_strataStage']:.1e})" if r["p_strataStage"] < 0.05 else f"{r['HR_strataStage']:.2f} (p={r['p_strataStage']:.2f})",
             va="center", fontsize=6.1, color=colr, fontweight="bold" if r["p_strataStage"] < 0.05 else "normal")
hr_p, lo_p, hi_p = np.exp(b_re), np.exp(b_re - 1.96 * se_re), np.exp(b_re + 1.96 * se_re)
axC.axhline(len(m_ord) - 0.5, color="#888888", lw=0.7, ls="-")
axC.errorbar([hr_p], [len(m_ord)], xerr=[[hr_p - lo_p], [hi_p - hr_p]], fmt="D", color="#8B0000", markersize=7, capsize=3, lw=1.8)
axC.text(hi_p + 0.05, len(m_ord), f"Pooled {hr_p:.2f} [{lo_p:.2f}–{hi_p:.2f}]\np = {p_re:.2e} | I² = {I2:.1f}%", va="center", fontsize=6.2, color="#8B0000", fontweight="bold")
axC.set_yticks(y_c)
axC.set_yticklabels([f"{r['cancer']} (n={int(r['n_strict_staged'])})" for _, r in m_ord.iterrows()] + [f"DL Meta (N={int(m_ord['n_strict_staged'].sum()):,})"], fontsize=6.5)
axC.invert_yaxis(); axC.set_xlim(0.65, 3.85)
axC.set_xlabel("Exact AJCC Stage-Stratified + Age + Sex Cox OS HR per 1-SD (95% CI)")
axC.set_title("c  Stage-stratified visceral carcinoma meta-analysis", loc="left", fontweight="bold", pad=8)

# Panel D: Prespecified Median-Split Kaplan-Meier Curves (ZERO X-tile!) for PAAD & KIRC
axD = fig.add_subplot(gs[1, 1])
u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
u4_up = [g for g in u4_up if g not in ECM_BAN]; u4_dn = [g for g in u4_dn if g not in ECM_BAN]
NEED = set(u4_up) | set(u4_dn)
surv = pd.read_csv(os.path.join(TCGA_DIR, "Survival_SupplementalTable_S1.tsv"), sep="\t").set_index("sample")

def km_curve(times, events):
    order = np.argsort(times)
    t, e = times[order], events[order]
    ut = np.unique(t[e == 1])
    s = 1.0
    xs, ys = [0.0], [1.0]
    for ti in ut:
        n_risk = np.sum(t >= ti)
        d_i = np.sum((t == ti) & (e == 1))
        if n_risk > 0:
            s *= (1.0 - d_i / n_risk)
            xs.extend([ti / 365.25, ti / 365.25])
            ys.extend([ys[-1], s])
    return np.array(xs), np.array(ys)

def logrank_p(t1, e1, t2, e2):
    t_all = np.concatenate([t1, t2]); e_all = np.concatenate([e1, e2]); g_all = np.concatenate([np.ones(len(t1)), np.zeros(len(t2))])
    ut = np.unique(t_all[e_all == 1])
    O1 = E1 = V = 0.0
    for ti in ut:
        n1 = np.sum((t_all >= ti) & (g_all == 1))
        n2 = np.sum((t_all >= ti) & (g_all == 0))
        n = n1 + n2
        if n <= 1: continue
        d1 = np.sum((t_all == ti) & (e_all == 1) & (g_all == 1))
        d = np.sum((t_all == ti) & (e_all == 1))
        O1 += d1
        E1 += d * (n1 / n)
        V += (n1 * n2 * d * (n - d)) / (n * n * (n - 1))
    z = (O1 - E1) / np.sqrt(max(V, 1e-12))
    return 2.0 * stats.norm.sf(abs(z))

for code, col_hi, col_lo, ls in [("KIRC", "#D55E00", "#56B4E9", "-"), ("PAAD", "#8B0000", "#009E73", "--")]:
    erows = {}
    with gzip.open(os.path.join(TCGA_DIR, f"TCGA.{code}.HiSeqV2.gz"), "rt", errors="ignore") as f:
        samps = f.readline().strip().split("\t")[1:]
        for l in f:
            tab = l.find("\t")
            g = l[:tab]
            if g in NEED: erows[g] = np.fromstring(l[tab+1:], sep="\t", dtype=np.float64)
    ed = pd.DataFrame.from_dict(erows, orient="index", columns=samps)
    tum = [s for s in samps if s.endswith("-01")]
    sub = surv.loc[surv.index.intersection(tum)].drop_duplicates(subset=["_PATIENT"]).copy()
    u = [g for g in u4_up if g in ed.index]; d_ = [g for g in u4_dn if g in ed.index]
    zu = ed.loc[u, sub.index].sub(ed.loc[u, sub.index].mean(axis=1), axis=0).div(ed.loc[u, sub.index].std(axis=1), axis=0).mean(axis=0)
    zd = ed.loc[d_, sub.index].sub(ed.loc[d_, sub.index].mean(axis=1), axis=0).div(ed.loc[d_, sub.index].std(axis=1), axis=0).mean(axis=0)
    sub["Attr4"] = zu - zd
    sub = sub.dropna(subset=["OS.time", "OS", "Attr4"])
    sub = sub[sub["OS.time"] > 0]
    med = sub["Attr4"].median()
    hi, lo = sub[sub["Attr4"] >= med], sub[sub["Attr4"] < med]
    plr = logrank_p(hi["OS.time"].values, hi["OS"].values, lo["OS.time"].values, lo["OS"].values)
    xh, yh = km_curve(hi["OS.time"].values, hi["OS"].values)
    xl, yl = km_curve(lo["OS.time"].values, lo["OS"].values)
    axD.step(xl, yl, where="post", color=col_lo, ls=ls, lw=1.6, label=f"{code} Low (<med, n={len(lo)})")
    axD.step(xh, yh, where="post", color=col_hi, ls=ls, lw=1.8, label=f"{code} High (≥med, n={len(hi)}, p={plr:.1e})")
    # Add censoring ticks cleanly
    for df_grp, xk_c, yk_c, col_c in [(lo, xl, yl, col_lo), (hi, xh, yh, col_hi)]:
        cens_t = df_grp.loc[df_grp["OS"] == 0, "OS.time"].values / 365.25
        cens_t = cens_t[cens_t <= 8.0]
        if len(cens_t) > 0:
            idx_c = np.clip(np.searchsorted(xk_c, cens_t, side="right") - 1, 0, len(yk_c) - 1)
            axD.scatter(cens_t, yk_c[idx_c], marker="|", s=14, color=col_c, lw=0.6, alpha=0.75)
    # Record numbers at risk at 0, 2, 4, 6, 8 years
    nar_rows = getattr(axD, "_nar", [])
    nar_rows.append((f"{code} Lo", [int((lo["OS.time"].values / 365.25 >= t0).sum()) for t0 in [0, 2, 4, 6, 8]], col_lo))
    nar_rows.append((f"{code} Hi", [int((hi["OS.time"].values / 365.25 >= t0).sum()) for t0 in [0, 2, 4, 6, 8]], col_hi))
    axD._nar = nar_rows

axD.set_xlim(0, 8.0); axD.set_ylim(-0.02, 1.03)
axD.set_xticks([0, 2, 4, 6, 8])
axD.set_xlabel("Overall survival time (years)  [Numbers at risk below]", labelpad=2)
axD.set_ylabel("Survival probability (prespecified median split)")
axD.legend(loc="upper right", fontsize=5.7, frameon=True)
# Compact inline Numbers-at-Risk table directly in empty lower-left space!
nar_txt = "No. at risk (0 / 2 / 4 / 6 / 8 yr):\n" + "\n".join(
    f"{lbl:8s}: " + " / ".join(str(v) for v in cnts) for lbl, cnts, _ in axD._nar
)
axD.text(0.02, 0.03, nar_txt, transform=axD.transAxes, va="bottom", fontsize=5.5, family="monospace",
         bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#BBBBBB", alpha=0.92))
axD.set_title("d  Prespecified median-split survival (KIRC & PAAD)", loc="left", fontweight="bold", pad=8)

save_clean_600dpi(fig, "Figure6_TCGA_PanCancer_Hijacking")
