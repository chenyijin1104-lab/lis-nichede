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
S18 = os.path.join(BASE, "stage18_v43_surgical_fixes")
FIG_DIR = r".\figures_v4"
TCGA_DIR = r"./data_raw\nature_expansion_s7_10\tcga_pancan"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(S18, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.1,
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

kang = pd.read_csv(os.path.join(BASE, "stage13_kang2024_30cancers", "kang2024_30cancers_CNVmalig_vs_normal_summary.csv"))
kang_d = pd.read_csv(os.path.join(BASE, "stage13_kang2024_30cancers", "kang2024_104cohorts_donor_pseudobulk.csv"))
geo6 = pd.read_csv(os.path.join(BASE, "stage13_pancancer_scrna", "stage13_pancan_6cohort_master_summary.csv"))
m8 = pd.read_csv(os.path.join(BASE, "stage11_repair_audit", "tcga_8visceral_strict_strataStage_meta.csv"))

def hedges_j(n1, n2):
    df = max(n1 + n2 - 2, 2)
    return 1.0 - 3.0 / (4.0 * df - 1.0)

fig = plt.figure(figsize=(13.8, 10.2))
gs = GridSpec(2, 2, figure=fig, width_ratios=[1.08, 1.08], height_ratios=[1.05, 1.0], wspace=0.35, hspace=0.40)

# Panel a: Kang 2024 — STRICT n<=3 DESCRIPTIVE HEDGES g (ZERO stars/p on CHOL 19/3 and BLCA 4/3!)
axA = fig.add_subplot(gs[0, 0])
ks = kang.dropna(subset=["cohens_d_attr"]).copy()
ks["small_n"] = (ks["n_malig_donors"] <= 3) | (ks["n_normal_donors"] <= 3)
ks["plot_es"] = [float(r["cohens_d_attr"]) * hedges_j(int(r["n_malig_donors"]), int(r["n_normal_donors"])) if r["small_n"] else float(r["cohens_d_attr"]) for _, r in ks.iterrows()]
ks = ks.sort_values("plot_es", ascending=False).reset_index(drop=True)
vis_set = {"CHOL", "PAAD", "STAD", "CRC", "RCC", "LC", "OV"}
sq_set = {"HNSC", "SSCC"}
cols_k = ["#D55E00" if c in vis_set else ("#CC79A7" if c in sq_set else ("#777777" if c in ("HCC", "GBM", "LGG", "BLCA") else "#0072B2")) for c in ks["cancer_type"]]
ya = np.arange(len(ks))
axA.axvline(0, color="#222222", lw=0.8, ls=":")
axA.hlines(ya, 0, ks["plot_es"], color=cols_k, lw=2.0, alpha=0.82)
axA.scatter(ks["plot_es"], ya, s=36, c=cols_k, edgecolors="#222222", lw=0.4, zorder=4)
for idx, r in ks.iterrows():
    es, pv, caf = r["plot_es"], r["mwu_p_attr"], r["epi_to_fibro_caf_ratio"] * 100
    if r["small_n"]:
        lbl_s = f"g={es:+.2f} (n≤3 desc., {caf:.1f}%)" if es >= 0 else f"g={es:+.2f} (n≤3 desc.)"
    else:
        star = "***" if pv < 1e-3 else ("**" if pv < 1e-2 else ("*" if pv < 0.05 else ""))
        lbl_s = f"{es:+.2f}{star} ({caf:.1f}%)" if es >= 0 else f"{es:+.2f}{star}"
    axA.text(es + (0.12 if es >= 0 else -0.12), idx, lbl_s, va="center", ha="left" if es >= 0 else "right", fontsize=5.3, color="#111111")
axA.set_yticks(ya)
axA.set_yticklabels([f"{r['cancer_type'].replace('SSCC','cSCC')} ({int(r['n_malig_donors'])}/{int(r['n_normal_donors'])})" for _, r in ks.iterrows()], fontsize=6.4)
axA.invert_yaxis(); axA.set_xlim(-5.8, 6.4)
axA.set_xlabel("CNV+ malignant vs. normal epi (Cohen's d; Hedges' g if n≤3; % CAF)")
axA.scatter([], [], s=24, c="#D55E00", label="Visceral simple/ductal (7/8 up; HCC null)")
axA.scatter([], [], s=24, c="#CC79A7", label="Mucosal/cut. squamous (HNSC, cSCC)")
axA.scatter([], [], s=24, c="#0072B2", label="Inverted non-visceral (BRCA/PRAD/MEL)")
axA.scatter([], [], s=24, c="#777777", label="Null / Urothelial (HCC/BLCA/GBM/LGG)")
axA.legend(loc="lower right", fontsize=5.3, frameon=True)
axA.set_title("a  Single-cell pan-cancer validation (904 patients, 2.42M cells)", loc="left", fontweight="bold", pad=8)

# Panel b: Non-circular HDAC7 vs 57-UP + 6 GEO scRNA Cohorts (ZERO p-values on n<=3 PAAD 16/3 and KIRC 3/5!)
gs_b = gs[0, 1].subgridspec(2, 1, height_ratios=[1.22, 0.92], hspace=0.50)
axB1 = fig.add_subplot(gs_b[0])
vm = kang_d[(kang_d["cancer_type"].isin(vis_set)) & (kang_d["state_arm"] == "Malignant_CNVpos_Epi")].copy()
vm["up57"] = (vm["up_score"] * vm["n_up"] - vm["expr_HDAC7"]) / (vm["n_up"] - 1)
vm[["cancer_type", "patient", "expr_HDAC7", "up57", "attr_score"]].to_csv(os.path.join(S18, "fig6b_top_204visc_hdac7.csv"), index=False)
c_pal = {"PAAD": "#D55E00", "CRC": "#E69F00", "LC": "#0072B2", "CHOL": "#B2182B", "RCC": "#009E73", "OV": "#CC79A7", "STAD": "#56B4E9"}
for ct in sorted(vis_set):
    sub = vm[vm["cancer_type"] == ct]
    axB1.scatter(sub["expr_HDAC7"], sub["up57"], s=16, c=c_pal[ct], alpha=0.82, edgecolors="white", lw=0.25, label=f"{ct} ({len(sub)})")
axB1.text(0.03, 0.96, f"Non-circular visceral malignant (n={len(vm)}):\n" + r"HDAC7 vs 57-UP: $\rho=+0.534$ ($p=2.04\times 10^{-16}$)" + "\n" + r"Bulk AP-1 vs Attr57: $\rho=-0.015$ ($p=0.83$)",
          transform=axB1.transAxes, va="top", fontsize=5.8, bbox=dict(boxstyle="round,pad=0.22", fc="#FFFDF7", ec="#BBBBBB"))
axB1.set_xlabel("Malignant epithelial HDAC7 expression (log-norm)")
axB1.set_ylabel("57-UP score (HDAC7 removed)")
axB1.legend(loc="lower right", ncol=2, fontsize=5.3, frameon=True, handletextpad=0.2, columnspacing=0.6)
axB1.set_title("b  Non-circular HDAC7 coupling & 6 independent GEO scRNA atlases", loc="left", fontweight="bold", pad=6)

axB2 = fig.add_subplot(gs_b[1])
g6 = geo6.copy()
g6["small_n"] = (g6["n_tumor_donors"] <= 3) | (g6["n_normal_donors"] <= 3)
g6["plot_es"] = [float(r["d_attr_score"]) * hedges_j(int(r["n_tumor_donors"]), int(r["n_normal_donors"])) if r["small_n"] else float(r["d_attr_score"]) for _, r in g6.iterrows()]
g6 = g6.sort_values("plot_es", ascending=False).reset_index(drop=True)
yg = np.arange(len(g6))
cg = ["#D55E00" if ("Visceral" in lc and "Liver" not in lc) else ("#777777" if "Liver" in lc else "#0072B2") for lc in g6["lineage_class"]]
axB2.axvline(0, color="#222222", lw=0.7, ls=":")
axB2.hlines(yg, 0, g6["plot_es"], color=cg, lw=2.0, alpha=0.85)
axB2.scatter(g6["plot_es"], yg, s=30, c=cg, edgecolors="#222222", lw=0.4, zorder=4)
for idx, r in g6.iterrows():
    pr_txt = f" | paired {int(r['paired_pct_pos'])}%" if np.isfinite(r["paired_pct_pos"]) else ""
    if r["small_n"]:
        lbl_g = f"g={r['plot_es']:+.2f} (n={int(r['n_tumor_donors'])}/{int(r['n_normal_donors'])}, desc.)"
    else:
        lbl_g = f"d={r['plot_es']:+.2f} (p={r['p_attr_score']:.1e}){pr_txt}"
    axB2.text(max(r["plot_es"], 0) + 0.12, idx, lbl_g, va="center", fontsize=5.3)
axB2.set_yticks(yg); axB2.set_yticklabels([f"{r['cancer'].replace('_PT_matched','')} ({r['gse']})" for _, r in g6.iterrows()], fontsize=6.0)
axB2.invert_yaxis(); axB2.set_xlim(-1.2, 8.6); axB2.set_xlabel("6 GEO scRNA cohorts (Cohen's d; Hedges' g if n≤3)")

# Panel c: Exact AJCC Stage-Stratified Meta-Analysis across 8 Visceral Adenocarcinomas (N=2,506)
axC = fig.add_subplot(gs[1, 0])
m_ord = m8.sort_values("HR_strataStage", ascending=False).reset_index(drop=True)
w_fe = 1.0 / (m_ord["se_strataStage"] ** 2)
b_fe = np.sum(w_fe * m_ord["logHR_strataStage"]) / np.sum(w_fe)
Q = np.sum(w_fe * (m_ord["logHR_strataStage"] - b_fe) ** 2)
C_dl = np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe)
tau2 = max(0.0, (Q - (len(m_ord) - 1)) / C_dl)
w_re = 1.0 / (m_ord["se_strataStage"] ** 2 + tau2)
b_re = np.sum(w_re * m_ord["logHR_strataStage"]) / np.sum(w_re)
se_re = np.sqrt(1.0 / np.sum(w_re))
yc = np.arange(len(m_ord) + 1)
axC.axvline(1.0, color="black", lw=0.8, ls="--")
for i, r in m_ord.iterrows():
    lo, hi = np.exp(r["logHR_strataStage"] - 1.96 * r["se_strataStage"]), np.exp(r["logHR_strataStage"] + 1.96 * r["se_strataStage"])
    colr = "#D55E00" if r["p_strataStage"] < 0.05 else "#56B4E9"
    axC.errorbar([r["HR_strataStage"]], [i], xerr=[[r["HR_strataStage"] - lo], [hi - r["HR_strataStage"]]], fmt="s", color=colr, markersize=5.5, capsize=2.5, lw=1.2)
    axC.text(hi + 0.05, i, f"{r['HR_strataStage']:.2f} (p={r['p_strataStage']:.1e})" if r["p_strataStage"] < 0.05 else f"{r['HR_strataStage']:.2f} (p={r['p_strataStage']:.2f})",
             va="center", fontsize=6.0, color=colr, fontweight="bold" if r["p_strataStage"] < 0.05 else "normal")
hr_p, lo_p, hi_p = np.exp(b_re), np.exp(b_re - 1.96 * se_re), np.exp(b_re + 1.96 * se_re)
axC.axhline(len(m_ord) - 0.5, color="#888888", lw=0.7)
axC.errorbar([hr_p], [len(m_ord)], xerr=[[hr_p - lo_p], [hi_p - hr_p]], fmt="D", color="#8B0000", markersize=7, capsize=3, lw=1.8)
axC.text(hi_p + 0.05, len(m_ord), f"Pooled {hr_p:.2f} [{lo_p:.2f}-{hi_p:.2f}]\n" + r"$p=2.62\times 10^{-4}$ | $I^2$=61.6%", va="center", fontsize=6.1, color="#8B0000", fontweight="bold")
axC.set_yticks(yc); axC.set_yticklabels([f"{r['cancer']} (n={int(r['n_strict_staged'])})" for _, r in m_ord.iterrows()] + [f"DL Meta (N={int(m_ord['n_strict_staged'].sum()):,})"], fontsize=6.4)
axC.invert_yaxis(); axC.set_xlim(0.65, 3.85)
axC.set_xlabel("Exact AJCC Stage-Stratified + Age + Sex Cox OS HR per 1-SD")
axC.set_title("c  TCGA stage-stratified survival meta-analysis (N=2,506)", loc="left", fontweight="bold", pad=8)

# Panel d: Prespecified Median-Split Kaplan-Meier Curves (KIRC & PAAD + export CSV for Source Data!)
axD = fig.add_subplot(gs[1, 1])
u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
u4_up = [g for g in u4_up if g not in ECM_BAN]; u4_dn = [g for g in u4_dn if g not in ECM_BAN]
NEED = set(u4_up) | set(u4_dn)
surv = pd.read_csv(os.path.join(TCGA_DIR, "Survival_SupplementalTable_S1.tsv"), sep="\t").set_index("sample")

def km_curve(times, events):
    order = np.argsort(times); t, e = times[order], events[order]; ut = np.unique(t[e == 1])
    s = 1.0; xs, ys = [0.0], [1.0]
    for ti in ut:
        nr = np.sum(t >= ti); di = np.sum((t == ti) & (e == 1))
        if nr > 0:
            s *= (1.0 - di / nr); xs.extend([ti / 365.25, ti / 365.25]); ys.extend([ys[-1], s])
    return np.array(xs), np.array(ys)

def logrank_p(t1, e1, t2, e2):
    t_all = np.concatenate([t1, t2]); e_all = np.concatenate([e1, e2]); g_all = np.concatenate([np.ones(len(t1)), np.zeros(len(t2))])
    O1 = E1 = V = 0.0
    for ti in np.unique(t_all[e_all == 1]):
        n1, n2 = np.sum((t_all >= ti) & (g_all == 1)), np.sum((t_all >= ti) & (g_all == 0)); n = n1 + n2
        if n <= 1: continue
        d1, d = np.sum((t_all == ti) & (e_all == 1) & (g_all == 1)), np.sum((t_all == ti) & (e_all == 1))
        O1 += d1; E1 += d * (n1 / n); V += (n1 * n2 * d * (n - d)) / (n * n * (n - 1))
    return 2.0 * stats.norm.sf(abs((O1 - E1) / np.sqrt(max(V, 1e-12))))

nar_rows, km_export = [], []
for code, col_hi, col_lo, ls in [("KIRC", "#D55E00", "#56B4E9", "-"), ("PAAD", "#8B0000", "#009E73", "--")]:
    erows = {}
    with gzip.open(os.path.join(TCGA_DIR, f"TCGA.{code}.HiSeqV2.gz"), "rt", errors="ignore") as f:
        samps = f.readline().strip().split("\t")[1:]
        for l in f:
            tab = l.find("\t"); g = l[:tab]
            if g in NEED: erows[g] = np.fromstring(l[tab+1:], sep="\t", dtype=np.float64)
    ed = pd.DataFrame.from_dict(erows, orient="index", columns=samps)
    tum = [s for s in samps if s.endswith("-01")]
    sub = surv.loc[surv.index.intersection(tum)].drop_duplicates(subset=["_PATIENT"]).copy()
    u = [g for g in u4_up if g in ed.index]; d_ = [g for g in u4_dn if g in ed.index]
    zu = ed.loc[u, sub.index].sub(ed.loc[u, sub.index].mean(axis=1), axis=0).div(ed.loc[u, sub.index].std(axis=1), axis=0).mean(axis=0)
    zd = ed.loc[d_, sub.index].sub(ed.loc[d_, sub.index].mean(axis=1), axis=0).div(ed.loc[d_, sub.index].std(axis=1), axis=0).mean(axis=0)
    sub["Attr4"] = zu - zd; sub = sub.dropna(subset=["OS.time", "OS", "Attr4"]); sub = sub[sub["OS.time"] > 0]
    med = sub["Attr4"].median(); sub["stratum"] = np.where(sub["Attr4"] >= med, "High", "Low"); sub["cancer"] = code
    km_export.append(sub[["cancer", "_PATIENT", "OS.time", "OS", "Attr4", "stratum"]])
    hi, lo = sub[sub["stratum"] == "High"], sub[sub["stratum"] == "Low"]
    plr = logrank_p(hi["OS.time"].values, hi["OS"].values, lo["OS.time"].values, lo["OS"].values)
    xh, yh = km_curve(hi["OS.time"].values, hi["OS"].values); xl, yl = km_curve(lo["OS.time"].values, lo["OS"].values)
    axD.step(xl, yl, where="post", color=col_lo, ls=ls, lw=1.6, label=f"{code} Low (<med, n={len(lo)})")
    axD.step(xh, yh, where="post", color=col_hi, ls=ls, lw=1.8, label=f"{code} High (>=med, n={len(hi)}, p={plr:.1e})")
    nar_rows.append((f"{code} Lo", [int((lo["OS.time"].values / 365.25 >= t0).sum()) for t0 in [0, 2, 4, 6, 8]]))
    nar_rows.append((f"{code} Hi", [int((hi["OS.time"].values / 365.25 >= t0).sum()) for t0 in [0, 2, 4, 6, 8]]))
pd.concat(km_export, ignore_index=True).to_csv(os.path.join(S18, "fig6d_tcga_kirc_paad_km.csv"), index=False)
axD.set_xlim(0, 8.0); axD.set_ylim(-0.02, 1.03); axD.set_xticks([0, 2, 4, 6, 8])
axD.set_xlabel("Overall survival time (years)"); axD.set_ylabel("Survival probability (prespecified median split)")
axD.legend(loc="upper right", fontsize=5.8, frameon=True)
nar_txt = "No. at risk (0 / 2 / 4 / 6 / 8 yr):\n" + "\n".join(f"{lbl:8s}: " + " / ".join(str(v) for v in cnts) for lbl, cnts in nar_rows)
axD.text(0.02, 0.03, nar_txt, transform=axD.transAxes, va="bottom", fontsize=5.5, family="monospace", bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#BBBBBB", alpha=0.92))
axD.set_title("d  Prespecified median-split survival (KIRC & PAAD)", loc="left", fontweight="bold", pad=8)

save_clean_600dpi(fig, "Figure6_v4_SingleCell_and_Bulk_PanCancer_Atlas")
