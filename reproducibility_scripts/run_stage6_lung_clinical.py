import os, re, gzip
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.duration.hazard_regression import PHReg

CLIN_DIR = r"./data_raw\stage6_clinical"
BASE = r".\results"
OUT_DIR = os.path.join(BASE, "stage6_clinical")
os.makedirs(OUT_DIR, exist_ok=True)

u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
u4_up = [g for g in u4_up if g not in ECM_BAN]
u4_dn = [g for g in u4_dn if g not in ECM_BAN]
SEC_PANEL = ["GDF15", "MMP7", "TNFRSF12A", "LAMC2", "IL32", "ICAM1", "ANXA1", "ANXA2", "ITGB6", "ITGAV"]
NEED_GENES = set(u4_up) | set(u4_dn) | set(SEC_PANEL) | {"COL1A1", "KRT17", "EPCAM"}

def zscore_sig(expr_df, up_g, dn_g=None):
    u = [g for g in up_g if g in expr_df.index]
    zu = expr_df.loc[u].sub(expr_df.loc[u].mean(axis=1), axis=0).div(expr_df.loc[u].std(axis=1).replace(0, np.nan), axis=0)
    sc = zu.mean(axis=0)
    if dn_g:
        d = [g for g in dn_g if g in expr_df.index]
        if d:
            zd = expr_df.loc[d].sub(expr_df.loc[d].mean(axis=1), axis=0).div(expr_df.loc[d].std(axis=1).replace(0, np.nan), axis=0)
            sc = sc - zd.mean(axis=0)
    return sc, len(u)

# ==================== 1. LUNG SOLID TISSUE IPF CLINICAL SEVERITY (GSE32537, n=217, GPL6244) ====================
gpl6244 = {}
with open(os.path.join(CLIN_DIR, "GPL6244_annot.txt"), "r", errors="ignore") as f:
    in_t = False; hdr = None
    for l in f:
        if l.startswith("!platform_table_begin"): in_t = True; continue
        if l.startswith("!platform_table_end"): break
        if in_t:
            p = l.rstrip("\n").split("\t")
            if hdr is None: hdr = p; i_id, i_ga = hdr.index("ID"), hdr.index("gene_assignment")
            elif len(p) > i_ga and "//" in p[i_ga]:
                parts = [x.strip() for x in p[i_ga].split("//")]
                if len(parts) >= 2 and parts[1] in NEED_GENES:
                    gpl6244[p[i_id].strip()] = parts[1]

meta32 = {}; gsms32 = []; expr32_rows = {}
with gzip.open(os.path.join(CLIN_DIR, "GSE32537_series_matrix.txt.gz"), "rt", errors="ignore") as f:
    in_d = False
    for l in f:
        if l.startswith("!Sample_geo_accession"):
            gsms32 = [x.strip('"') for x in l.strip().split("\t")[1:]]
            for g in gsms32: meta32[g] = {"gsm": g}
        elif l.startswith("!Sample_characteristics_ch1"):
            vals = [x.strip('"') for x in l.strip().split("\t")[1:]]
            for g, v in zip(gsms32, vals):
                if ": " in v:
                    k, vv = v.split(": ", 1)
                    meta32[g][k.strip().lower()] = vv.strip()
        elif l.startswith("!series_matrix_table_begin"): in_d = True; f.readline(); continue
        elif l.startswith("!series_matrix_table_end"): break
        elif in_d:
            p = l.strip().split("\t")
            sym = gpl6244.get(p[0].strip('"'))
            if sym:
                vals = np.array([float(x) if x not in ("", "NA", "null") else np.nan for x in p[1:]])
                if sym not in expr32_rows or np.nanmean(vals) > np.nanmean(expr32_rows[sym]):
                    expr32_rows[sym] = vals
e32 = pd.DataFrame.from_dict(expr32_rows, orient="index", columns=gsms32)
m32 = pd.DataFrame.from_dict(meta32, orient="index")
m32["Attr4_UP_DN"], n_u32 = zscore_sig(e32, u4_up, u4_dn)
m32["Secreted10"], _ = zscore_sig(e32, SEC_PANEL)
m32["COL1A1"] = e32.loc["COL1A1"] if "COL1A1" in e32.index else np.nan
for col in m32.columns:
    if any(k in col for k in ["fvc", "dlco", "st. george", "sgrq", "age"]):
        m32[col + "_num"] = pd.to_numeric(m32[col], errors="coerce")
m32.to_csv(os.path.join(OUT_DIR, "lung_gse32537_n217_scores.csv"))

diag_col = [c for c in m32.columns if "diagnosis" in c][0]
print(f"=== 1. SOLID LUNG IPF CLINICAL SEVERITY (GSE32537, n={len(m32)}, {n_u32} UP genes) ===")
print("  Diagnoses:", dict(m32[diag_col].value_counts().head(8)))
ipf_m = m32[m32[diag_col].str.contains("IPF|UIP", case=False, na=False)]
ctrl_m = m32[m32[diag_col].str.contains("control", case=False, na=False)]
p_ic = stats.mannwhitneyu(ipf_m["Attr4_UP_DN"], ctrl_m["Attr4_UP_DN"]).pvalue
auc_ic = roc_auc_score([1]*len(ipf_m) + [0]*len(ctrl_m), pd.concat([ipf_m["Attr4_UP_DN"], ctrl_m["Attr4_UP_DN"]]))
auc_ic_s = roc_auc_score([1]*len(ipf_m) + [0]*len(ctrl_m), pd.concat([ipf_m["Secreted10"], ctrl_m["Secreted10"]]))
print(f"  IPF (n={len(ipf_m)}) vs Control (n={len(ctrl_m)}): Attr4 AUROC={auc_ic:.4f} (MW p={p_ic:.2e}) | Secreted10 AUROC={auc_ic_s:.4f}")
for col in [c for c in m32.columns if c.endswith("_num")]:
    sub = ipf_m.dropna(subset=[col, "Attr4_UP_DN"])
    if len(sub) >= 20:
        r1, p1 = stats.spearmanr(sub["Attr4_UP_DN"], sub[col])
        r2, p2 = stats.spearmanr(sub["Secreted10"], sub[col])
        print(f"  WITHIN IPF ONLY (n={len(sub):3d}) vs {col:28s}: Attr4 rho={r1:+.4f} (p={p1:.2e}) | Secreted10 rho={r2:+.4f} (p={p2:.2e})")

# ==================== 2. LUNG IPF MULTICENTER MORTALITY / SURVIVAL (GSE70866, BAL, n=176 IPF) ====================
def load_gse70866(gpl, mat_fn):
    pmap = {}
    with open(os.path.join(CLIN_DIR, f"{gpl}_annot.txt"), "r", errors="ignore") as f:
        in_t = False; hdr = None
        for l in f:
            if l.startswith("!platform_table_begin"): in_t = True; continue
            if l.startswith("!platform_table_end"): break
            if in_t:
                p = l.rstrip("\n").split("\t")
                if hdr is None: hdr = p; i_id, i_sym = hdr.index("ID"), hdr.index("GENE_SYMBOL")
                elif len(p) > i_sym and p[i_sym].strip() in NEED_GENES:
                    pmap[p[i_id].strip()] = p[i_sym].strip()
    meta = {}; gsms = []; erows = {}
    with gzip.open(os.path.join(CLIN_DIR, mat_fn), "rt", errors="ignore") as f:
        in_d = False
        for l in f:
            if l.startswith("!Sample_geo_accession"):
                gsms = [x.strip('"') for x in l.strip().split("\t")[1:]]
                for g in gsms: meta[g] = {"gsm": g, "gpl": gpl}
            elif l.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip('"') for x in l.strip().split("\t")[1:]]
                for g, v in zip(gsms, vals):
                    if ": " in v:
                        k, vv = v.split(": ", 1)
                        meta[g][k.strip().lower()] = vv.strip()
            elif l.startswith("!series_matrix_table_begin"): in_d = True; f.readline(); continue
            elif l.startswith("!series_matrix_table_end"): break
            elif in_d:
                p = l.strip().split("\t")
                sym = pmap.get(p[0].strip('"'))
                if sym:
                    vals = np.array([float(x) if x not in ("", "NA", "null") else np.nan for x in p[1:]])
                    if sym not in erows or np.nanmean(vals) > np.nanmean(erows[sym]):
                        erows[sym] = vals
    ed = pd.DataFrame.from_dict(erows, orient="index", columns=gsms)
    md = pd.DataFrame.from_dict(meta, orient="index")
    md["time_d"] = pd.to_numeric(md.get("time to death (days)"), errors="coerce")
    md["event"] = pd.to_numeric(md.get("survival status, 0 = censored, 1 = death"), errors="coerce")
    md["age"] = pd.to_numeric(md.get("age"), errors="coerce")
    md["sex"] = pd.to_numeric(md.get("sex (0=female, 1=male)"), errors="coerce")
    md["gap"] = pd.to_numeric(md.get("gap"), errors="coerce")
    ipf_idx = md[md["diagnosis"].str.contains("IPF", case=False, na=False)].index
    # Z-score STRICTLY within IPF samples of each platform (zero cross-platform ComBat leakage!)
    md.loc[ipf_idx, "Attr4_UP_DN"], nu = zscore_sig(ed[ipf_idx], u4_up, u4_dn)
    md.loc[ipf_idx, "Secreted10"], _ = zscore_sig(ed[ipf_idx], SEC_PANEL)
    return md.loc[ipf_idx].dropna(subset=["time_d", "event", "Attr4_UP_DN"]).copy(), nu

print("\n=== 2. LUNG IPF MULTICENTER MORTALITY (GSE70866 BAL CELLS: CONTINUOUS & GAP-ADJUSTED COX, ZERO X-TILE) ===")
for gpl, fn, lbl in [("GPL14550", "GSE70866-GPL14550_series_matrix.txt.gz", "Discovery (Freiburg+Siena)"),
                     ("GPL17077", "GSE70866-GPL17077_series_matrix.txt.gz", "Held-Out External (Leuven)")]:
    sub, nu = load_gse70866(gpl, fn)
    sub.to_csv(os.path.join(OUT_DIR, f"lung_gse70866_{gpl}_ipf_survival.csv"))
    for sc in ["Attr4_UP_DN", "Secreted10"]:
        x_uni = (sub[sc] - sub[sc].mean()) / sub[sc].std()  # per 1-SD continuous HR!
        fit_u = PHReg(sub["time_d"].values, x_uni.values[:, None], status=sub["event"].values).fit()
        hr_u, p_u = float(np.exp(fit_u.params[0])), float(fit_u.pvalues[0])
        mv = sub.dropna(subset=["age", "sex", "gap"]).copy()
        mv_x = np.column_stack([(mv[sc] - mv[sc].mean()) / mv[sc].std(), mv["age"], mv["sex"], mv["gap"]])
        fit_m = PHReg(mv["time_d"].values, mv_x, status=mv["event"].values).fit()
        hr_m, p_m = float(np.exp(fit_m.params[0])), float(fit_m.pvalues[0])
        print(f"  {lbl:28s} (n={len(sub):3d}, deaths={int(sub['event'].sum()):2d}) | {sc:11s}: Uni HR/SD={hr_u:.2f} (p={p_u:.2e}) | Adj(Age+Sex+GAP) HR/SD={hr_m:.2f} (p={p_m:.2e})")
