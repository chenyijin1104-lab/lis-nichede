import os, re, gzip, tarfile
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

CLIN_DIR = r"./data_raw\stage6_clinical"
BASE = r".\results"
EXT_LIV = r"./archive_output"
OUT_DIR = os.path.join(BASE, "stage6_clinical")
os.makedirs(OUT_DIR, exist_ok=True)

# Load Universal 4-Organ Conserved Epithelial Attractor (strictly ZERO collagen/ECM/fibroblast genes!)
u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()
# Verify zero stromal collagen overlap
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
u4_up = [g for g in u4_up if g not in ECM_BAN]
u4_dn = [g for g in u4_dn if g not in ECM_BAN]
SEC_PANEL = ["GDF15", "MMP7", "TNFRSF12A", "LAMC2", "IL32", "ICAM1", "ANXA1", "ANXA2", "ITGB6", "ITGAV"]

def zscore_sig(expr_df, up_g, dn_g=None):
    # expr_df: genes x samples (log2 expression), z-score each gene across samples cleanly
    u = [g for g in up_g if g in expr_df.index]
    zu = expr_df.loc[u].sub(expr_df.loc[u].mean(axis=1), axis=0).div(expr_df.loc[u].std(axis=1).replace(0, np.nan), axis=0)
    sc = zu.mean(axis=0)
    if dn_g:
        d = [g for g in dn_g if g in expr_df.index]
        if d:
            zd = expr_df.loc[d].sub(expr_df.loc[d].mean(axis=1), axis=0).div(expr_df.loc[d].std(axis=1).replace(0, np.nan), axis=0)
            sc = sc - zd.mean(axis=0)
    return sc, len(u)

# Build ENSG -> Symbol map directly from GSE247128 10x features.tsv.gz (33,538 human genes, clean unversioned ENSG)
feat_gz = r"./data_raw\stage5_expansion\liver_psc_snrna\GSM7883929_PBC001_SN_3pr_features.tsv.gz"
ensg_map = {}
with gzip.open(feat_gz, "rt", errors="ignore") as f:
    for l in f:
        p = l.strip().split("\t")
        if len(p) >= 2:
            ensg_map[p[0].split(".")[0]] = p[1]

# ==================== 1. LIVER MASH F0-F4 (GSE135251, n=216) ====================
meta_rows = {}
with gzip.open(os.path.join(CLIN_DIR, "GSE135251_series_matrix.txt.gz"), "rt", errors="ignore") as f:
    gsms = []
    for l in f:
        if l.startswith("!Sample_geo_accession"):
            gsms = [x.strip('"') for x in l.strip().split("\t")[1:]]
            for g in gsms: meta_rows[g] = {"gsm": g}
        elif l.startswith("!Sample_characteristics_ch1"):
            vals = [x.strip('"') for x in l.strip().split("\t")[1:]]
            for g, v in zip(gsms, vals):
                if ": " in v:
                    k, vv = v.split(": ", 1)
                    meta_rows[g][k.strip().lower()] = vv.strip()
m135 = pd.DataFrame.from_dict(meta_rows, orient="index")
m135["fibrosis"] = pd.to_numeric(m135["fibrosis stage"], errors="coerce")
m135["nas"] = pd.to_numeric(m135["nas score"], errors="coerce")

cnts = {}
with tarfile.open(os.path.join(CLIN_DIR, "GSE135251_RAW.tar")) as tf:
    for mem in tf.getmembers():
        if not mem.name.endswith(".gz"): continue
        gsm = mem.name.split("_")[0]
        raw = gzip.decompress(tf.extractfile(mem).read()).decode("utf-8", errors="ignore").splitlines()
        s = {}
        for l in raw:
            p = l.split("\t")
            if len(p) == 2 and p[0].startswith("ENSG"):
                sym = ensg_map.get(p[0].split(".")[0])
                if sym:
                    s[sym] = s.get(sym, 0.0) + float(p[1])
        cnts[gsm] = s
e135 = pd.DataFrame(cnts).fillna(0.0)
e135 = np.log2(e135.div(np.maximum(e135.sum(axis=0), 1.0), axis=1) * 1e6 + 1.0)
common135 = m135.index.intersection(e135.columns)
m135 = m135.loc[common135].copy()
m135["Attr4_UP_DN"], n_u135 = zscore_sig(e135[common135], u4_up, u4_dn)
m135["Attr4_UP"], _ = zscore_sig(e135[common135], u4_up)
m135["Secreted10"], n_s135 = zscore_sig(e135[common135], SEC_PANEL)
m135["COL1A1"] = e135.loc["COL1A1", common135] if "COL1A1" in e135.index else np.nan
m135.to_csv(os.path.join(OUT_DIR, "liver_gse135251_n216_scores.csv"))

v135 = m135.dropna(subset=["fibrosis"])
r_f, p_f = stats.spearmanr(v135["Attr4_UP_DN"], v135["fibrosis"])
r_s, p_s = stats.spearmanr(v135["Secreted10"], v135["fibrosis"])
kw_p = stats.kruskal(*[g["Attr4_UP_DN"].values for _, g in v135.groupby("fibrosis")]).pvalue
y_adv = (v135["fibrosis"] >= 3).astype(int)
auc_attr = roc_auc_score(y_adv, v135["Attr4_UP_DN"])
auc_sec = roc_auc_score(y_adv, v135["Secreted10"])
auc_col = roc_auc_score(y_adv, v135["COL1A1"])
# Multivariable OLS adjusting for NAS + COL1A1
v135_mv = v135.dropna(subset=["fibrosis", "nas", "COL1A1"])
X_mv = sm.add_constant(v135_mv[["Attr4_UP_DN", "nas", "COL1A1"]])
ols_mv = sm.OLS(v135_mv["fibrosis"], X_mv).fit()

print(f"=== 1. LIVER MASH BIOPSY FIBROSIS STAGE F0-F4 (GSE135251, n={len(v135)}, {n_u135} UP genes) ===")
print(f"  Attr4 (UP-DN) vs Fibrosis Stage : rho={r_f:+.4f} (p={p_f:.2e}) | KW p={kw_p:.2e} | F3-4 AUROC={auc_attr:.4f} (COL1A1 AUROC={auc_col:.4f})")
print(f"  Secreted10    vs Fibrosis Stage : rho={r_s:+.4f} (p={p_s:.2e}) | F3-4 AUROC={auc_sec:.4f}")
print(f"  Stage medians (Attr4_UP_DN)     : " + ", ".join(f"F{int(k)}={v:.2f} (n={len(g)})" for k, g in v135.groupby("fibrosis") for v in [g["Attr4_UP_DN"].median()]))
print(f"  Multivariable OLS (Fib ~ Attr4 + NAS + COL1A1): Attr4 beta={ols_mv.params['Attr4_UP_DN']:+.3f} (p={ols_mv.pvalues['Attr4_UP_DN']:.2e}), NAS p={ols_mv.pvalues['nas']:.2e}, COL1A1 p={ols_mv.pvalues['COL1A1']:.2e}")

# ==================== 2. KIDNEY CKD BIOPSY eGFR / TIF% / PROGRESSION (GSE137570, n=24+17) ====================
xl_path = os.path.join(CLIN_DIR, "GSE137570_counts.xlsx")
c1 = pd.read_excel(xl_path, sheet_name="COHORT 1_NORMALIZED READ COUNTS")
c1 = c1.set_index(c1.columns[0])
c1_meta = c1.loc[["Age", "Gender", "GFR", "TIF"]].T.apply(pd.to_numeric, errors="coerce")
# GSE137570 normalized counts are ALREADY on log2/VSN scale (median ~8.55, max ~20.99) -> DO NOT double-log!
c1_expr = c1.drop(index=["Age", "Gender", "GFR", "TIF"]).apply(pd.to_numeric, errors="coerce").dropna()
c1_meta["Attr4_UP_DN"], n_uk1 = zscore_sig(c1_expr, u4_up, u4_dn)
c1_meta["Secreted10"], _ = zscore_sig(c1_expr, SEC_PANEL)
c1_meta["COL1A1"] = c1_expr.loc["COL1A1"] if "COL1A1" in c1_expr.index else np.nan
c1_meta.to_csv(os.path.join(OUT_DIR, "kidney_gse137570_c1_n24_scores.csv"))

r_tif, p_tif = stats.spearmanr(c1_meta["Attr4_UP_DN"], c1_meta["TIF"])
r_gfr, p_gfr = stats.spearmanr(c1_meta["Attr4_UP_DN"], c1_meta["GFR"])
r_stif, p_stif = stats.spearmanr(c1_meta["Secreted10"], c1_meta["TIF"])
r_sgfr, p_sgfr = stats.spearmanr(c1_meta["Secreted10"], c1_meta["GFR"])
ols_k = sm.OLS(c1_meta["GFR"], sm.add_constant(c1_meta[["Attr4_UP_DN", "Age", "Gender", "COL1A1"]])).fit()

c2 = pd.read_excel(xl_path, sheet_name="COHORT 2_NORMALIZED READ COUNTS")
c2 = c2.set_index(c2.columns[0])
c2_meta = c2.loc[["Age", "Gender", "CKD_Progression"]].T.apply(pd.to_numeric, errors="coerce")
c2_expr = c2.drop(index=["Age", "Gender", "CKD_Progression"]).apply(pd.to_numeric, errors="coerce").dropna()
c2_meta["Attr4_UP_DN"], _ = zscore_sig(c2_expr, u4_up, u4_dn)
c2_meta["Secreted10"], _ = zscore_sig(c2_expr, SEC_PANEL)
c2_meta.to_csv(os.path.join(OUT_DIR, "kidney_gse137570_c2_n17_scores.csv"))
p_prog = stats.mannwhitneyu(c2_meta[c2_meta["CKD_Progression"] == 1]["Attr4_UP_DN"], c2_meta[c2_meta["CKD_Progression"] == 0]["Attr4_UP_DN"]).pvalue
auc_prog = roc_auc_score(c2_meta["CKD_Progression"], c2_meta["Attr4_UP_DN"])
auc_prog_s = roc_auc_score(c2_meta["CKD_Progression"], c2_meta["Secreted10"])

print(f"\n=== 2. KIDNEY CKD BIOPSY TIF%, eGFR & PROGRESSION (GSE137570 C1 n={len(c1_meta)}, C2 n={len(c2_meta)}) ===")
print(f"  C1 Attr4 vs Tubulointerstitial Fibrosis % : rho={r_tif:+.4f} (p={p_tif:.2e}) | vs eGFR: rho={r_gfr:+.4f} (p={p_gfr:.2e})")
print(f"  C1 Secreted10 vs TIF%                     : rho={r_stif:+.4f} (p={p_stif:.2e}) | vs eGFR: rho={r_sgfr:+.4f} (p={p_sgfr:.2e})")
print(f"  C1 Multivar OLS (eGFR ~ Attr4 + Age + Sex + COL1A1): Attr4 beta={ols_k.params['Attr4_UP_DN']:+.2f} (p={ols_k.pvalues['Attr4_UP_DN']:.3e}), COL1A1 p={ols_k.pvalues['COL1A1']:.3e}")
print(f"  C2 Longitudinal CKD Progression (n={int(c2_meta['CKD_Progression'].sum())} prog vs {int((c2_meta['CKD_Progression']==0).sum())} non): Attr4 AUROC={auc_prog:.4f} (MW p={p_prog:.4f}) | Secreted10 AUROC={auc_prog_s:.4f}")

# ==================== 3. KIDNEY DKD MICRODISSECTED TUBULES (GSE30529, n=22) ====================
gpl571 = {}
with open(os.path.join(CLIN_DIR, "GPL571_annot.txt"), "r", errors="ignore") as f:
    in_t = False; hdr = None
    for l in f:
        if l.startswith("!platform_table_begin"): in_t = True; continue
        if l.startswith("!platform_table_end"): break
        if in_t:
            p = l.rstrip("\n").split("\t")
            if hdr is None: hdr = p; i_id, i_sym = hdr.index("ID"), hdr.index("Gene Symbol")
            elif len(p) > i_sym and p[i_sym].strip():
                gpl571[p[i_id].strip()] = p[i_sym].split("///")[0].strip()

titles30, gsms30, expr30_rows = [], [], {}
with gzip.open(os.path.join(CLIN_DIR, "GSE30529_series_matrix.txt.gz"), "rt", errors="ignore") as f:
    in_d = False
    for l in f:
        if l.startswith("!Sample_title"): titles30 = [x.strip('"') for x in l.strip().split("\t")[1:]]
        elif l.startswith("!Sample_geo_accession"): gsms30 = [x.strip('"') for x in l.strip().split("\t")[1:]]
        elif l.startswith("!series_matrix_table_begin"): in_d = True; f.readline(); continue
        elif l.startswith("!series_matrix_table_end"): break
        elif in_d:
            p = l.strip().split("\t")
            sym = gpl571.get(p[0].strip('"'))
            if sym:
                vals = np.array([float(x) for x in p[1:]])
                if sym not in expr30_rows or vals.mean() > expr30_rows[sym].mean():
                    expr30_rows[sym] = vals
e30 = pd.DataFrame.from_dict(expr30_rows, orient="index", columns=gsms30)
if e30.values.max() > 50: e30 = np.log2(np.maximum(e30, 0) + 1.0)
m30 = pd.DataFrame({"title": titles30}, index=gsms30)
m30["is_DKD"] = m30["title"].str.contains("DKD|diabet", case=False).astype(int)
m30["Attr4_UP_DN"], _ = zscore_sig(e30, u4_up, u4_dn)
m30["Secreted10"], _ = zscore_sig(e30, SEC_PANEL)
p30 = stats.mannwhitneyu(m30[m30["is_DKD"] == 1]["Attr4_UP_DN"], m30[m30["is_DKD"] == 0]["Attr4_UP_DN"]).pvalue
auc30 = roc_auc_score(m30["is_DKD"], m30["Attr4_UP_DN"])
auc30s = roc_auc_score(m30["is_DKD"], m30["Secreted10"])
print(f"\n=== 3. KIDNEY MICRODISSECTED DKD TUBULES (GSE30529, n={int(m30['is_DKD'].sum())} DKD vs {int((m30['is_DKD']==0).sum())} Ctrl) ===")
print(f"  Attr4 (UP-DN): AUROC={auc30:.4f} (MW p={p30:.2e}) | Secreted10: AUROC={auc30s:.4f}")
