import os, gzip, urllib.request
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

CLIN_EXT = r"./data_raw\nature_expansion_s7_10\clinical_ext"
CLIN_OLD = r"./data_raw\stage6_clinical"
BASE = r".\results"
OUT = os.path.join(BASE, "stage10_clinical_expansion")
os.makedirs(OUT, exist_ok=True)

# 1. Ensure GPL570 & GPL6480 annotations are cached
for gpl in ["GPL570", "GPL6480"]:
    out = os.path.join(CLIN_OLD, f"{gpl}_annot.txt")
    if not os.path.exists(out) or os.path.getsize(out) < 10000:
        u = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gpl}&targ=self&form=text&view=data"
        data = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"}), timeout=90).read()
        with open(out, "wb") as f: f.write(data)
        print(f"Downloaded {gpl}: {len(data)/1e6:.1f} MB", flush=True)

u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
u4_up = [g for g in u4_up if g not in ECM_BAN]
u4_dn = [g for g in u4_dn if g not in ECM_BAN]
SEC10 = ["GDF15", "MMP7", "TNFRSF12A", "LAMC2", "IL32", "ICAM1", "ANXA1", "ANXA2", "ITGB6", "ITGAV"]
NEED = set(u4_up) | set(u4_dn) | set(SEC10) | {"COL1A1"}

def load_gpl_map(gpl):
    pmap = {}
    with open(os.path.join(CLIN_OLD, f"{gpl}_annot.txt"), "r", errors="ignore") as f:
        in_t, hdr = False, None
        for l in f:
            if l.startswith("!platform_table_begin"): in_t = True; continue
            if l.startswith("!platform_table_end"): break
            if in_t:
                p = l.rstrip("\n").split("\t")
                if hdr is None:
                    hdr = p
                    i_id = hdr.index("ID")
                    i_sym = next((i for i, h in enumerate(hdr) if h in ("Gene Symbol", "GENE_SYMBOL")), -1)
                    i_ga = hdr.index("gene_assignment") if "gene_assignment" in hdr else -1
                else:
                    sym = ""
                    if i_sym >= 0 and len(p) > i_sym:
                        sym = p[i_sym].split("///")[0].strip()
                    elif i_ga >= 0 and len(p) > i_ga and "//" in p[i_ga]:
                        parts = [x.strip() for x in p[i_ga].split("//")]
                        if len(parts) >= 2: sym = parts[1]
                    if sym in NEED:
                        pmap[p[i_id].strip()] = sym
    return pmap

def parse_matrix(mat_path, pmap):
    meta, gsms, erows = {}, [], {}
    with gzip.open(mat_path, "rt", errors="ignore") as f:
        in_d = False
        for l in f:
            if l.startswith("!Sample_geo_accession"):
                gsms = [x.strip('"') for x in l.strip().split("\t")[1:]]
                for g in gsms: meta[g] = {"gsm": g}
            elif l.startswith("!Sample_title"):
                for g, v in zip(gsms, [x.strip('"') for x in l.strip().split("\t")[1:]]): meta[g]["title"] = v
            elif l.startswith("!Sample_characteristics_ch1"):
                for g, v in zip(gsms, [x.strip('"') for x in l.strip().split("\t")[1:]]):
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
                    if sym not in erows or np.nanmean(vals) > np.nanmean(erows[sym]): erows[sym] = vals
    ed = pd.DataFrame.from_dict(erows, orient="index", columns=gsms)
    if ed.values.size and np.nanmax(ed.values) > 50: ed = np.log2(np.maximum(ed, 0) + 1.0)
    return pd.DataFrame.from_dict(meta, orient="index"), ed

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

# ==================== 1. IBD INFLIXIMAB ANTI-TNF RESPONSE & REVERSAL (GSE16879, n=133) ====================
m168, e168 = parse_matrix(os.path.join(CLIN_EXT, "GSE16879_series_matrix.txt.gz"), load_gpl_map("GPL570"))
# Strictly filter to COLON biopsies (per Law 2 / Exposure Gate: NEVER mix colon & ileum!)
m168_col = m168[m168["tissue"].str.contains("Colon", case=False, na=False)].copy()
e168_col = e168[m168_col.index]
m168_col["Attr4"], nu = zscore_sig(e168_col, u4_up, u4_dn)
m168_col["Sec10"], _ = zscore_sig(e168_col, SEC10)
m168_col.to_csv(os.path.join(OUT, "ibd_gse16879_colon_infliximab.csv"))

resp_col = [c for c in m168_col.columns if "response" in c][0]
time_col = [c for c in m168_col.columns if "before or after" in c][0]
pre = m168_col[m168_col[time_col].str.contains("Before", case=False, na=False)].copy()
post = m168_col[m168_col[time_col].str.contains("After", case=False, na=False)].copy()
nr_pre = pre[pre[resp_col].str.contains("No", case=False, na=False)]
r_pre = pre[pre[resp_col].str.contains("Yes", case=False, na=False)]
r_post = post[post[resp_col].str.contains("Yes", case=False, na=False)]
nr_post = post[post[resp_col].str.contains("No", case=False, na=False)]
print(f"=== 1. IBD COLON ANTI-TNF (INFLIXIMAB) RESPONSE & REVERSAL (GSE16879 COLON ONLY, n={len(m168_col)}) ===")
print(f"  PRE-TREATMENT NON-RESPONDER (n={len(nr_pre)}) vs RESPONDER (n={len(r_pre)}):")
for sc in ["Attr4", "Sec10"]:
    auc = roc_auc_score([1]*len(nr_pre) + [0]*len(r_pre), pd.concat([nr_pre[sc], r_pre[sc]]))
    p = stats.mannwhitneyu(nr_pre[sc], r_pre[sc]).pvalue
    print(f"    {sc:6s}: NR med={nr_pre[sc].median():+.3f} vs R med={r_pre[sc].median():+.3f} | Predict Non-Response AUROC={auc:.4f} (MW p={p:.2e})")
print(f"  THERAPY REVERSAL (POST vs PRE INFLIXIMAB):")
for sc in ["Attr4", "Sec10"]:
    p_r = stats.mannwhitneyu(r_post[sc], r_pre[sc]).pvalue
    p_nr = stats.mannwhitneyu(nr_post[sc], nr_pre[sc]).pvalue
    print(f"    {sc:6s}: Responders {r_pre[sc].median():+.3f} -> {r_post[sc].median():+.3f} (p={p_r:.2e}) | Non-Responders {nr_pre[sc].median():+.3f} -> {nr_post[sc].median():+.3f} (p={p_nr:.2e})")

# ==================== 2. IBD VEDOLIZUMAB + INFLIXIMAB (GSE73661, n=178; STRICTLY UNIQUE PATIENTS AT W0!) ====================
m736, e736 = parse_matrix(os.path.join(CLIN_EXT, "GSE73661_series_matrix.txt.gz"), load_gpl_map("GPL6244"))
m736["Attr4"], _ = zscore_sig(e736, u4_up, u4_dn)
m736["Sec10"], _ = zscore_sig(e736, SEC10)
m736["mayo"] = pd.to_numeric(m736.get("mayo endoscopic subscore"), errors="coerce")
m736.to_csv(os.path.join(OUT, "ibd_gse73661_vdz_ifx.csv"))
w0 = m736[(m736.get("week (w)") == "W0")].copy()
# Deduplicate strictly by patient ID at W0 (zero longitudinal repeat inflation!)
pid_col = [c for c in w0.columns if "individual" in c][0]
w0 = w0.drop_duplicates(subset=[pid_col])
# Check responder status from title or post-treatment Mayo score (healed = Mayo 0-1 at W6/W52!)
healed_pids = set(m736[(m736.get("week (w)").isin(["W4_W6", "W6", "W52"])) & (m736["mayo"] <= 1)][pid_col])
active_pids = set(m736[(m736.get("week (w)").isin(["W4_W6", "W6", "W52"])) & (m736["mayo"] >= 2)][pid_col]) - healed_pids
w0_h = w0[w0[pid_col].isin(healed_pids)]
w0_nr = w0[w0[pid_col].isin(active_pids)]
print(f"\n=== 2. IBD UC VEDOLIZUMAB / INFLIXIMAB BASELINE W0 (GSE73661, UNIQUE PATIENTS n={len(w0)}) ===")
if len(w0_h) >= 4 and len(w0_nr) >= 4:
    for sc in ["Attr4", "Sec10"]:
        auc = roc_auc_score([1]*len(w0_nr) + [0]*len(w0_h), pd.concat([w0_nr[sc], w0_h[sc]]))
        p = stats.mannwhitneyu(w0_nr[sc], w0_h[sc]).pvalue
        print(f"  W0 Non-Healer (n={len(w0_nr)}) vs Healer (n={len(w0_h)}) | {sc:6s}: AUROC={auc:.4f} (MW p={p:.2e})")
# Also check W0 Active UC vs Control & Mayo score correlation across unique W0+Ctrl patients!
ctrl736 = m736[m736.get("week (w)") == "CO"].drop_duplicates(subset=[pid_col])
print(f"  Active UC W0 (n={len(w0)}) vs Control (n={len(ctrl736)}): Attr4 AUROC={roc_auc_score([1]*len(w0)+[0]*len(ctrl736), pd.concat([w0['Attr4'], ctrl736['Attr4']])):.4f} (MW p={stats.mannwhitneyu(w0['Attr4'], ctrl736['Attr4']).pvalue:.2e})")

# ==================== 3. LUNG LGRC LARGE COHORT (GSE47460, n=582 across GPL14550 & GPL6480!) ====================
print("\n=== 3. LUNG LGRC LARGE MULTICENTER COHORT (GSE47460, TWO PLATFORMS ANALYZED SEPARATELY — ZERO COMBAT) ===")
for gpl, fn in [("GPL14550", "GSE47460-GPL14550_series_matrix.txt.gz"), ("GPL6480", "GSE47460-GPL6480_series_matrix.txt.gz")]:
    m47, e47 = parse_matrix(os.path.join(CLIN_EXT, fn), load_gpl_map(gpl))
    m47["Attr4"], nu47 = zscore_sig(e47, u4_up, u4_dn)
    m47["Sec10"], _ = zscore_sig(e47, SEC10)
    m47.to_csv(os.path.join(OUT, f"lung_gse47460_{gpl}_scores.csv"))
    dcol = next((c for c in m47.columns if "disease" in c or "diagnosis" in c), None)
    if dcol is None: continue
    ild = m47[m47[dcol].str.contains("Interstitial|IPF|UIP", case=False, na=False)]
    copd = m47[m47[dcol].str.contains("COPD", case=False, na=False)]
    ctl = m47[m47[dcol].str.contains("Control", case=False, na=False)]
    auc_i = roc_auc_score([1]*len(ild) + [0]*len(ctl), pd.concat([ild["Attr4"], ctl["Attr4"]]))
    p_i = stats.mannwhitneyu(ild["Attr4"], ctl["Attr4"]).pvalue
    auc_s = roc_auc_score([1]*len(ild) + [0]*len(ctl), pd.concat([ild["Sec10"], ctl["Sec10"]]))
    print(f"  {gpl} (Total n={len(m47)}, ILD={len(ild)}, COPD={len(copd)}, Ctrl={len(ctl)}) | ILD vs Ctrl: Attr4 AUROC={auc_i:.4f} (p={p_i:.2e}), Sec10 AUROC={auc_s:.4f}")
    # Check FVC / DLCO strictly WITHIN ILD patients!
    for fcol in [c for c in m47.columns if "fvc" in c or "dlco" in c]:
        vals = pd.to_numeric(ild[fcol], errors="coerce")
        sub = ild.loc[vals.dropna().index]
        if len(sub) >= 20:
            r1, p1 = stats.spearmanr(sub["Attr4"], vals.loc[sub.index])
            r2, p2 = stats.spearmanr(sub["Sec10"], vals.loc[sub.index])
            print(f"    WITHIN ILD ({gpl}, n={len(sub):3d}) vs {fcol:28s}: Attr4 rho={r1:+.4f} (p={p1:.2e}) | Sec10 rho={r2:+.4f} (p={p2:.2e})")
