import os, gzip, time, urllib.request
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.stats.multitest import multipletests

BASE_DL = r"./data_raw\nature_expansion_s7_10"
TCGA_DIR = os.path.join(BASE_DL, "tcga_pancan")
LIV262_DIR = os.path.join(BASE_DL, "clinical_ext")
BASE = r".\results"
OUT_TCGA = os.path.join(BASE, "stage9b_tcga_pancancer")
OUT_CLIN = os.path.join(BASE, "stage10_clinical_expansion")
os.makedirs(OUT_TCGA, exist_ok=True)
os.makedirs(OUT_CLIN, exist_ok=True)

u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
u4_up = [g for g in u4_up if g not in ECM_BAN]
u4_dn = [g for g in u4_dn if g not in ECM_BAN]
SEC10 = ["GDF15", "MMP7", "TNFRSF12A", "LAMC2", "IL32", "ICAM1", "ANXA1", "ANXA2", "ITGB6", "ITGAV"]
NEED = set(u4_up) | set(u4_dn) | set(SEC10) | {"COL1A1", "EPCAM"}

def dl_polite(url, out_path):
    if os.path.exists(out_path) and os.path.getsize(out_path) > 5000:
        return True
    for att in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
            with urllib.request.urlopen(req, timeout=180) as r, open(out_path + ".tmp", "wb") as f:
                while True:
                    b = r.read(1024 * 1024)
                    if not b: break
                    f.write(b)
            os.replace(out_path + ".tmp", out_path)
            time.sleep(1.5)
            return True
        except Exception as e:
            print(f"  RETRY {os.path.basename(out_path)} att={att+1} ({e})", flush=True)
            time.sleep(5 * (att + 1))
    return False

def zscore_sig(expr_df, up_g, dn_g=None):
    u = [g for g in up_g if g in expr_df.index]
    zu = expr_df.loc[u].sub(expr_df.loc[u].mean(axis=1), axis=0).div(expr_df.loc[u].std(axis=1).replace(0, np.nan), axis=0)
    sc = zu.mean(axis=0)
    if dn_g:
        d = [g for g in dn_g if g in expr_df.index]
        if d:
            zd = expr_df.loc[d].sub(expr_df.loc[d].mean(axis=1), axis=0).div(expr_df.loc[d].std(axis=1).replace(0, np.nan), axis=0)
            sc = sc - zd.mean(axis=0)
    return sc

# ==================== PART 1: LIVER FIBROSIS COHORT #2 (GSE269412, n=262) ====================
f_cnt = os.path.join(LIV262_DIR, "GSE269412_counts.txt.gz")
f_mat = os.path.join(LIV262_DIR, "GSE269412_series_matrix.txt.gz")
dl_polite("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE269nnn/GSE269412/suppl/GSE269412_DRX0FLO_rnaseq_count_mat.txt.gz", f_cnt)
dl_polite("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE269nnn/GSE269412/matrix/GSE269412_series_matrix.txt.gz", f_mat)

titles, gsms, chars = [], [], []
with gzip.open(f_mat, "rt", errors="ignore") as f:
    for l in f:
        if l.startswith("!Sample_title"): titles = [x.strip('"') for x in l.strip().split("\t")[1:]]
        elif l.startswith("!Sample_geo_accession"): gsms = [x.strip('"') for x in l.strip().split("\t")[1:]]
        elif l.startswith("!Sample_characteristics_ch1"): chars.append([x.strip('"') for x in l.strip().split("\t")[1:]])
m269 = {}
for i, t in enumerate(titles):
    m269[t] = {"gsm": gsms[i] if i < len(gsms) else "", "title": t}
    for c in chars:
        if i < len(c) and ": " in c[i]:
            k, v = c[i].split(": ", 1)
            m269[t][k.strip().lower()] = v.strip()
m269_df = pd.DataFrame.from_dict(m269, orient="index")
print(f"=== 1. LIVER FIBROSIS COHORT #2 (GSE269412, n={len(m269_df)}) ===", flush=True)
print("  Meta cols:", list(m269_df.columns))
for col in m269_df.columns:
    if col not in ("gsm", "title") and m269_df[col].nunique() <= 12:
        print(f"    {col}:", m269_df[col].value_counts().to_dict())

# ==================== PART 2: TCGA PAN-CANCER (12 EPITHELIAL CARCINOMAS + 2 NON-EPITHELIAL CONTROLS!) ====================
# Epithelial carcinomas spanning our 4 visceral organs + pancreas/stomach/breast/bladder/squamous vs non-epithelial controls (GBM, LGG/SARC)
CANCERS = [
    ("LIHC", "Epithelial_Visceral"), ("KIRC", "Epithelial_Visceral"), ("KIRP", "Epithelial_Visceral"),
    ("LUAD", "Epithelial_Visceral"), ("COAD", "Epithelial_Visceral"), ("READ", "Epithelial_Visceral"),
    ("PAAD", "Epithelial_Visceral"), ("STAD", "Epithelial_Visceral"), ("BRCA", "Epithelial_Glandular"),
    ("LUSC", "Epithelial_Squamous"), ("HNSC", "Epithelial_Squamous"), ("BLCA", "Epithelial_Urothelial"),
    ("GBM",  "NonEpithelial_Ctrl"),  ("SARC", "NonEpithelial_Ctrl"),
]
surv = pd.read_csv(os.path.join(TCGA_DIR, "Survival_SupplementalTable_S1.tsv"), sep="\t")
surv = surv.set_index("sample")

tcga_rows = []
print(f"\n=== 2. TCGA PAN-CANCER ATLAS ({len(CANCERS)} CANCER TYPES: TUMOR vs NORMAL + MULTIVARIABLE COX OS/PFI) ===", flush=True)
for code, ctype in CANCERS:
    fp = os.path.join(TCGA_DIR, f"TCGA.{code}.HiSeqV2.gz")
    url = f"https://tcga.xenahubs.net/download/TCGA.{code}.sampleMap%2FHiSeqV2.gz"
    ok = dl_polite(url, fp)
    if not ok:
        print(f"  SKIP {code} (download failed)", flush=True)
        continue
    # Stream only needed genes (~80 genes) so memory & runtime are instant!
    erows = {}
    with gzip.open(fp, "rt", errors="ignore") as f:
        hdr = f.readline().strip().split("\t")
        samps = hdr[1:]
        for l in f:
            tab = l.find("\t")
            g = l[:tab]
            if g in NEED:
                erows[g] = np.fromstring(l[tab+1:], sep="\t", dtype=np.float64)
    ed = pd.DataFrame.from_dict(erows, orient="index", columns=samps)
    # Separate Primary Tumors (-01) vs Matched Solid Tissue Normals (-11)
    tum_s = [s for s in samps if s.endswith("-01")]
    nor_s = [s for s in samps if s.endswith("-11")]

    # 2A. Tumor vs Normal activation (z-scored across tumor + normal jointly)
    auc_tn, p_tn, d_tn = np.nan, np.nan, np.nan
    if len(tum_s) >= 20 and len(nor_s) >= 5:
        sc_tn = zscore_sig(ed[tum_s + nor_s], u4_up, u4_dn)
        auc_tn = roc_auc_score([1]*len(tum_s) + [0]*len(nor_s), sc_tn)
        p_tn = stats.mannwhitneyu(sc_tn[tum_s], sc_tn[nor_s]).pvalue
        d_tn = float(sc_tn[tum_s].median() - sc_tn[nor_s].median())

    # 2B. Strictly Primary Tumor Cox OS & PFI (Z-scored STRICTLY within Primary Tumors, adjusted for Age + Sex!)
    # Deduplicate to 1 primary tumor per patient!
    sub_s = surv.loc[surv.index.intersection(tum_s)].copy()
    sub_s = sub_s.drop_duplicates(subset=["_PATIENT"])
    sc_t_att = zscore_sig(ed[sub_s.index], u4_up, u4_dn)
    sc_t_sec = zscore_sig(ed[sub_s.index], SEC10)
    sub_s["Attr4"] = sc_t_att
    sub_s["Sec10"] = sc_t_sec
    sub_s["age"] = pd.to_numeric(sub_s["age_at_initial_pathologic_diagnosis"], errors="coerce")
    sub_s["male"] = (sub_s["gender"].str.upper() == "MALE").astype(float)

    def fit_cox(df_c, tcol, ecol, scol):
        d = df_c.dropna(subset=[tcol, ecol, scol, "age"]).copy()
        d = d[d[tcol] > 0]
        if len(d) < 30 or d[ecol].sum() < 15:
            return np.nan, np.nan, len(d), int(d[ecol].sum())
        xz = (d[scol] - d[scol].mean()) / d[scol].std()
        X = np.column_stack([xz.values, d["age"].values, d["male"].values]) if d["male"].nunique() > 1 else np.column_stack([xz.values, d["age"].values])
        fit = PHReg(d[tcol].values, X, status=d[ecol].values).fit()
        return float(np.exp(fit.params[0])), float(fit.pvalues[0]), len(d), int(d[ecol].sum())

    hr_os, p_os, n_os, ev_os = fit_cox(sub_s, "OS.time", "OS", "Attr4")
    hr_os_s, p_os_s, _, _ = fit_cox(sub_s, "OS.time", "OS", "Sec10")
    hr_pfi, p_pfi, n_pfi, ev_pfi = fit_cox(sub_s, "PFI.time", "PFI", "Attr4")

    rec = {
        "cancer": code, "lineage_class": ctype, "n_tum": len(tum_s), "n_norm": len(nor_s),
        "TN_AUROC": round(auc_tn, 4) if pd.notna(auc_tn) else np.nan,
        "TN_delta": round(d_tn, 3) if pd.notna(d_tn) else np.nan, "TN_p": p_tn,
        "n_OS": n_os, "events_OS": ev_os,
        "OS_Attr4_adjHR": round(hr_os, 3), "OS_Attr4_p": p_os,
        "OS_Sec10_adjHR": round(hr_os_s, 3), "OS_Sec10_p": p_os_s,
        "PFI_Attr4_adjHR": round(hr_pfi, 3), "PFI_Attr4_p": p_pfi,
    }
    tcga_rows.append(rec)
    print(f"  {code:5s} ({ctype:21s}, n={n_os:4d}, ev={ev_os:3d}) | T-vs-N AUC={str(rec['TN_AUROC']):>6s} | Adj OS Attr4 HR={hr_os:.2f} (p={p_os:.2e}) | Sec10 HR={hr_os_s:.2f} (p={p_os_s:.2e}) | PFI HR={hr_pfi:.2f} (p={p_pfi:.2e})", flush=True)

tdf = pd.DataFrame(tcga_rows)
tdf["OS_Attr4_q"] = multipletests(tdf["OS_Attr4_p"].fillna(1.0), method="fdr_bh")[1]
tdf["OS_Sec10_q"] = multipletests(tdf["OS_Sec10_p"].fillna(1.0), method="fdr_bh")[1]
tdf.to_csv(os.path.join(OUT_TCGA, "tcga_14cancers_attractor_hijacking_and_cox.csv"), index=False)
print(f"\nTOTAL TCGA PATIENTS ANALYZED: N={tdf['n_OS'].sum():,} | Epithelial carcinomas with Adj OS HR>1 & q<0.05: {((tdf['lineage_class'].str.startswith('Epithelial')) & (tdf['OS_Attr4_adjHR']>1) & (tdf['OS_Attr4_q']<0.05)).sum()}/{(tdf['lineage_class'].str.startswith('Epithelial')).sum()} (Attr4), {((tdf['lineage_class'].str.startswith('Epithelial')) & (tdf['OS_Sec10_adjHR']>1) & (tdf['OS_Sec10_q']<0.05)).sum()}/{(tdf['lineage_class'].str.startswith('Epithelial')).sum()} (Sec10)")
