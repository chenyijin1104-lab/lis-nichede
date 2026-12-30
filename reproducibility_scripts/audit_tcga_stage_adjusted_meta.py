import os, gzip, re
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.duration.hazard_regression import PHReg

TCGA_DIR = r"./data_raw\nature_expansion_s7_10\tcga_pancan"
BASE = r".\results"
OUT_TCGA = os.path.join(BASE, "stage9b_tcga_pancancer")

u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
u4_up = [g for g in u4_up if g not in ECM_BAN]
u4_dn = [g for g in u4_dn if g not in ECM_BAN]
NEED = set(u4_up) | set(u4_dn)

surv = pd.read_csv(os.path.join(TCGA_DIR, "Survival_SupplementalTable_S1.tsv"), sep="\t").set_index("sample")

def parse_stage(s):
    if pd.isna(s): return np.nan
    s = str(s).upper()
    if "IV" in s: return 4.0
    if "III" in s: return 3.0
    if "II" in s: return 2.0
    if "I" in s: return 1.0
    return np.nan

surv["stage_num"] = surv["ajcc_pathologic_tumor_stage"].map(parse_stage)

def zscore_sig(expr_df, up_g, dn_g):
    u = [g for g in up_g if g in expr_df.index]
    d = [g for g in dn_g if g in expr_df.index]
    zu = expr_df.loc[u].sub(expr_df.loc[u].mean(axis=1), axis=0).div(expr_df.loc[u].std(axis=1).replace(0, np.nan), axis=0).mean(axis=0)
    zd = expr_df.loc[d].sub(expr_df.loc[d].mean(axis=1), axis=0).div(expr_df.loc[d].std(axis=1).replace(0, np.nan), axis=0).mean(axis=0)
    return zu - zd

print("=== STAGE + AGE + SEX MULTIVARIABLE COX OS ACROSS VISCERAL ADENOCARCINOMAS (ZERO STAGE CONFOUNDING) ===")
meta_visc = []
for code in ["LIHC", "KIRC", "KIRP", "LUAD", "PAAD", "COAD", "READ", "STAD"]:
    fp = os.path.join(TCGA_DIR, f"TCGA.{code}.HiSeqV2.gz")
    erows = {}
    with gzip.open(fp, "rt", errors="ignore") as f:
        samps = f.readline().strip().split("\t")[1:]
        for l in f:
            tab = l.find("\t")
            g = l[:tab]
            if g in NEED: erows[g] = np.fromstring(l[tab+1:], sep="\t", dtype=np.float64)
    ed = pd.DataFrame.from_dict(erows, orient="index", columns=samps)
    tum_s = [s for s in samps if s.endswith("-01")]
    sub = surv.loc[surv.index.intersection(tum_s)].drop_duplicates(subset=["_PATIENT"]).copy()
    sub["Attr4"] = zscore_sig(ed[sub.index], u4_up, u4_dn)
    sub["age"] = pd.to_numeric(sub["age_at_initial_pathologic_diagnosis"], errors="coerce")
    sub["male"] = (sub["gender"].str.upper() == "MALE").astype(float)
    d = sub.dropna(subset=["OS.time", "OS", "Attr4", "age", "stage_num"]).copy()
    d = d[d["OS.time"] > 0]
    xz = (d["Attr4"] - d["Attr4"].mean()) / d["Attr4"].std()
    X = np.column_stack([xz.values, d["age"].values, d["male"].values, d["stage_num"].values])
    fit = PHReg(d["OS.time"].values, X, status=d["OS"].values).fit()
    b, se, p = float(fit.params[0]), float(fit.bse[0]), float(fit.pvalues[0])
    hr = np.exp(b)
    print(f"  {code:5s} (n={len(d):3d}, deaths={int(d['OS'].sum()):3d}) | Stage+Age+Sex Adj OS HR={hr:.3f} (95% CI [{np.exp(b-1.96*se):.2f}, {np.exp(b+1.96*se):.2f}], p={p:.2e}) | Stage p={fit.pvalues[3]:.2e}")
    meta_visc.append({"cancer": code, "n": len(d), "deaths": int(d["OS"].sum()), "logHR": b, "se": se, "HR": hr, "p": p})

mdf = pd.DataFrame(meta_visc)
# DerSimonian-Laird random-effects meta-analysis across all 8 visceral carcinomas!
w_fe = 1.0 / (mdf["se"] ** 2)
b_fe = np.sum(w_fe * mdf["logHR"]) / np.sum(w_fe)
Q = np.sum(w_fe * (mdf["logHR"] - b_fe) ** 2)
df_q = len(mdf) - 1
C = np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe)
tau2 = max(0.0, (Q - df_q) / C)
I2 = max(0.0, 100.0 * (Q - df_q) / max(Q, 1e-12))
w_re = 1.0 / (mdf["se"] ** 2 + tau2)
b_re = np.sum(w_re * mdf["logHR"]) / np.sum(w_re)
se_re = np.sqrt(1.0 / np.sum(w_re))
p_re = 2.0 * stats.norm.sf(abs(b_re / se_re))
print(f"\n  RANDOM-EFFECTS META-ANALYSIS (ALL 8 VISCERAL ADENOCARCINOMAS, N={mdf['n'].sum():,}, Stage+Age+Sex Adjusted):")
print(f"    Pooled Adj OS HR = {np.exp(b_re):.3f} (95% CI [{np.exp(b_re-1.96*se_re):.3f}, {np.exp(b_re+1.96*se_re):.3f}], p={p_re:.2e} | I2={I2:.1f}%)")
mdf.to_csv(os.path.join(OUT_TCGA, "tcga_8visceral_stage_adjusted_cox_meta.csv"), index=False)
