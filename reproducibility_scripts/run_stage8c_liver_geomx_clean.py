import os, gzip
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

D_SP = r"./data_raw\nature_expansion_s7_10\spatial_ext"
BASE = r".\results"
OUT = os.path.join(BASE, "stage8_spatial_multiorgan")

u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
u4_up = [g for g in u4_up if g not in ECM_BAN]
u4_dn = [g for g in u4_dn if g not in ECM_BAN]
SEC10 = ["GDF15", "MMP7", "TNFRSF12A", "LAMC2", "IL32", "ICAM1", "ANXA1", "ANXA2", "ITGB6", "ITGAV"]

# 1. GSE287826 Multi-Core Human Liver Spatial CK8/18+ Hepatocyte GeoMx TMA (fix TMA_MASH -> TMA_NASH key!)
xl = os.path.join(D_SP, "GSE287826_Liver_WTA.xlsx")
q3 = pd.read_excel(xl, sheet_name="Q3 Norm").set_index("TargetName")
sp_df = pd.read_excel(xl, sheet_name="SegmentProperties")
geno, desc = [], []
with gzip.open(os.path.join(D_SP, "GSE287826_series_matrix.txt.gz"), "rt", errors="ignore") as f:
    for l in f:
        if l.startswith("!Sample_description"):
            vals = [x.strip('"') for x in l.strip().split("\t")[1:]]
            if any("Library name:" in v for v in vals): desc = vals
        elif l.startswith("!Sample_characteristics_ch1"):
            vals = [x.strip('"') for x in l.strip().split("\t")[1:]]
            if any("genotype:" in v for v in vals): geno = vals

roi_map = {}
for d, g in zip(desc, geno):
    if "TMA_MASH" in d or "TMA_NASH" in d:
        key = d.replace("Library name: ", "").replace("TMA_MASH", "TMA_NASH").strip()
        roi_map[key] = g.replace("genotype: ", "").strip()

cols_m = [c for c in q3.columns if roi_map.get(c) == "MASH"]
cols_h = [c for c in q3.columns if roi_map.get(c) == "Healthy"]
q3_log = np.log2(q3 + 1.0)
def zsig(df, ug, dg=None):
    u = [g for g in ug if g in df.index]
    sc = df.loc[u].sub(df.loc[u].mean(axis=1), axis=0).div(df.loc[u].std(axis=1).replace(0, np.nan), axis=0).mean(axis=0)
    if dg:
        d = [g for g in dg if g in df.index]
        if d: sc = sc - df.loc[d].sub(df.loc[d].mean(axis=1), axis=0).div(df.loc[d].std(axis=1).replace(0, np.nan), axis=0).mean(axis=0)
    return sc

sc_att = zsig(q3_log[cols_m + cols_h], u4_up, u4_dn)
sc_sec = zsig(q3_log[cols_m + cols_h], SEC10)
y = [1]*len(cols_m) + [0]*len(cols_h)
print(f"=== 1. GSE287826 HUMAN LIVER SPATIAL CK8/18+ HEPATOCYTE TMA (MASH n={len(cols_m)} vs Healthy n={len(cols_h)} CORES) ===")
print(f"  Attr4 (UP-DN) : MASH med={sc_att[cols_m].median():+.3f} vs Healthy {sc_att[cols_h].median():+.3f} | AUROC={roc_auc_score(y, sc_att):.4f} (MW p={stats.mannwhitneyu(sc_att[cols_m], sc_att[cols_h]).pvalue:.2e})")
print(f"  Sec10         : MASH med={sc_sec[cols_m].median():+.3f} vs Healthy {sc_sec[cols_h].median():+.3f} | AUROC={roc_auc_score(y, sc_sec):.4f} (MW p={stats.mannwhitneyu(sc_sec[cols_m], sc_sec[cols_h]).pvalue:.2e})")
lfc = q3_log[cols_m].mean(axis=1) - q3_log[cols_h].mean(axis=1)
iu, ou = lfc.index.intersection(u4_up), lfc.index.difference(u4_up)
idn, odn = lfc.index.intersection(u4_dn), lfc.index.difference(u4_dn)
print(f"  Gene-level CK8/18+ Hep LFC: 4-Org UP(n={len(iu)}) med={lfc.loc[iu].median():+.3f} ({(lfc.loc[iu]>0).mean()*100:.1f}%>0, MW p={stats.mannwhitneyu(lfc.loc[iu], lfc.loc[ou]).pvalue:.2e}) | DN(n={len(idn)}) med={lfc.loc[idn].median():+.3f} (p={stats.mannwhitneyu(lfc.loc[idn], lfc.loc[odn]).pvalue:.2e})")
pd.DataFrame({"group": ["MASH"]*len(cols_m) + ["Healthy"]*len(cols_h), "Attr4": sc_att.values, "Sec10": sc_sec.values}, index=cols_m + cols_h).to_csv(os.path.join(OUT, "liver_gse287826_geomx_ck8_18_cores.csv"))

# 2. Check GSE285246 exact sample characteristics (why JKPF3 differed from JKPF1/2!)
print("\n=== 2. GSE285246 LUNG IPF SPATIAL EXACT METADATA AUDIT ===")
for fn in ["GSE285246-GPL20795_series_matrix.txt.gz", "GSE285246-GPL28038_series_matrix.txt.gz"]:
    with gzip.open(os.path.join(D_SP, fn), "rt", errors="ignore") as f:
        print(f"  --- {fn} ---")
        for l in f:
            if l.startswith(("!Sample_title", "!Sample_source_name_ch1", "!Sample_characteristics_ch1")):
                print("   ", l[:155].strip())
