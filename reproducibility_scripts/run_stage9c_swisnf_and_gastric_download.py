import os, io, gzip, tarfile, time, urllib.request
import numpy as np
import pandas as pd
from scipy import stats

D = r"./data_raw\nature_expansion_s7_10\crown_jewels"
os.makedirs(D, exist_ok=True)
BASE = r".\results"
OUT = os.path.join(BASE, "stage9c_gastric_and_swisnf")
os.makedirs(OUT, exist_ok=True)

def dl(url, fn):
    out = os.path.join(D, fn)
    if os.path.exists(out) and os.path.getsize(out) > 1000:
        return out
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(out + ".tmp", "wb") as f:
        while True:
            b = r.read(1024 * 1024)
            if not b: break
            f.write(b)
    os.replace(out + ".tmp", out)
    print(f"DONE {fn}: {os.path.getsize(out)/1e6:.2f} MB in {time.time()-t0:.1f}s", flush=True)
    return out

# 1. List all 14 supplementary files of GSE250346 (Human Lung IPF Xenium n=45)
u250 = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250346&targ=self&form=text&view=brief"
txt250 = urllib.request.urlopen(u250, timeout=20).read().decode("utf-8", errors="ignore")
print("=== GSE250346 (LUNG IPF XENIUM n=45) ALL 14 SUPPLEMENTARY FILES ===", flush=True)
for l in txt250.splitlines():
    if l.startswith("!Series_supplementary_file"):
        su = l.split(" = ", 1)[1].strip()
        hu = "https://" + su[6:] if su.startswith("ftp://") else su
        try:
            sz = int(urllib.request.urlopen(urllib.request.Request(hu, method="HEAD", headers={"User-Agent": "Mozilla/5.0"}), timeout=10).headers.get("Content-Length", 0)) / 1e6
        except Exception:
            sz = -1
        print(f"  {su.split('/')[-1]:55s} ({sz:7.1f} MB)", flush=True)

# 2. Download & analyze GSE301318 (2026-11: Human Epithelial RPE1 SWI/SNF CRISPR KO: SMARCA4, ARID1A, ARID2/SMARCD2!)
f_smarca4 = dl("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE301nnn/GSE301318/suppl/GSE301318_RPE1_SMARCA4_KOs_normalised_reads.csv.gz", "GSE301318_SMARCA4_KO.csv.gz")
f_arid1a = dl("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE301nnn/GSE301318/suppl/GSE301318_RPE1_ARID1A_KOs_normalised_reads.csv.gz", "GSE301318_ARID1A_KO.csv.gz")
f_arid2 = dl("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE301nnn/GSE301318/suppl/GSE301318_RPE1_ARID2_SMARCD2_KOs_normalised_reads.csv.gz", "GSE301318_ARID2_SMARCD2_KO.csv.gz")

u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()

# Build ENSG -> Symbol map
feat_gz = r"./data_raw\stage5_expansion\liver_psc_snrna\GSM7883929_PBC001_SN_3pr_features.tsv.gz"
ensg_map = {}
with gzip.open(feat_gz, "rt", errors="ignore") as f:
    for l in f:
        p = l.strip().split("\t")
        if len(p) >= 2: ensg_map[p[0].split(".")[0]] = p[1]

print("\n=== STAGE 7D: REAL HUMAN EPITHELIAL SWI/SNF (BAF) CRISPR KNOCKOUT (GSE301318, 2026-11) ===", flush=True)
for lbl, fp in [("SMARCA4_KO", f_smarca4), ("ARID1A_KO", f_arid1a), ("ARID2_SMARCD2_KO", f_arid2)]:
    df = pd.read_csv(fp)
    print(f"  [{lbl}] cols={list(df.columns)}", flush=True)
    id_col = df.columns[0]
    if str(df[id_col].iloc[0]).startswith("ENSG"):
        df["sym"] = df[id_col].astype(str).str.split(".").str[0].map(ensg_map)
        df = df.dropna(subset=["sym"]).set_index("sym")
    else:
        df = df.set_index(id_col)
    num = df.select_dtypes(include=[np.number]).groupby(level=0).mean()
    lnum = np.log2(np.maximum(num, 0) + 1.0)
    wt_c = [c for c in lnum.columns if any(k in c.upper() for k in ["WT", "CTRL", "PARENTAL", "NTC"])]
    ko_c = [c for c in lnum.columns if c not in wt_c]
    # Split KO arms by gene prefix if multiple
    if wt_c and ko_c:
        arms = sorted(set(c.split("_")[0] for c in ko_c))
        for arm in arms:
            ac = [c for c in ko_c if c.startswith(arm)]
            lfc = lnum[ac].mean(axis=1) - lnum[wt_c].mean(axis=1)
            iu, ou = lfc.index.intersection(u4_up), lfc.index.difference(u4_up)
            idn, odn = lfc.index.intersection(u4_dn), lfc.index.difference(u4_dn)
            pu = stats.mannwhitneyu(lfc.loc[iu], lfc.loc[ou]).pvalue
            pdn = stats.mannwhitneyu(lfc.loc[idn], lfc.loc[odn]).pvalue if len(idn) >= 5 else np.nan
            print(f"    {lbl:16s} [{arm:12s} n={len(ac)} vs WT n={len(wt_c)}] | 4-Org UP(n={len(iu)}): med={lfc.loc[iu].median():+.3f} (<0:{(lfc.loc[iu]<0).mean()*100:4.1f}%, MW p={pu:.2e}) | DN(n={len(idn)}): med={lfc.loc[idn].median():+.3f} (p={pdn:.2e})", flush=True)

# 3. Download GSE134520 (5th Visceral Epithelial Organ: Human Gastric Chronic Gastritis & Intestinal Metaplasia, n=13, 87.5 MB!)
f_gas = dl("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE134nnn/GSE134520/suppl/GSE134520_RAW.tar", "GSE134520_RAW.tar")
dl("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE134nnn/GSE134520/matrix/GSE134520_series_matrix.txt.gz", "GSE134520_series_matrix.txt.gz")
with tarfile.open(f_gas) as tf:
    ns = tf.getnames()
    print(f"\n=== GSE134520 (5TH VISCERAL ORGAN GASTRIC IM) RAW.tar n={len(ns)} ===", flush=True)
    for n in ns[:10]: print(" ", n, flush=True)
