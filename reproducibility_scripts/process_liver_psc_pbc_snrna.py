import os, io, re, glob, gzip, zipfile, time
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import stats

PSC_DIR = r"./data_raw\stage5_expansion\liver_psc_snrna"
BASE = r".\results"
OUT_DIR = os.path.join(BASE, "liver_psc_pbc_gse247128")
os.makedirs(OUT_DIR, exist_ok=True)

# Strictly disjoint canonical lineage markers (ZERO pan-organ attractor genes!)
HEP_M = {"ALB", "APOB", "CPS1", "CYP3A4", "CYP2E1", "ASGR1", "SERPINA1", "HNF4A", "PCK1", "HP", "FGA", "FGB", "TTR"}
CHOL_M = {"EPCAM", "KRT19", "CFTR", "BICC1", "DCDC2", "PKHD1"}
FIB_M = {"COL1A1", "COL1A2", "DCN", "PDGFRB", "PDGFRA", "LHX2", "RELN", "COLEC11", "LUM"}
EC_M = {"PECAM1", "STAB2", "LYVE1", "KDR", "FLT1", "CDH5", "VWF", "PTPRB"}
MAC_M = {"CD163", "MARCO", "VSIG4", "C1QA", "C1QB", "PTPRC", "CD3D", "MS4A1", "SKAP1"}

def process_10x(sid, cond, feat_bytes, mtx_bytes):
    t0 = time.time()
    feats = [l.split("\t")[1].strip() if "\t" in l else l.strip() for l in feat_bytes.decode("utf-8").splitlines()]
    mat = sio.mmread(io.BytesIO(mtx_bytes)).tocsc()  # genes x barcodes
    tot = np.asarray(mat.sum(axis=0)).ravel().astype(np.float64)
    # Fast empty droplet pre-filter before n_genes check
    keep1 = tot >= 1000
    mat = mat[:, keep1]
    tot = tot[keep1]
    n_genes = np.diff(mat.indptr)
    mt_idx = [i for i, g in enumerate(feats) if g.startswith("MT-")]
    mt_sum = np.asarray(mat[mt_idx, :].sum(axis=0)).ravel() if mt_idx else np.zeros(len(tot))
    mt_pct = 100.0 * mt_sum / np.maximum(tot, 1.0)
    keep2 = (n_genes >= 500) & (tot <= 80000) & (mt_pct < 10.0)
    mat = mat[:, keep2]
    tot = tot[keep2]
    n_qc = mat.shape[1]

    def score_set(gset):
        idx = [i for i, g in enumerate(feats) if g in gset]
        if not idx: return np.zeros(n_qc)
        return np.asarray(mat[idx, :].sum(axis=0)).ravel() / np.maximum(tot, 1.0) * 1e4

    s_hep, s_chol, s_fib, s_ec, s_mac = score_set(HEP_M), score_set(CHOL_M), score_set(FIB_M), score_set(EC_M), score_set(MAC_M)
    # Strict positive + negative CASSIA gating: Pure Hepatocyte excludes Cholangiocyte/Fib/EC/Mac doublets!
    m_hep = (s_hep >= 40.0) & (s_hep > 2.0 * np.maximum.reduce([s_chol, s_fib, s_ec, s_mac])) & (s_chol < 30.0)
    m_chol = (s_chol >= 30.0) & (s_chol > 1.5 * np.maximum.reduce([s_hep, s_fib, s_ec, s_mac]))
    m_fib = (s_fib >= 25.0) & (s_fib > 1.5 * np.maximum.reduce([s_hep, s_chol, s_ec, s_mac]))
    m_mac = (s_mac >= 25.0) & (s_mac > 1.5 * np.maximum.reduce([s_hep, s_chol, s_fib, s_ec]))

    pb = {}
    for lbl, mask in [("Hepatocyte", m_hep), ("Cholangiocyte", m_chol), ("HSC_Fib", m_fib), ("Immune_Mac", m_mac)]:
        if mask.sum() > 0:
            v = np.asarray(mat[:, mask].sum(axis=1)).ravel().astype(np.float64)
            s = pd.Series(v, index=feats).groupby(level=0).sum()
            pb[f"{sid}__{lbl}"] = s
    qc = {
        "donor": sid, "condition": cond, "n_qc": n_qc,
        "n_Hep": int(m_hep.sum()), "n_Chol": int(m_chol.sum()),
        "n_Fib": int(m_fib.sum()), "n_Mac": int(m_mac.sum()),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  {sid:8s} ({cond:7s}): QC={n_qc:5d} | Hep={qc['n_Hep']:4d} Chol={qc['n_Chol']:4d} Fib={qc['n_Fib']:4d} Mac={qc['n_Mac']:4d} ({qc['elapsed_s']}s)", flush=True)
    return qc, pb

all_pb = {}
qc_rows = []

# 1. GSE247128 PSC & PBC SN_3pr donors
for mp in sorted(glob.glob(os.path.join(PSC_DIR, "*_SN_3pr_matrix.mtx.gz"))):
    pref = mp.replace("_matrix.mtx.gz", "")
    m = re.search(r"_(PSC\d+|PBC\d+)_SN_3pr", os.path.basename(mp))
    sid = m.group(1)
    cond = "PSC" if sid.startswith("PSC") else "PBC"
    with gzip.open(pref + "_features.tsv.gz", "rb") as ff, gzip.open(mp, "rb") as fm:
        qc, pb = process_10x(sid, cond, ff.read(), fm.read())
    qc_rows.append(qc); all_pb.update(pb)

# 2. GSE185477 Same-Lab Healthy TST snRNA donors
for zp in sorted(glob.glob(os.path.join(PSC_DIR, "*_TST_raw_counts.zip"))):
    if os.path.getsize(zp) < 1_000_000: continue
    sid = re.search(r"_(C\d+)_TST", os.path.basename(zp)).group(1)
    with zipfile.ZipFile(zp) as z:
        f_name = [n for n in z.namelist() if n.endswith("features.tsv.gz")][0]
        m_name = [n for n in z.namelist() if n.endswith("matrix.mtx.gz")][0]
        qc, pb = process_10x(sid, "Healthy", gzip.decompress(z.read(f_name)), gzip.decompress(z.read(m_name)))
    qc_rows.append(qc); all_pb.update(pb)

qdf = pd.DataFrame(qc_rows).sort_values(["condition", "donor"])
qdf.to_csv(os.path.join(OUT_DIR, "liver_psc_pbc_donor_qc.csv"), index=False)
pb_df = pd.DataFrame(all_pb).fillna(0.0)
pb_df.to_parquet(os.path.join(OUT_DIR, "liver_psc_pbc_pb_counts.parquet"))

cpm = pb_df.div(np.maximum(pb_df.sum(axis=0), 1.0), axis=1) * 1e6
lcpm = np.log2(cpm + 1.0)

# CASSIA purity verification
chk = [g for g in ["ALB", "CYP3A4", "HNF4A", "KRT19", "CFTR", "KRT7", "SOX4", "ITGB6", "ITGAV", "LAMC2", "ANXA1", "ANXA2", "MMP7", "PMEPA1", "GDF15", "SELENBP1", "COL1A1", "CD163"] if g in cpm.index]
print("\n=== CASSIA PURITY CHECK (MEAN CPM) ===")
pm = {}
for cond in ["Healthy", "PSC", "PBC"]:
    cols = [f"{d}__Hepatocyte" for d in qdf[(qdf["condition"] == cond) & (qdf["n_Hep"] >= 100)]["donor"] if f"{d}__Hepatocyte" in cpm.columns]
    if cols: pm[f"{cond}_Hep(n={len(cols)})"] = cpm.loc[chk, cols].mean(axis=1)
for lin in ["Cholangiocyte", "HSC_Fib", "Immune_Mac"]:
    cols = [f"{d}__{lin}" for d in qdf[qdf["condition"] == "PSC"]["donor"] if f"{d}__{lin}" in cpm.columns]
    if cols: pm[f"PSC_{lin}"] = cpm.loc[chk, cols].mean(axis=1)
print(pd.DataFrame(pm).round(1).to_string())

# Donor-level LFC: PSC Pure Hepatocyte (n=7) vs Same-Lab Healthy Pure Hepatocyte (n=3 or 4)
h_cols = [f"{d}__Hepatocyte" for d in qdf[(qdf["condition"] == "Healthy") & (qdf["n_Hep"] >= 100)]["donor"] if f"{d}__Hepatocyte" in lcpm.columns]
psc_cols = [f"{d}__Hepatocyte" for d in qdf[(qdf["condition"] == "PSC") & (qdf["n_Hep"] >= 100)]["donor"] if f"{d}__Hepatocyte" in lcpm.columns]
pbc_cols = [f"{d}__Hepatocyte" for d in qdf[(qdf["condition"] == "PBC") & (qdf["n_Hep"] >= 100)]["donor"] if f"{d}__Hepatocyte" in lcpm.columns]
psc_fib = [f"{d}__HSC_Fib" for d in qdf[(qdf["condition"] == "PSC") & (qdf["n_Fib"] >= 50)]["donor"] if f"{d}__HSC_Fib" in lcpm.columns]
h_fib = [f"{d}__HSC_Fib" for d in qdf[(qdf["condition"] == "Healthy") & (qdf["n_Fib"] >= 50)]["donor"] if f"{d}__HSC_Fib" in lcpm.columns]

lfc_df = pd.DataFrame({
    "Liver_PSC_Hep": lcpm[psc_cols].mean(axis=1) - lcpm[h_cols].mean(axis=1),
    "Liver_PBC_Hep_desc": lcpm[pbc_cols].mean(axis=1) - lcpm[h_cols].mean(axis=1) if pbc_cols else np.nan,
    "Liver_PSC_Fib": lcpm[psc_fib].mean(axis=1) - lcpm[h_fib].mean(axis=1) if (psc_fib and h_fib) else np.nan,
})
lfc_df.to_csv(os.path.join(OUT_DIR, "liver_psc_pbc_lfcs.csv"))

# Cross-validate against Liver MASH Hep_C6, Liver ALD AC, Kidney aPT, Lung KRT17+, and the 80-gene 3-Organ Attractor!
mal = pd.read_csv(os.path.join(BASE, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
comb = mal.join(lfc_df, how="inner")
print(f"\n=== LIVER ETIOLOGY #3 (PSC n={len(psc_cols)} vs Healthy n={len(h_cols)} PURE HEPATOCYTES) CONVERGENCE ===")
for ref in ["Liver_HepC6", "Liver_ALD_AC", "Kidney_aPT", "Lung_KRT17pos", "Heart_FailCM"]:
    sub = comb[["Liver_PSC_Hep", ref]].dropna()
    r, p = stats.spearmanr(sub["Liver_PSC_Hep"], sub[ref])
    hi = sub[(sub["Liver_PSC_Hep"].abs() > 1.0) & (sub[ref].abs() > 1.0)]
    rh = stats.spearmanr(hi["Liver_PSC_Hep"], hi[ref]).statistic if len(hi) >= 15 else np.nan
    sm = (hi["Liver_PSC_Hep"] * hi[ref] > 0).mean() * 100 if len(hi) >= 15 else np.nan
    print(f"  PSC Pure Hep vs {ref:15s} | ALL (n={len(sub):5d}): rho={r:+.4f} (p={p:.1e}) | |LFC|>1 (n={len(hi):4d}): rho={rh:+.4f} same-sign={sm:5.1f}%")

core3 = mal[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos"]].dropna()
a_up = core3[(core3["Liver_HepC6"] > 1.0) & (core3["Kidney_aPT"] > 1.0) & (core3["Lung_KRT17pos"] > 0.2)].index
a_dn = core3[(core3["Liver_HepC6"] < -0.5) & (core3["Kidney_aPT"] < -0.5) & (core3["Lung_KRT17pos"] < -0.1)].index
for col in ["Liver_PSC_Hep", "Liver_PBC_Hep_desc", "Liver_PSC_Fib"]:
    if lfc_df[col].isna().all(): continue
    iu, ou = lfc_df.index.intersection(a_up), lfc_df.index.difference(a_up)
    idn, odn = lfc_df.index.intersection(a_dn), lfc_df.index.difference(a_dn)
    pu = stats.mannwhitneyu(lfc_df.loc[iu, col], lfc_df.loc[ou, col]).pvalue
    pdn = stats.mannwhitneyu(lfc_df.loc[idn, col], lfc_df.loc[odn, col]).pvalue
    print(f"  {col:20s} | 3-Org UP (n={len(iu)}): med={lfc_df.loc[iu, col].median():+.3f} ({(lfc_df.loc[iu, col]>0).mean()*100:4.1f}%>0, p={pu:.2e}) | DN (n={len(idn)}): med={lfc_df.loc[idn, col].median():+.3f} (p={pdn:.2e})")
