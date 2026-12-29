import os, io, gzip, tarfile
import numpy as np
import pandas as pd
from scipy import stats

TAR_PATH = r"./data_raw\nature_expansion_s7_10\crown_jewels\GSE134520_RAW.tar"
BASE = r".\results"
OUT = os.path.join(BASE, "stage9c_gastric_and_swisnf")

# Strictly disjoint canonical gastric mucosal lineage markers (ZERO 4-organ attractor overlap!)
EPI_M = {"EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "TFF1", "TFF2", "MUC5AC", "MUC6", "PGC", "LIPF", "GIF", "TFF3", "MUC2", "FABP1", "APOA1"}
FIB_M = {"COL1A1", "COL1A2", "DCN", "LUM", "PDGFRA", "POSTN"}
IMM_M = {"PTPRC", "CD3D", "CD3E", "CD79A", "MS4A1", "CD68", "C1QA", "LYZ", "TPSAB1"}
EC_M = {"PECAM1", "VWF", "CDH5", "PLVAP"}

pb_counts = {}
qc_rows = []
with tarfile.open(TAR_PATH, "r") as tf:
    members = sorted([m for m in tf.getmembers() if m.name.endswith(".txt.gz")], key=lambda m: m.name)
    for mem in members:
        sname = mem.name.split("_processed_")[-1].replace(".txt.gz", "")
        stage = "NAG" if sname.startswith("NAG") else ("CAG" if sname.startswith("CAG") else ("IMW" if sname.startswith("IMW") else ("IMS" if sname.startswith("IMS") else "EGC")))
        raw = gzip.decompress(tf.extractfile(mem).read()).decode("utf-8", errors="ignore")
        df = pd.read_csv(io.StringIO(raw), sep="\t", index_col=0)
        # Ensure genes x cells (rows > cols typically, check if EPCAM in index)
        if "EPCAM" not in df.index and "EPCAM" in df.columns:
            df = df.T
        mat = df.values.astype(np.float64)
        genes = df.index.astype(str).tolist()
        # Check if counts or log-normalized (if max < 25, expm1!)
        is_log = (np.nanmax(mat) < 25.0)
        if is_log:
            mat = np.expm1(np.maximum(mat, 0.0))
        tot = mat.sum(axis=0)
        keep = tot > 0
        mat = mat[:, keep]; tot = tot[keep]
        n_qc = mat.shape[1]

        def sc_set(gs):
            idx = [i for i, g in enumerate(genes) if g in gs]
            if not idx: return np.zeros(n_qc)
            return mat[idx, :].sum(axis=0) / np.maximum(tot, 1.0) * 1e4

        s_epi, s_fib, s_imm, s_ec = sc_set(EPI_M), sc_set(FIB_M), sc_set(IMM_M), sc_set(EC_M)
        m_epi = (s_epi >= 40.0) & (s_epi > 2.0 * np.maximum.reduce([s_fib, s_imm, s_ec]))
        m_fib = (s_fib >= 30.0) & (s_fib > 2.0 * np.maximum.reduce([s_epi, s_imm, s_ec]))
        m_imm = (s_imm >= 30.0) & (s_imm > 2.0 * np.maximum.reduce([s_epi, s_fib, s_ec]))
        # Inside gastric epithelium, also separate Healthy Foveolar/Chief (MUC5AC/PGC/LIPF) vs Metaplastic/Injured (TFF3/MUC2/FABP1) & keep unbiased All_Epi!
        for lbl, msk in [("All_GastricEpi", m_epi), ("Fibroblast", m_fib), ("Immune", m_imm)]:
            if msk.sum() > 0:
                pb_counts[f"{sname}__{lbl}"] = pd.Series(mat[:, msk].sum(axis=1), index=genes).groupby(level=0).sum()
        qcr = {"sample": sname, "stage": stage, "is_log": is_log, "n_qc": n_qc, "n_Epi": int(m_epi.sum()), "n_Fib": int(m_fib.sum()), "n_Imm": int(m_imm.sum())}
        qc_rows.append(qcr)
        print(f"  {sname:8s} ({stage:3s}, log={str(is_log):5s}): QC={n_qc:4d} | Epi={qcr['n_Epi']:4d} Fib={qcr['n_Fib']:3d} Imm={qcr['n_Imm']:4d}", flush=True)

qdf = pd.DataFrame(qc_rows)
qdf.to_csv(os.path.join(OUT, "gastric_gse134520_qc.csv"), index=False)
pb = pd.DataFrame(pb_counts).fillna(0.0)
cpm = pb.div(np.maximum(pb.sum(axis=0), 1.0), axis=1) * 1e6
lcpm = np.log2(cpm + 1.0)

# CASSIA purity check
chk = [g for g in ["EPCAM", "KRT8", "MUC5AC", "TFF3", "COL1A1", "PTPRC", "SOX4", "ITGB6", "ITGAV", "LAMC2", "KRT7", "ANXA1", "ANXA2", "MMP7", "PMEPA1", "TNFRSF12A", "GDF15", "SELENBP1"] if g in cpm.index]
print("\n=== 5TH VISCERAL EPITHELIAL ORGAN (GASTRIC NAG -> CAG -> IM -> EGC) CASSIA PURITY CHECK (MEAN CPM) ===")
pm = {}
for st in ["NAG", "CAG", "IMW", "IMS", "EGC"]:
    cols = [f"{r['sample']}__All_GastricEpi" for _, r in qdf[(qdf["stage"] == st) & (qdf["n_Epi"] >= 50)].iterrows() if f"{r['sample']}__All_GastricEpi" in cpm.columns]
    if cols: pm[f"{st}_Epi(n={len(cols)})"] = cpm.loc[chk, cols].mean(axis=1)
print(pd.DataFrame(pm).round(1).to_string())

# Donor-level LFC: Metaplasia (IMS+IMW+CAG) vs Non-Atrophic Control (NAG), and Severe IM (IMS) vs NAG, and EGC vs NAG!
nag_c = [f"{r['sample']}__All_GastricEpi" for _, r in qdf[(qdf["stage"] == "NAG") & (qdf["n_Epi"] >= 50)].iterrows()]
cag_c = [f"{r['sample']}__All_GastricEpi" for _, r in qdf[(qdf["stage"] == "CAG") & (qdf["n_Epi"] >= 50)].iterrows()]
im_c = [f"{r['sample']}__All_GastricEpi" for _, r in qdf[(qdf["stage"].isin(["IMW", "IMS"])) & (qdf["n_Epi"] >= 50)].iterrows()]
ims_c = [f"{r['sample']}__All_GastricEpi" for _, r in qdf[(qdf["stage"] == "IMS") & (qdf["n_Epi"] >= 50)].iterrows()]
egc_c = [f"{r['sample']}__All_GastricEpi" for _, r in qdf[(qdf["stage"] == "EGC") & (qdf["n_Epi"] >= 50)].iterrows()]

lfc_df = pd.DataFrame({
    "Gastric_CAG_vs_NAG": lcpm[cag_c].mean(axis=1) - lcpm[nag_c].mean(axis=1),
    "Gastric_IM_vs_NAG": lcpm[im_c].mean(axis=1) - lcpm[nag_c].mean(axis=1),
    "Gastric_IMS_vs_NAG": lcpm[ims_c].mean(axis=1) - lcpm[nag_c].mean(axis=1),
    "Gastric_EGC_vs_NAG": (lcpm[egc_c].mean(axis=1) - lcpm[nag_c].mean(axis=1)) if egc_c else np.nan,
})
lfc_df.to_csv(os.path.join(OUT, "gastric_gse134520_epi_lfcs.csv"))

u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index
print("\n=== 5TH VISCERAL EPITHELIAL ORGAN (STOMACH) OUT-OF-SAMPLE VALIDATION OF 4-ORGAN ATTRACTOR ===")
for col in ["Gastric_CAG_vs_NAG", "Gastric_IM_vs_NAG", "Gastric_IMS_vs_NAG", "Gastric_EGC_vs_NAG"]:
    if lfc_df[col].isna().all(): continue
    iu, ou = lfc_df.index.intersection(u4_up), lfc_df.index.difference(u4_up)
    idn, odn = lfc_df.index.intersection(u4_dn), lfc_df.index.difference(u4_dn)
    pu = stats.mannwhitneyu(lfc_df.loc[iu, col], lfc_df.loc[ou, col]).pvalue
    pdn = stats.mannwhitneyu(lfc_df.loc[idn, col], lfc_df.loc[odn, col]).pvalue
    print(f"  {col:22s} | 4-Org UP(n={len(iu):2d}): med={lfc_df.loc[iu, col].median():+.3f} (>0:{(lfc_df.loc[iu, col]>0).mean()*100:4.1f}%, MW p={pu:.2e}) | DN(n={len(idn):2d}): med={lfc_df.loc[idn, col].median():+.3f} (<0:{(lfc_df.loc[idn, col]<0).mean()*100:4.1f}%, p={pdn:.2e})")
