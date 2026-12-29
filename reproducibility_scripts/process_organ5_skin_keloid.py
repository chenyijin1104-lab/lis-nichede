import os, io, tarfile, gzip
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import stats

TAR_PATH = r"./data_raw\nature_expansion_s7_10\organ5_skin\GSE325137_RAW.tar"
BASE = r".\results"
OUT = os.path.join(BASE, "organ5_skin_gse325137")
os.makedirs(OUT, exist_ok=True)

# Strictly disjoint canonical human skin lineage markers (ZERO overlap with 4-organ attractor!)
KER_M = {"KRT5", "KRT14", "KRT1", "KRT10", "KRT15", "DSP", "DSG1", "DSC1", "DMKN", "KRTDAP", "SFN", "EPCAM"}
FIB_M = {"COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "PDGFRA", "FBLN1", "APOD", "CFD"}
EC_M = {"PECAM1", "VWF", "CDH5", "ACKR1", "CLDN5", "PLVAP"}
IMM_M = {"PTPRC", "CD3D", "CD3E", "CD68", "C1QA", "C1QB", "LYZ", "HLA-DRA", "TPSAB1"}

pb_counts = {}
qc_rows = []

with tarfile.open(TAR_PATH, "r") as outer:
    sc_members = sorted([m for m in outer.getmembers() if m.name.endswith("_scRNAseq.tar.gz")], key=lambda m: m.name)
    for mem in sc_members:
        sname = mem.name.split("_", 1)[1].replace("_scRNAseq.tar.gz", "")
        cond = "Healthy" if sname.startswith("Healthy") else ("Surrounding" if sname.startswith("Surrounding") else ("Keloid" if sname.startswith("Keloid") else "Regression"))
        inner_bytes = outer.extractfile(mem).read()
        with tarfile.open(fileobj=io.BytesIO(inner_bytes), mode="r:gz") as inner:
            in_names = inner.getnames()
            f_m = [n for n in in_names if "features.tsv" in n or "genes.tsv" in n][0]
            m_m = [n for n in in_names if "matrix.mtx" in n][0]
            fb = inner.extractfile(f_m).read()
            mb = inner.extractfile(m_m).read()
            if f_m.endswith(".gz"): fb = gzip.decompress(fb)
            if m_m.endswith(".gz"): mb = gzip.decompress(mb)
            feats = [l.split("\t")[1].strip() if "\t" in l else l.strip() for l in fb.decode("utf-8").splitlines()]
            mat = sio.mmread(io.BytesIO(mb)).tocsc()

        tot = np.asarray(mat.sum(axis=0)).ravel().astype(np.float64)
        keep1 = tot >= 800
        mat = mat[:, keep1]; tot = tot[keep1]
        ng = np.diff(mat.indptr)
        mt_idx = [i for i, g in enumerate(feats) if g.startswith("MT-")]
        mt_pct = 100.0 * (np.asarray(mat[mt_idx, :].sum(axis=0)).ravel() if mt_idx else 0.0) / np.maximum(tot, 1.0)
        keep2 = (ng >= 400) & (tot <= 80000) & (mt_pct < 15.0)
        mat = mat[:, keep2]; tot = tot[keep2]
        n_qc = mat.shape[1]

        def sc_set(gs):
            idx = [i for i, g in enumerate(feats) if g in gs]
            if not idx: return np.zeros(n_qc)
            return np.asarray(mat[idx, :].sum(axis=0)).ravel() / np.maximum(tot, 1.0) * 1e4

        s_ker, s_fib, s_ec, s_imm = sc_set(KER_M), sc_set(FIB_M), sc_set(EC_M), sc_set(IMM_M)
        m_ker = (s_ker >= 40.0) & (s_ker > 2.0 * np.maximum.reduce([s_fib, s_ec, s_imm]))
        m_fib = (s_fib >= 40.0) & (s_fib > 2.0 * np.maximum.reduce([s_ker, s_ec, s_imm]))
        m_imm = (s_imm >= 30.0) & (s_imm > 2.0 * np.maximum.reduce([s_ker, s_fib, s_ec]))

        for lbl, msk in [("Keratinocyte", m_ker), ("Fibroblast", m_fib), ("Immune", m_imm)]:
            if msk.sum() > 0:
                v = np.asarray(mat[:, msk].sum(axis=1)).ravel().astype(np.float64)
                pb_counts[f"{sname}__{lbl}"] = pd.Series(v, index=feats).groupby(level=0).sum()

        qcr = {"sample": sname, "cond": cond, "n_qc": n_qc, "n_Ker": int(m_ker.sum()), "n_Fib": int(m_fib.sum()), "n_Imm": int(m_imm.sum())}
        qc_rows.append(qcr)
        print(f"  {sname:18s} ({cond:11s}): QC={n_qc:5d} | Ker={qcr['n_Ker']:4d} Fib={qcr['n_Fib']:4d} Imm={qcr['n_Imm']:4d}", flush=True)

qdf = pd.DataFrame(qc_rows)
qdf.to_csv(os.path.join(OUT, "skin_keloid_qc.csv"), index=False)
pb = pd.DataFrame(pb_counts).fillna(0.0)
pb.to_parquet(os.path.join(OUT, "skin_keloid_pb_counts.parquet"))
cpm = pb.div(np.maximum(pb.sum(axis=0), 1.0), axis=1) * 1e6
lcpm = np.log2(cpm + 1.0)

# CASSIA purity verification
chk = [g for g in ["KRT5", "KRT14", "KRT10", "COL1A1", "DCN", "PTPRC", "SOX4", "ITGB6", "ITGAV", "LAMC2", "KRT7", "ANXA1", "ANXA2", "MMP7", "PMEPA1", "TNFRSF12A", "GDF15", "SELENBP1"] if g in cpm.index]
print("\n=== 5TH EPITHELIAL ORGAN (ECTODERM SKIN KELOID) CASSIA PURITY CHECK (MEAN CPM) ===")
pm = {}
for cond in ["Healthy", "Surrounding", "Keloid", "Regression"]:
    cols = [f"{r['sample']}__Keratinocyte" for _, r in qdf[(qdf["cond"] == cond) & (qdf["n_Ker"] >= 50)].iterrows() if f"{r['sample']}__Keratinocyte" in cpm.columns]
    if cols: pm[f"{cond}_Ker(n={len(cols)})"] = cpm.loc[chk, cols].mean(axis=1)
pm["Keloid_Fib"] = cpm.loc[chk, [c for c in cpm.columns if c.startswith("Keloid") and c.endswith("__Fibroblast")]].mean(axis=1)
print(pd.DataFrame(pm).round(1).to_string())

# Compute Keloid vs Normal/Healthy+Surrounding Keratinocyte LFC & Regression vs Keloid LFC!
k_cols = [f"{r['sample']}__Keratinocyte" for _, r in qdf[(qdf["cond"] == "Keloid") & (qdf["n_Ker"] >= 50)].iterrows()]
h_cols = [f"{r['sample']}__Keratinocyte" for _, r in qdf[(qdf["cond"].isin(["Healthy", "Surrounding"])) & (qdf["n_Ker"] >= 50)].iterrows()]
h_only = [f"{r['sample']}__Keratinocyte" for _, r in qdf[(qdf["cond"] == "Healthy") & (qdf["n_Ker"] >= 50)].iterrows()]
r_cols = [f"{r['sample']}__Keratinocyte" for _, r in qdf[(qdf["cond"] == "Regression") & (qdf["n_Ker"] >= 50)].iterrows()]
kf_cols = [f"{r['sample']}__Fibroblast" for _, r in qdf[(qdf["cond"] == "Keloid") & (qdf["n_Fib"] >= 50)].iterrows()]
hf_cols = [f"{r['sample']}__Fibroblast" for _, r in qdf[(qdf["cond"].isin(["Healthy", "Surrounding"])) & (qdf["n_Fib"] >= 50)].iterrows()]

lfc_df = pd.DataFrame({
    "Skin_Keloid_vs_Ctrl_Ker": lcpm[k_cols].mean(axis=1) - lcpm[h_cols].mean(axis=1),
    "Skin_Keloid_vs_HealthyOnly_Ker": lcpm[k_cols].mean(axis=1) - lcpm[h_only].mean(axis=1),
    "Skin_Regress_vs_Keloid_Ker": (lcpm[r_cols].mean(axis=1) - lcpm[k_cols].mean(axis=1)) if r_cols else np.nan,
    "Skin_Keloid_vs_Ctrl_Fib": lcpm[kf_cols].mean(axis=1) - lcpm[hf_cols].mean(axis=1),
})
lfc_df.to_csv(os.path.join(OUT, "skin_keloid_lfcs.csv"))

# Validate 4-Organ Epithelial Attractor in 5th Organ (ECTODERM SKIN!)
u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index
print("\n=== 5TH EPITHELIAL ORGAN (ECTODERM SKIN KELOID) OUT-OF-SAMPLE VALIDATION OF 4-ORGAN ATTRACTOR ===")
for col in ["Skin_Keloid_vs_Ctrl_Ker", "Skin_Keloid_vs_HealthyOnly_Ker", "Skin_Regress_vs_Keloid_Ker", "Skin_Keloid_vs_Ctrl_Fib"]:
    if lfc_df[col].isna().all(): continue
    iu, ou = lfc_df.index.intersection(u4_up), lfc_df.index.difference(u4_up)
    idn, odn = lfc_df.index.intersection(u4_dn), lfc_df.index.difference(u4_dn)
    pu = stats.mannwhitneyu(lfc_df.loc[iu, col], lfc_df.loc[ou, col]).pvalue
    pdn = stats.mannwhitneyu(lfc_df.loc[idn, col], lfc_df.loc[odn, col]).pvalue
    print(f"  {col:32s} | 4-Org UP(n={len(iu)}): med={lfc_df.loc[iu, col].median():+.3f} (>0:{(lfc_df.loc[iu, col]>0).mean()*100:4.1f}%, MW p={pu:.2e}) | DN(n={len(idn)}): med={lfc_df.loc[idn, col].median():+.3f} (p={pdn:.2e})")
