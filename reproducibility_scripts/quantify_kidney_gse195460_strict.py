import os
import re
import glob
import time
from collections import defaultdict
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

KID_H5_DIR = r"./data_raw\gse195460_kidney_multiome"
RES_LIV = r"./archive_output"
EXT_LIV = os.path.join(RES_LIV, "gse281574_extracted")
BASE = r".\results"
OUT_DIR = os.path.join(BASE, "kidney_gse195460_snatac")

# Strictly canonical, depth-independent markers (EXCLUDES constitutive SPP1/TPM1/CFH and ALL 10 AG2 flagship loci!)
PT_GENES = {"LRP2", "CUBN", "SLC34A1", "SLC5A12", "SLC13A3", "SLC22A6", "SLC22A8", "ALDOB", "MIOX", "GATM", "PCK1", "HNF4A"}
STRICT_APT = {"VCAM1", "HAVCR1", "PROM1", "DCDC2", "CDH6"}
NONPT_EPI = {"UMOD", "SLC12A1", "SLC12A3", "AQP2", "SCNN1G", "ATP6V1G3", "NPHS1", "NPHS2", "PODXL"}
STROMA_IMM = {"DCN", "COL1A1", "COL1A2", "PDGFRA", "PDGFRB", "LUM", "POSTN", "PECAM1", "KDR", "EMCN", "FLT1", "CDH5", "VWF", "PTPRC", "CD163", "C1QA", "C1QB", "CD3D"}

atac28_sc = pd.read_csv(os.path.join(EXT_LIV, "pb_atac_sample_celltype.csv"), index_col=0, usecols=[0])
liv_peaks = atac28_sc.index.tolist()
n_liv = len(liv_peaks)
liv_by_chr = defaultdict(list)
for idx, pid in enumerate(liv_peaks):
    parts = pid.rsplit("-", 2)
    if len(parts) == 3:
        liv_by_chr[parts[0]].append((int(parts[1]), int(parts[2]), idx))
liv_idx = {
    c: (np.array([x[0] for x in sorted(lst)], dtype=np.int64),
        np.array([x[1] for x in sorted(lst)], dtype=np.int64),
        np.array([x[2] for x in sorted(lst)], dtype=np.int64))
    for c, lst in liv_by_chr.items()
}

tss_df = pd.read_csv(os.path.join(EXT_LIV, "hg38_gene_tss.csv"))
m_win = defaultdict(list)
for _, r in tss_df.iterrows():
    g = r["gene_name"]
    cls = 0 if g in PT_GENES else (1 if g in STRICT_APT else (2 if g in NONPT_EPI else (3 if g in STROMA_IMM else -1)))
    if cls >= 0:
        m_win[str(r["chr"])].append((max(0, int(r["tss"]) - 3000), int(r["tss"]) + 25000, cls))
for c in m_win:
    m_win[c].sort(key=lambda x: x[0])

def map_donor_strict(h5_path):
    t0 = time.time()
    fn = os.path.basename(h5_path)
    did = re.search(r"(Control\d+|DN\d+)", fn).group(1)
    cond = "Control" if did.startswith("Control") else "DN"
    with h5py.File(h5_path, "r") as h:
        mat = sp.csc_matrix((h["matrix/data"][:], h["matrix/indices"][:], h["matrix/indptr"][:]),
                            shape=tuple(h["matrix/shape"][:]), dtype=np.float32)
        pids = [x.decode("ascii", errors="ignore") for x in h["matrix/features/id"][:]]
    n_p, _ = mat.shape
    tot_c = np.asarray(mat.sum(axis=0)).ravel()
    qc_cells = (tot_c >= 500) & (tot_c <= 80000)
    mat_q, tot_q = mat[:, qc_cells], tot_c[qc_cells]
    n_qc = mat_q.shape[1]

    cls_masks = [np.zeros(n_p, dtype=bool) for _ in range(4)]
    row_liv, col_kid = [], []
    for ki, pk in enumerate(pids):
        if ":" not in pk or "-" not in pk:
            continue
        c, rng = pk.split(":", 1)
        s_s, e_s = rng.split("-", 1)
        s, e = int(s_s), int(e_s)
        mid = (s + e) >> 1
        mw = m_win.get(c)
        if mw:
            for ms, me, mcls in mw:
                if ms > mid:
                    break
                if me >= mid:
                    cls_masks[mcls][ki] = True
        li = liv_idx.get(c)
        if li is not None:
            lstarts, lends, lidxs = li
            k = int(np.searchsorted(lstarts, e, side="right")) - 1
            while k >= 0 and lstarts[k] >= s - 50000:
                if lends[k] >= s and lstarts[k] <= e:
                    row_liv.append(int(lidxs[k]))
                    col_kid.append(ki)
                k -= 1

    sc_pt = np.asarray(mat_q[cls_masks[0], :].sum(axis=0)).ravel()
    sc_apt = np.asarray(mat_q[cls_masks[1], :].sum(axis=0)).ravel()
    sc_nepi = np.asarray(mat_q[cls_masks[2], :].sum(axis=0)).ravel()
    sc_str = np.asarray(mat_q[cls_masks[3], :].sum(axis=0)).ravel()

    r_pt = sc_pt / np.maximum(tot_q, 1.0) * 1e4
    r_apt = sc_apt / np.maximum(tot_q, 1.0) * 1e4
    r_nepi = sc_nepi / np.maximum(tot_q, 1.0) * 1e4
    r_str = sc_str / np.maximum(tot_q, 1.0) * 1e4

    # Strict PT lineage (rate-normalized, zero injury markers used)
    all_pt = (sc_pt >= 4) & (r_pt > 1.5 * np.maximum(r_nepi, r_str))
    # Strict VCAM1/HAVCR1/PROM1/DCDC2/CDH6 depth-normalized rate gating INSIDE PT lineage
    # Compare top rate-normalized VCAM1/HAVCR1+ PT vs strict zero-injury Healthy PT within each donor!
    apt_strict = all_pt & (sc_apt >= 2) & (r_apt >= 5.0)
    hpt_strict = all_pt & (sc_apt == 0)

    P = sp.csr_matrix((np.ones(len(row_liv), dtype=np.float32), (row_liv, col_kid)), shape=(n_liv, n_p))
    def proj(mask):
        if mask.sum() == 0:
            return np.zeros(n_liv, dtype=np.float64)
        return np.asarray(P.dot(np.asarray(mat_q[:, mask].sum(axis=1)).ravel().astype(np.float64))).ravel()

    qcr = {
        "donor": did, "condition": cond, "n_kid_peaks": n_p, "n_qc": n_qc,
        "med_frags_PT": round(float(np.median(tot_q[all_pt])) if all_pt.sum() else 0.0, 1),
        "n_All_PT": int(all_pt.sum()), "n_Strict_HPT": int(hpt_strict.sum()),
        "n_Strict_aPT": int(apt_strict.sum()),
        "strict_aPT_pct": round(100.0 * apt_strict.sum() / max(all_pt.sum(), 1), 2),
        "mean_r_apt_in_PT": round(float(r_apt[all_pt].mean()) if all_pt.sum() else 0.0, 3),
        "elapsed_s": round(time.time() - t0, 1),
    }
    return did, qcr, {"Strict_HPT": proj(hpt_strict), "Strict_aPT": proj(apt_strict)}

if __name__ == "__main__":
    h5s = sorted(glob.glob(os.path.join(KID_H5_DIR, "*_filtered_peak_bc_matrix.h5")))
    mats = {"Strict_HPT": {}, "Strict_aPT": {}}
    qc_rows = []
    for p in h5s:
        did, qcr, out = map_donor_strict(p)
        qc_rows.append(qcr)
        for k in mats:
            mats[k][did] = out[k]
        print(f"  {did:9s} ({qcr['condition']:7s}): AllPT={qcr['n_All_PT']:4d} medFrag={qcr['med_frags_PT']:6.0f} | StrictHPT={qcr['n_Strict_HPT']:4d} StrictaPT={qcr['n_Strict_aPT']:4d} ({qcr['strict_aPT_pct']:5.2f}%) mean_r_apt={qcr['mean_r_apt_in_PT']:.3f}", flush=True)
    qdf = pd.DataFrame(qc_rows).sort_values(["condition", "donor"])
    qdf.to_csv(os.path.join(OUT_DIR, "gse195460_strict_apt_qc.csv"), index=False)
    cols = qdf["donor"].tolist()
    for k in mats:
        pd.DataFrame({c: mats[k][c] for c in cols}, index=liv_peaks).to_parquet(os.path.join(OUT_DIR, f"kidney_116k_{k}.parquet"))
    p_pct = stats.mannwhitneyu(qdf[qdf["condition"] == "DN"]["strict_aPT_pct"], qdf[qdf["condition"] == "Control"]["strict_aPT_pct"]).pvalue
    p_rate = stats.mannwhitneyu(qdf[qdf["condition"] == "DN"]["mean_r_apt_in_PT"], qdf[qdf["condition"] == "Control"]["mean_r_apt_in_PT"]).pvalue
    print(f"\nSTRICT aPT% of PT: Control med={qdf[qdf['condition']=='Control']['strict_aPT_pct'].median():.2f}% vs DN med={qdf[qdf['condition']=='DN']['strict_aPT_pct'].median():.2f}% (MW p={p_pct:.4f})")
    print(f"STRICT mean r_apt: Control med={qdf[qdf['condition']=='Control']['mean_r_apt_in_PT'].median():.3f} vs DN med={qdf[qdf['condition']=='DN']['mean_r_apt_in_PT'].median():.3f} (MW p={p_rate:.4f})")
