import os
import re
import glob
import time
import bisect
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
os.makedirs(OUT_DIR, exist_ok=True)

# Strictly disjoint marker sets (ZERO overlap with the 10 AG2 flagship loci SOX4/ITGB6/ITGAV/PMEPA1/KRT7/LAMC2/ANXA1/ANXA2/MYOF/SELENBP1!)
PT_GENES = {"LRP2", "CUBN", "SLC34A1", "SLC5A12", "SLC13A3", "SLC22A6", "SLC22A8", "ALDOB", "MIOX", "GATM", "PCK1", "HNF4A"}
APT_GENES = {"VCAM1", "HAVCR1", "PROM1", "DCDC2", "CDH6", "CFH", "SPP1", "TPM1"}
NONPT_EPI = {"UMOD", "SLC12A1", "SLC12A3", "AQP2", "SCNN1G", "ATP6V1G3", "NPHS1", "NPHS2", "PODXL"}
STROMA_IMM = {"DCN", "COL1A1", "COL1A2", "PDGFRA", "PDGFRB", "LUM", "POSTN", "PECAM1", "KDR", "EMCN", "FLT1", "CDH5", "VWF", "PTPRC", "CD163", "C1QA", "C1QB", "CD3D"}

# 1. Build hg38 Liver 116,298 peak index & marker gene-window index
atac28_sc = pd.read_csv(os.path.join(EXT_LIV, "pb_atac_sample_celltype.csv"), index_col=0, usecols=[0])
liv_peaks = atac28_sc.index.tolist()
n_liv = len(liv_peaks)
liv_by_chr = defaultdict(list)
for idx, pid in enumerate(liv_peaks):
    parts = pid.rsplit("-", 2)
    if len(parts) == 3:
        liv_by_chr[parts[0]].append((int(parts[1]), int(parts[2]), idx))
liv_idx = {}
for c, lst in liv_by_chr.items():
    lst.sort(key=lambda x: x[0])
    liv_idx[c] = (np.array([x[0] for x in lst], dtype=np.int64),
                  np.array([x[1] for x in lst], dtype=np.int64),
                  np.array([x[2] for x in lst], dtype=np.int64))

tss_df = pd.read_csv(os.path.join(EXT_LIV, "hg38_gene_tss.csv"))
m_win = defaultdict(list)
for _, r in tss_df.iterrows():
    g = r["gene_name"]
    cls = 0 if g in PT_GENES else (1 if g in APT_GENES else (2 if g in NONPT_EPI else (3 if g in STROMA_IMM else -1)))
    if cls >= 0:
        m_win[str(r["chr"])].append((max(0, int(r["tss"]) - 3000), int(r["tss"]) + 25000, cls))
for c in m_win:
    m_win[c].sort(key=lambda x: x[0])

def map_donor_h5(h5_path):
    t0 = time.time()
    fn = os.path.basename(h5_path)
    m = re.search(r"(Control\d+|DN\d+)", fn)
    did = m.group(1) if m else fn
    cond = "Control" if did.startswith("Control") else "DN"
    with h5py.File(h5_path, "r") as h:
        data = h["matrix/data"][:]
        indices = h["matrix/indices"][:]
        indptr = h["matrix/indptr"][:]
        shape = tuple(h["matrix/shape"][:])
        pids = [x.decode("ascii", errors="ignore") for x in h["matrix/features/id"][:]]
    mat = sp.csc_matrix((data, indices, indptr), shape=shape, dtype=np.float32)  # peaks x cells
    n_p, n_c = mat.shape
    tot_c = np.asarray(mat.sum(axis=0)).ravel()
    qc_cells = (tot_c >= 500) & (tot_c <= 80000)
    mat_q = mat[:, qc_cells]
    tot_q = tot_c[qc_cells]
    n_qc = mat_q.shape[1]

    # Classify each Kidney peak into marker class (0=PT, 1=aPT, 2=NonPT_Epi, 3=Stroma_Imm) AND map to overlapping Liver 116k peaks!
    cls_masks = [np.zeros(n_p, dtype=bool) for _ in range(4)]
    row_liv, col_kid = [], []
    for ki, pk in enumerate(pids):
        if ":" not in pk or "-" not in pk:
            continue
        c, rng = pk.split(":", 1)
        s_s, e_s = rng.split("-", 1)
        s, e = int(s_s), int(e_s)
        mid = (s + e) >> 1
        # Marker class check
        mw = m_win.get(c)
        if mw:
            for ms, me, mcls in mw:
                if ms > mid:
                    break
                if me >= mid:
                    cls_masks[mcls][ki] = True
        # Overlap with Liver 116,298 hg38 peaks (>= 1 bp overlap!)
        li = liv_idx.get(c)
        if li is not None:
            lstarts, lends, lidxs = li
            pos = int(np.searchsorted(lstarts, e, side="right")) - 1
            k = pos
            while k >= 0 and lstarts[k] >= s - 50000:
                if lends[k] >= s and lstarts[k] <= e:
                    row_liv.append(int(lidxs[k]))
                    col_kid.append(ki)
                k -= 1

    # Score nuclei on disjoint canonical marker accessibility
    sc_pt = np.asarray(mat_q[cls_masks[0], :].sum(axis=0)).ravel()
    sc_apt = np.asarray(mat_q[cls_masks[1], :].sum(axis=0)).ravel()
    sc_nepi = np.asarray(mat_q[cls_masks[2], :].sum(axis=0)).ravel()
    sc_str = np.asarray(mat_q[cls_masks[3], :].sum(axis=0)).ravel()

    # Rate normalized per 10k counts
    r_pt = sc_pt / np.maximum(tot_q, 1.0) * 1e4
    r_apt = sc_apt / np.maximum(tot_q, 1.0) * 1e4
    r_nepi = sc_nepi / np.maximum(tot_q, 1.0) * 1e4
    r_str = sc_str / np.maximum(tot_q, 1.0) * 1e4

    # Strict CASSIA positive + negative cell-state assignment
    all_pt = (sc_pt >= 4) & (r_pt > 1.5 * np.maximum(r_nepi, r_str))
    # Inside PT (or injured PT which retains some PT identity or VCAM1/HAVCR1+ while excluding stroma/TAL):
    # Injured/aPT: high aPT markers (>=3 hits & r_apt > 1.5*r_str & r_apt > 1.5*r_nepi), while Healthy_PT: all_pt & sc_apt <= 1
    apt_mask = (sc_apt >= 3) & ((sc_pt >= 2) | (r_apt >= 15.0)) & (r_apt > 1.5 * np.maximum(r_nepi, r_str)) & (r_str < 10.0)
    hpt_mask = all_pt & (sc_apt <= 1)
    str_mask = (sc_str >= 4) & (r_str > 1.5 * np.maximum(r_pt, r_nepi))

    # Sparse projection matrix (n_liv x n_p) maps Kidney peaks -> exact Liver 116k hg38 peaks!
    P = sp.csr_matrix((np.ones(len(row_liv), dtype=np.float32), (row_liv, col_kid)), shape=(n_liv, n_p))

    def proj(mask):
        if mask.sum() == 0:
            return np.zeros(n_liv, dtype=np.float64)
        v_kid = np.asarray(mat_q[:, mask].sum(axis=1)).ravel().astype(np.float64)
        return np.asarray(P.dot(v_kid)).ravel()

    out = {
        "All_PT": proj(all_pt),
        "Healthy_PT": proj(hpt_mask),
        "Adaptive_aPT": proj(apt_mask),
        "Stroma_Imm": proj(str_mask),
    }
    qc_r = {
        "donor": did, "condition": cond, "n_kid_peaks": n_p, "n_overlap_edges": len(row_liv),
        "n_qc": n_qc, "n_All_PT": int(all_pt.sum()), "n_Healthy_PT": int(hpt_mask.sum()),
        "n_Adaptive_aPT": int(apt_mask.sum()), "n_Stroma_Imm": int(str_mask.sum()),
        "aPT_frac_of_PT_pct": round(100.0 * apt_mask.sum() / max((all_pt | apt_mask).sum(), 1), 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    return did, qc_r, out

if __name__ == "__main__":
    h5s = sorted(glob.glob(os.path.join(KID_H5_DIR, "*_filtered_peak_bc_matrix.h5")))
    print(f"Mapping {len(h5s)} GSE195460 Kidney snATAC donors onto exact 116,298 hg38 Liver peaks...", flush=True)
    mats = {k: {} for k in ["All_PT", "Healthy_PT", "Adaptive_aPT", "Stroma_Imm"]}
    qc_rows = []
    for p in h5s:
        did, qcr, out = map_donor_h5(p)
        qc_rows.append(qcr)
        for k in mats:
            mats[k][did] = out[k]
        print(f"  DONE {did:9s} ({qcr['condition']:7s}): qc={qcr['n_qc']:5d} | AllPT={qcr['n_All_PT']:4d} H_PT={qcr['n_Healthy_PT']:4d} aPT={qcr['n_Adaptive_aPT']:4d} ({qcr['aPT_frac_of_PT_pct']:4.1f}%) Str={qcr['n_Stroma_Imm']:4d} | edges={qcr['n_overlap_edges']:6d} ({qcr['elapsed_s']}s)", flush=True)

    qc_df = pd.DataFrame(qc_rows).sort_values(["condition", "donor"])
    qc_df.to_csv(os.path.join(OUT_DIR, "gse195460_kidney_snatac_qc.csv"), index=False)
    cols = qc_df["donor"].tolist()
    for k in mats:
        pd.DataFrame({c: mats[k][c] for c in cols}, index=liv_peaks).to_parquet(os.path.join(OUT_DIR, f"kidney_116k_{k}.parquet"))
    print("SAVED all 4 Kidney 116k hg38 peak matrices!", flush=True)
