import os
import gzip
import glob
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp

HEART_DIR = r"./data_raw\gse298023_heart"
OUT_DIR = r".\results\heart_gse298023"
os.makedirs(OUT_DIR, exist_ok=True)

# Exact clinical arms verified from GEO GSM metadata (GSE298023)
GSM_COND = {
    "GSM9004761": ("ICM", "s1"), "GSM9004762": ("ICM_scar", "s2"),
    "GSM9004763": ("ICM", "s3"), "GSM9004764": ("ICM_scar", "s4"),
    "GSM9004765": ("ICM", "s5"), "GSM9004766": ("DCM", "s6"),
    "GSM9004767": ("DCM", "s8"), "GSM9004768": ("ICM_scar", "s9"),
    "GSM9004769": ("ICM", "s10"), "GSM9004770": ("ICM", "s11"),
    "GSM9004771": ("DCM", "s12"), "GSM9004772": ("DCM", "s13"),
    "GSM9004773": ("DCM", "s14"), "GSM9004774": ("Donor", "s15"),
    "GSM9004775": ("Donor", "s16"), "GSM9004776": ("ICM_scar", "s17"),
    "GSM9004777": ("ICM_scar", "s18"), "GSM9004778": ("DCM", "s20"),
}

# Canonical disjoint human cardiac lineage markers (CASSIA positive + negative gating)
MARKERS = {
    "CM":  ["TTN", "RYR2", "MYH7", "TNNT2", "MYBPC3", "ACTN2", "TNNI3", "MYL2", "MYL3", "PLN"],
    "FIB": ["DCN", "COL1A1", "COL1A2", "COL3A1", "PDGFRA", "LUM", "GSN", "POSTN", "FBLN1", "VIM"],
    "EC":  ["PECAM1", "VWF", "CDH5", "EGFL7", "KDR", "FLT1", "EMCN", "PLVAP", "ENG", "ERG"],
    "MAC": ["CD163", "MRC1", "F13A1", "C1QA", "C1QB", "CSF1R", "CD14", "LYZ", "MS4A6A", "PTPRC"],
    "MURAL": ["RGS5", "PDGFRB", "NOTCH3", "MYH11", "TAGLN", "ACTA2", "ABCC9"],
    "LYMPH": ["CD3D", "CD3E", "IL7R", "CD2", "NKG7", "MS4A1", "CD79A"],
}

def process_heart_sample(mtx_path):
    t0 = time.time()
    base = os.path.basename(mtx_path)
    gsm = base.split("_")[0]
    prefix = mtx_path[:-len("matrix.mtx.gz")]
    feat_path = prefix + "features.tsv.gz"
    cond, sid = GSM_COND.get(gsm, ("UNK", gsm))

    with gzip.open(feat_path, "rt", encoding="utf-8", errors="replace") as fh:
        feats = [line.strip().split("\t") for line in fh]
    # 10x features.tsv: col 1 = gene symbol (or col 0 if 1-col)
    gene_syms = [f[1] if len(f) >= 2 else f[0] for f in feats]
    sym_to_idx = {}
    for i, s in enumerate(gene_syms):
        if s not in sym_to_idx:
            sym_to_idx[s] = i

    mat = sio.mmread(mtx_path).tocsc()  # genes x cells
    n_genes, n_cells = mat.shape
    umi = np.asarray(mat.sum(axis=0)).ravel()
    # Filter empty droplets & extreme doublets
    qc_mask = (umi >= 500) & (umi <= 80000)
    mat_q = mat[:, qc_mask]
    umi_q = umi[qc_mask].astype(np.float64)
    n_qc = mat_q.shape[1]

    # Compute normalized log-marker score per lineage (CPM-normalized per nucleus)
    scores = {}
    raw_sums = {}
    for lin, mlist in MARKERS.items():
        idxs = [sym_to_idx[g] for g in mlist if g in sym_to_idx]
        s_vec = np.asarray(mat_q[idxs, :].sum(axis=0)).ravel().astype(np.float64)
        raw_sums[lin] = s_vec
        scores[lin] = np.log1p(s_vec / np.maximum(umi_q, 1.0) * 1e4)

    lin_names = list(MARKERS.keys())
    score_mat = np.vstack([scores[l] for l in lin_names])  # 6 x n_qc
    top_idx = np.argmax(score_mat, axis=0)
    # Sort to get runner-up margin (strict unambiguous purity: top >= 1.5x runner-up and raw >= 3 UMI!)
    part = np.sort(score_mat, axis=0)
    top_val = part[-1, :]
    sec_val = part[-2, :]

    pb_dict = {}
    counts_row = {"gsm": gsm, "sample_id": sid, "condition": cond, "n_raw_barcodes": n_cells, "n_qc_nuclei": n_qc}
    for li, lin in enumerate(["CM", "FIB", "EC", "MAC"]):
        mask = (top_idx == li) & (raw_sums[lin] >= 3) & (top_val >= 1.5 * np.maximum(sec_val, 0.1))
        counts_row[f"n_{lin}"] = int(mask.sum())
        if mask.sum() > 0:
            v = np.asarray(mat_q[:, mask].sum(axis=1)).ravel().astype(np.int64)
        else:
            v = np.zeros(n_genes, dtype=np.int64)
        pb_dict[f"{gsm}_{sid}__{lin}"] = v
    counts_row["elapsed_s"] = round(time.time() - t0, 1)
    return gsm, gene_syms, pb_dict, counts_row

if __name__ == "__main__":
    mtx_files = sorted(glob.glob(os.path.join(HEART_DIR, "*_matrix.mtx.gz")))
    print(f"Processing {len(mtx_files)} GSE298023 human heart snRNA-seq samples (6 workers)...", flush=True)
    all_pb = {}
    qc_rows = []
    ref_genes = None
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(process_heart_sample, p) for p in mtx_files]
        for fut in as_completed(futs):
            gsm, gsyms, pbd, qcr = fut.result()
            if ref_genes is None:
                ref_genes = gsyms
            all_pb.update(pbd)
            qc_rows.append(qcr)
            print(f"  DONE {qcr['gsm']} ({qcr['condition']:8s} {qcr['sample_id']:3s}): qc={qcr['n_qc_nuclei']:5d} | CM={qcr['n_CM']:4d} FIB={qcr['n_FIB']:4d} EC={qcr['n_EC']:4d} MAC={qcr['n_MAC']:4d} ({qcr['elapsed_s']}s)", flush=True)

    # Deduplicate gene symbols by summing duplicates cleanly
    df_pb = pd.DataFrame(all_pb, index=ref_genes)
    df_pb = df_pb.groupby(level=0).sum()
    df_pb.to_parquet(os.path.join(OUT_DIR, "heart_gse298023_pb_sample_lineage.parquet"))
    qc_df = pd.DataFrame(qc_rows).sort_values(["condition", "gsm"])
    qc_df.to_csv(os.path.join(OUT_DIR, "heart_gse298023_qc.csv"), index=False)

    # CASSIA Purity Audit across aggregated lineages (CPM of canonical markers)
    print("\n=== HEART GSE298023 CASSIA LINEAGE PURITY QC (CPM) ===")
    lin_cpm = {}
    for lin in ["CM", "FIB", "EC", "MAC"]:
        cols = [c for c in df_pb.columns if c.endswith("__" + lin)]
        s = df_pb[cols].sum(axis=1)
        lin_cpm[lin] = s / max(s.sum(), 1.0) * 1e6
    qc_m = ["TTN", "RYR2", "MYH7", "TNNT2", "DCN", "COL1A1", "PDGFRA", "POSTN", "PECAM1", "VWF", "CDH5", "CD163", "MRC1", "C1QA", "PTPRC"]
    qc_m = [g for g in qc_m if g in df_pb.index]
    print(pd.DataFrame(lin_cpm).loc[qc_m].round(0).astype(int).to_string())
