import gc
import gzip
import os
import tarfile
import time
import urllib.request
import h5py
import numpy as np
import pandas as pd
from scipy import sparse, stats

WS = r"."
RAW_DIR = r"./data_raw\stage13_pancancer_scrna"
OUT_DIR = os.path.join(WS, "results", "stage13_pancancer_scrna")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

U4_UP = set(pd.read_csv(os.path.join(WS, "results/colon_ibd_gse214695/universal_4organ_epi_attractor_UP.csv"), index_col=0).index)
U4_DN = set(pd.read_csv(os.path.join(WS, "results/colon_ibd_gse214695/universal_4organ_epi_attractor_DN.csv"), index_col=0).index)
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
U4_UP -= ECM_BAN
U4_DN -= ECM_BAN
CAF_MARKERS = {"COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "POSTN", "ACTA2"}
AP1_GENES = {"FOS", "FOSB", "FOSL1", "FOSL2", "JUN", "JUNB", "JUND", "ATF3"}
TRACK_GENES = U4_UP | U4_DN | CAF_MARKERS | AP1_GENES | {"EPCAM", "KRT8", "KRT18", "KRT19", "PTPRC", "PECAM1", "PAX8", "CA9", "ALB", "TTR"}


def dl(url: str, dst: str) -> str:
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        print(f"  [CACHE] {os.path.basename(dst)} ({os.path.getsize(dst)/1e6:.1f} MB)", flush=True)
        return dst
    tmp = dst + ".part"
    print(f"  [DL] {os.path.basename(dst)} ...", flush=True)
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
        while True:
            buf = r.read(1024 * 1024)
            if not buf:
                break
            f.write(buf)
    os.replace(tmp, dst)
    print(f"  [OK] {os.path.basename(dst)} ({os.path.getsize(dst)/1e6:.1f} MB in {time.time()-t0:.1f}s)", flush=True)
    return dst


def score_donor_pb(pb_df: pd.DataFrame, lib_sizes: pd.Series) -> pd.DataFrame:
    """Compute log1p(CPM) donor-level scores for U4_UP, U4_DN, Attractor (UP-DN), CAF_contamination, AP1."""
    cpm = pb_df.div(lib_sizes.replace(0, np.nan), axis=0) * 1e6
    logcpm = np.log1p(cpm)
    up_cols = [g for g in U4_UP if g in logcpm.columns]
    dn_cols = [g for g in U4_DN if g in logcpm.columns]
    caf_cols = [g for g in CAF_MARKERS if g in logcpm.columns]
    ap1_cols = [g for g in AP1_GENES if g in logcpm.columns]
    out = pd.DataFrame(index=logcpm.index)
    out["n_up_genes"] = len(up_cols)
    out["n_dn_genes"] = len(dn_cols)
    out["up_score"] = logcpm[up_cols].mean(axis=1)
    out["dn_score"] = logcpm[dn_cols].mean(axis=1) if dn_cols else np.nan
    out["attr_score"] = out["up_score"] - out["dn_score"].fillna(0.0)
    out["caf_score"] = logcpm[caf_cols].mean(axis=1) if caf_cols else np.nan
    out["ap1_score"] = logcpm[ap1_cols].mean(axis=1) if ap1_cols else np.nan
    for g in ["ITGB6", "ITGAV", "LAMC2", "SOX4", "KRT7", "MMP7", "GDF15", "FOSL1", "EPCAM", "COL1A1"]:
        out[f"expr_{g}"] = logcpm[g] if g in logcpm.columns else np.nan
    return out


def summarize_cohort(df: pd.DataFrame, cancer: str, gse: str, min_cells: int = 20) -> dict:
    sub = df[df["n_cells"] >= min_cells].copy()
    tum = sub[sub["group"] == "Tumor"]
    nor = sub[sub["group"] == "Normal"]
    row = {
        "gse": gse, "cancer": cancer,
        "n_tumor_donors": len(tum), "n_normal_donors": len(nor),
        "n_tumor_cells": int(tum["n_cells"].sum()), "n_normal_cells": int(nor["n_cells"].sum()),
        "n_up_genes": int(sub["n_up_genes"].iloc[0]) if len(sub) else 0,
        "n_dn_genes": int(sub["n_dn_genes"].iloc[0]) if len(sub) else 0,
    }
    for col in ["up_score", "dn_score", "attr_score", "caf_score", "ap1_score"]:
        t_v = tum[col].dropna().values
        n_v = nor[col].dropna().values
        row[f"tumor_{col}_med"] = float(np.median(t_v)) if len(t_v) else np.nan
        row[f"normal_{col}_med"] = float(np.median(n_v)) if len(n_v) else np.nan
        row[f"delta_{col}"] = row[f"tumor_{col}_med"] - row[f"normal_{col}_med"]
        if len(t_v) >= 3 and len(n_v) >= 3:
            row[f"mwu_p_{col}"] = float(stats.mannwhitneyu(t_v, n_v).pvalue)
            pooled_sd = np.sqrt(((len(t_v)-1)*np.var(t_v, ddof=1) + (len(n_v)-1)*np.var(n_v, ddof=1)) / max(len(t_v)+len(n_v)-2, 1))
            row[f"cohens_d_{col}"] = float((np.mean(t_v) - np.mean(n_v)) / pooled_sd) if pooled_sd > 1e-12 else np.nan
        else:
            row[f"mwu_p_{col}"] = np.nan
            row[f"cohens_d_{col}"] = np.nan
    # Paired test if patient_id overlaps Tumor & Normal
    paired_t = tum.set_index("patient_id")
    paired_n = nor.set_index("patient_id")
    common = sorted(set(paired_t.index) & set(paired_n.index))
    row["n_paired_patients"] = len(common)
    if len(common) >= 5:
        diffs = paired_t.loc[common, "attr_score"].values - paired_n.loc[common, "attr_score"].values
        row["paired_attr_med_diff"] = float(np.median(diffs))
        row["paired_attr_pct_pos"] = float(100.0 * np.mean(diffs > 0))
        row["paired_wilcoxon_p"] = float(stats.wilcoxon(diffs).pvalue)
    else:
        row["paired_attr_med_diff"] = np.nan
        row["paired_attr_pct_pos"] = np.nan
        row["paired_wilcoxon_p"] = np.nan
    return row


def run_gse149614_lihc():
    print("\n=== [1/5] GSE149614 LIHC (10 HCC patients, pure Hepatocyte Tumor vs Normal) ===", flush=True)
    base = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE149nnn/GSE149614/suppl/"
    f_meta = dl(base + "GSE149614_HCC.metadata.updated.txt.gz", os.path.join(RAW_DIR, "GSE149614_meta.txt.gz"))
    f_cnt = dl(base + "GSE149614_HCC.scRNAseq.S71915.count.txt.gz", os.path.join(RAW_DIR, "GSE149614_count.txt.gz"))
    meta = pd.read_csv(f_meta, sep="\t")
    print("  Meta cols:", list(meta.columns), "shape:", meta.shape, flush=True)
    # Cell ID col is index or first column
    cid_col = meta.columns[0]
    if meta[cid_col].nunique() < len(meta) * 0.9:
        meta = pd.read_csv(f_meta, sep="\t", index_col=0).reset_index().rename(columns={"index": "cell_id"})
        cid_col = "cell_id"
    else:
        meta = meta.rename(columns={cid_col: "cell_id"})
    print("  celltype counts:", meta["celltype"].value_counts().to_dict() if "celltype" in meta.columns else "?", flush=True)
    print("  site counts:", meta["site"].value_counts().to_dict() if "site" in meta.columns else "?", flush=True)
    # Keep Hepatocyte (pure epithelial) AND Fibroblast (specificity control) in Tumor/Normal
    epi_m = meta[(meta["celltype"] == "Hepatocyte") & (meta["site"].isin(["Tumor", "Normal"]))].copy()
    fb_m = meta[(meta["celltype"] == "Fibroblast") & (meta["site"].isin(["Tumor", "Normal"]))].copy()
    epi_m["key"] = epi_m["patient"].astype(str) + "|" + epi_m["site"].astype(str)
    fb_m["key"] = "FIBRO|" + fb_m["patient"].astype(str) + "|" + fb_m["site"].astype(str)
    keep_map = dict(zip(pd.concat([epi_m, fb_m])["cell_id"], pd.concat([epi_m, fb_m])["key"]))
    keys = sorted(set(keep_map.values()))
    k2i = {k: i for i, k in enumerate(keys)}
    # Stream count matrix line by line (only 158 MB gz!)
    lib_sizes = np.zeros(len(keys), dtype=np.float64)
    gene_sums = {}
    with gzip.open(f_cnt, "rt", encoding="utf-8", errors="ignore") as f:
        header = f.readline().strip().split("\t")
        # Handle optional gene col header
        sample_cols = header[1:] if len(header) > len(meta) else header
        col_to_ki = []
        col_idx_keep = []
        for idx, cid in enumerate(sample_cols):
            cid_clean = cid.strip('"')
            if cid_clean in keep_map:
                col_idx_keep.append(idx)
                col_to_ki.append(k2i[keep_map[cid_clean]])
        col_idx_keep = np.array(col_idx_keep, dtype=np.int64)
        col_to_ki = np.array(col_to_ki, dtype=np.int64)
        print(f"  Matched {len(col_idx_keep)} Hepatocyte+Fibroblast cells across {len(keys)} donor-groups", flush=True)
        n_lines = 0
        for line in f:
            n_lines += 1
            tab = line.find("\t")
            gname = line[:tab].strip('"').upper()
            vals = np.fromstring(line[tab+1:], sep="\t", dtype=np.float64)
            if len(vals) < len(sample_cols):
                continue
            sub_v = vals[col_idx_keep]
            np.add.at(lib_sizes, col_to_ki, sub_v)
            if gname in TRACK_GENES:
                arr = np.zeros(len(keys), dtype=np.float64)
                np.add.at(arr, col_to_ki, sub_v)
                gene_sums[gname] = arr
    pb = pd.DataFrame(gene_sums, index=keys)
    lib_s = pd.Series(lib_sizes, index=keys)
    scores = score_donor_pb(pb, lib_s)
    # Annotate counts & metadata
    counts = pd.Series(list(keep_map.values())).value_counts()
    scores["n_cells"] = counts.reindex(scores.index).fillna(0).astype(int)
    scores["cell_compartment"] = ["Fibroblast" if k.startswith("FIBRO|") else "Epithelial" for k in scores.index]
    scores["patient_id"] = [k.split("|")[-2] for k in scores.index]
    scores["group"] = [k.split("|")[-1] for k in scores.index]
    scores.to_csv(os.path.join(OUT_DIR, "GSE149614_LIHC_donor_scores.csv"))
    epi_scores = scores[scores["cell_compartment"] == "Epithelial"]
    fb_scores = scores[scores["cell_compartment"] == "Fibroblast"]
    summ = summarize_cohort(epi_scores, "LIHC", "GSE149614")
    summ["epi_vs_fibro_caf_ratio"] = float(epi_scores["caf_score"].median() / max(fb_scores["caf_score"].median(), 1e-6))
    print("  LIHC SUMMARY:", summ, flush=True)
    return summ


def run_gse131907_luad():
    print("\n=== [2/5] GSE131907 LUAD (44 patients, pure Epithelial tLung vs nLung) ===", flush=True)
    base = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE131nnn/GSE131907/suppl/"
    f_meta = dl(base + "GSE131907_Lung_Cancer_cell_annotation.txt.gz", os.path.join(RAW_DIR, "GSE131907_meta.txt.gz"))
    f_cnt = dl(base + "GSE131907_Lung_Cancer_raw_UMI_matrix.txt.gz", os.path.join(RAW_DIR, "GSE131907_umi.txt.gz"))
    meta = pd.read_csv(f_meta, sep="\t")
    print("  Meta cols:", list(meta.columns), "shape:", meta.shape, flush=True)
    print("  Sample_Origin:", meta["Sample_Origin"].value_counts().to_dict(), flush=True)
    print("  Cell_type:", meta["Cell_type"].value_counts().to_dict(), flush=True)
    epi_m = meta[(meta["Cell_type"] == "Epithelial cells") & (meta["Sample_Origin"].isin(["tLung", "nLung"]))].copy()
    fb_m = meta[(meta["Cell_type"] == "Fibroblasts") & (meta["Sample_Origin"].isin(["tLung", "nLung"]))].copy()
    # Extract patient number from Sample like LUNG_T06 / LUNG_N06
    def pat_id(s):
        return str(s).replace("LUNG_T", "P").replace("LUNG_N", "P").replace("_T", "_P").replace("_N", "_P")
    epi_m["patient_id"] = epi_m["Sample"].map(pat_id)
    epi_m["group"] = np.where(epi_m["Sample_Origin"] == "tLung", "Tumor", "Normal")
    epi_m["key"] = epi_m["Sample"].astype(str) + "|" + epi_m["patient_id"] + "|" + epi_m["group"]
    fb_m["patient_id"] = fb_m["Sample"].map(pat_id)
    fb_m["group"] = np.where(fb_m["Sample_Origin"] == "tLung", "Tumor", "Normal")
    fb_m["key"] = "FIBRO|" + fb_m["Sample"].astype(str) + "|" + fb_m["patient_id"] + "|" + fb_m["group"]
    both = pd.concat([epi_m, fb_m])
    keep_map = dict(zip(both["Index"], both["key"]))
    keys = sorted(set(keep_map.values()))
    k2i = {k: i for i, k in enumerate(keys)}
    lib_sizes = np.zeros(len(keys), dtype=np.float64)
    gene_sums = {}
    with gzip.open(f_cnt, "rt", encoding="utf-8", errors="ignore") as f:
        header = f.readline().strip().split("\t")
        sample_cols = header[1:] if header[0] in ("Index", "", "Gene", "gene") or header[0] not in keep_map else header
        col_idx_keep, col_to_ki = [], []
        for idx, cid in enumerate(sample_cols):
            cid_c = cid.strip('"')
            if cid_c in keep_map:
                col_idx_keep.append(idx)
                col_to_ki.append(k2i[keep_map[cid_c]])
        col_idx_keep = np.array(col_idx_keep, dtype=np.int64)
        col_to_ki = np.array(col_to_ki, dtype=np.int64)
        print(f"  Matched {len(col_idx_keep)} Epithelial+Fibroblast cells across {len(keys)} donor-samples", flush=True)
        for line in f:
            tab = line.find("\t")
            gname = line[:tab].strip('"').upper()
            vals = np.fromstring(line[tab+1:], sep="\t", dtype=np.float64)
            if len(vals) < len(sample_cols):
                continue
            sub_v = vals[col_idx_keep]
            np.add.at(lib_sizes, col_to_ki, sub_v)
            if gname in TRACK_GENES:
                arr = np.zeros(len(keys), dtype=np.float64)
                np.add.at(arr, col_to_ki, sub_v)
                gene_sums[gname] = arr
    pb = pd.DataFrame(gene_sums, index=keys)
    scores = score_donor_pb(pb, pd.Series(lib_sizes, index=keys))
    counts = pd.Series(list(keep_map.values())).value_counts()
    scores["n_cells"] = counts.reindex(scores.index).fillna(0).astype(int)
    scores["cell_compartment"] = ["Fibroblast" if k.startswith("FIBRO|") else "Epithelial" for k in scores.index]
    scores["patient_id"] = [k.split("|")[-2] for k in scores.index]
    scores["group"] = [k.split("|")[-1] for k in scores.index]
    scores.to_csv(os.path.join(OUT_DIR, "GSE131907_LUAD_donor_scores.csv"))
    epi_scores = scores[scores["cell_compartment"] == "Epithelial"]
    fb_scores = scores[scores["cell_compartment"] == "Fibroblast"]
    summ = summarize_cohort(epi_scores, "LUAD", "GSE131907")
    summ["epi_vs_fibro_caf_ratio"] = float(epi_scores["caf_score"].median() / max(fb_scores["caf_score"].median(), 1e-6))
    print("  LUAD SUMMARY:", summ, flush=True)
    return summ


if __name__ == "__main__":
    results = []
    for fn in [run_gse149614_lihc, run_gse131907_luad]:
        try:
            results.append(fn())
            gc.collect()
        except Exception as e:
            print(f"  ERROR in {fn.__name__}: {e}", flush=True)
    pd.DataFrame(results).to_csv(os.path.join(OUT_DIR, "stage13_local_pancan_part1_summary.csv"), index=False)
    print("\nPart 1 done!", flush=True)
