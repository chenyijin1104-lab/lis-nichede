import gc
import gzip
import io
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
TRACK_GENES = U4_UP | U4_DN | CAF_MARKERS | AP1_GENES | {"EPCAM", "KRT8", "KRT18", "KRT19", "PTPRC", "PECAM1", "PAX8", "CA9", "SLC34A1", "CUBN"}


def dl(url: str, dst: str) -> str:
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        print(f"  [CACHE] {os.path.basename(dst)} ({os.path.getsize(dst)/1e6:.1f} MB)", flush=True)
        return dst
    tmp = dst + ".part"
    print(f"  [DL] {os.path.basename(dst)} ...", flush=True)
    t0 = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
        while True:
            buf = r.read(2 * 1024 * 1024)
            if not buf:
                break
            f.write(buf)
    os.replace(tmp, dst)
    print(f"  [OK] {os.path.basename(dst)} ({os.path.getsize(dst)/1e6:.1f} MB in {time.time()-t0:.1f}s)", flush=True)
    return dst


def score_donor_pb(pb_df: pd.DataFrame, lib_sizes: pd.Series) -> pd.DataFrame:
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
    paired_t = tum.groupby("patient_id")["attr_score"].mean()
    paired_n = nor.groupby("patient_id")["attr_score"].mean()
    common = sorted(set(paired_t.index) & set(paired_n.index))
    row["n_paired_patients"] = len(common)
    if len(common) >= 5:
        diffs = paired_t.loc[common].values - paired_n.loc[common].values
        row["paired_attr_med_diff"] = float(np.median(diffs))
        row["paired_attr_pct_pos"] = float(100.0 * np.mean(diffs > 0))
        row["paired_wilcoxon_p"] = float(stats.wilcoxon(diffs).pvalue)
    else:
        row["paired_attr_med_diff"] = np.nan
        row["paired_attr_pct_pos"] = np.nan
        row["paired_wilcoxon_p"] = np.nan
    return row


def run_gse178341_coad():
    print("\n=== [3/5] GSE178341 COAD (Pelka Cell 2021, 62 CRC patients, pure Epi Tumor vs Normal) ===", flush=True)
    base = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE178nnn/GSE178341/suppl/"
    f_cl = dl(base + "GSE178341_crc10x_full_c295v4_submit_cluster.csv.gz", os.path.join(RAW_DIR, "GSE178341_cluster.csv.gz"))
    f_mt = dl(base + "GSE178341_crc10x_full_c295v4_submit_metatables.csv.gz", os.path.join(RAW_DIR, "GSE178341_meta.csv.gz"))
    f_h5 = dl(base + "GSE178341_crc10x_full_c295v4_submit.h5", os.path.join(RAW_DIR, "GSE178341_counts.h5"))
    cl = pd.read_csv(f_cl)
    mt = pd.read_csv(f_mt)
    print("  cluster cols:", list(cl.columns), "meta cols:", list(mt.columns), flush=True)
    # Merge cell annotations
    m = cl.merge(mt, left_on="sampleID", right_on="cellID", how="inner") if "sampleID" in cl.columns and "cellID" in mt.columns else cl.merge(mt, left_on=cl.columns[0], right_on=mt.columns[0], how="inner")
    cid_col = "cellID" if "cellID" in m.columns else m.columns[0]
    pat_col = [c for c in m.columns if "patient" in c.lower()][0]
    spec_col = [c for c in m.columns if "specimen" in c.lower() or "type" in c.lower()][0]
    top_col = "clTopLevel" if "clTopLevel" in m.columns else [c for c in m.columns if "top" in c.lower()][0]
    print("  top classes:", m[top_col].value_counts().to_dict(), flush=True)
    print("  specimen classes:", m[spec_col].value_counts().to_dict(), flush=True)
    m["group"] = np.where(m[spec_col].astype(str).str.upper().str.startswith("T"), "Tumor",
                 np.where(m[spec_col].astype(str).str.upper().str.startswith("N"), "Normal", "Other"))
    sub_epi = m[(m[top_col] == "Epi") & (m["group"].isin(["Tumor", "Normal"]))].copy()
    sub_fb = m[(m[top_col] == "Strom") & (m["group"].isin(["Tumor", "Normal"]))].copy()
    sub_epi["key"] = sub_epi[pat_col].astype(str) + "|" + sub_epi["group"]
    sub_fb["key"] = "FIBRO|" + sub_fb[pat_col].astype(str) + "|" + sub_fb["group"]
    both = pd.concat([sub_epi[[cid_col, "key"]], sub_fb[[cid_col, "key"]]])
    keep_map = dict(zip(both[cid_col].astype(str), both["key"]))
    keys = sorted(set(keep_map.values()))
    k2i = {k: i for i, k in enumerate(keys)}

    with h5py.File(f_h5, "r") as hf:
        grp_name = list(hf.keys())[0]
        g = hf[grp_name]
        print("  H5 group:", grp_name, "keys:", list(g.keys()), flush=True)
        barcodes = [b.decode("utf-8") if isinstance(b, bytes) else str(b) for b in g["barcodes"][:]]
        if "features" in g and "name" in g["features"]:
            genes = [x.decode("utf-8").upper() if isinstance(x, bytes) else str(x).upper() for x in g["features"]["name"][:]]
        else:
            genes = [x.decode("utf-8").upper() if isinstance(x, bytes) else str(x).upper() for x in g["gene_names"][:]]
        shape = tuple(g["shape"][:])
        indptr = g["indptr"][:]
        indices = g["indices"][:]
        data = g["data"][:]
        mat = sparse.csc_matrix((data, indices, indptr), shape=shape)
    print(f"  Loaded H5 CSC {mat.shape}, nnz={mat.nnz:,}", flush=True)
    cell_idxs = np.array([i for i, bc in enumerate(barcodes) if bc in keep_map], dtype=np.int64)
    cell_kis = np.array([k2i[keep_map[barcodes[i]]] for i in cell_idxs], dtype=np.int64)
    print(f"  Matched {len(cell_idxs):,} Epi+Strom cells across {len(keys)} donor-groups", flush=True)
    # Indicator matrix (n_matched_cells x n_keys)
    M_ind = sparse.csr_matrix((np.ones(len(cell_idxs), dtype=np.float64), (np.arange(len(cell_idxs)), cell_kis)), shape=(len(cell_idxs), len(keys)))
    sub_mat = mat[:, cell_idxs]
    lib_sizes = np.asarray(sub_mat.sum(axis=0)).ravel()
    lib_by_key = np.zeros(len(keys), dtype=np.float64)
    np.add.at(lib_by_key, cell_kis, lib_sizes)
    gene_idx_map = {gn: idx for idx, gn in enumerate(genes) if gn in TRACK_GENES}
    track_list = sorted(gene_idx_map.keys())
    track_rows = [gene_idx_map[gn] for gn in track_list]
    pb_mat = (sub_mat[track_rows, :] @ M_ind).toarray().T  # (n_keys, n_track)
    pb_df = pd.DataFrame(pb_mat, index=keys, columns=track_list)
    scores = score_donor_pb(pb_df, pd.Series(lib_by_key, index=keys))
    counts = pd.Series(list(keep_map.values())).value_counts()
    scores["n_cells"] = counts.reindex(scores.index).fillna(0).astype(int)
    scores["cell_compartment"] = ["Fibroblast" if k.startswith("FIBRO|") else "Epithelial" for k in scores.index]
    scores["patient_id"] = [k.split("|")[-2] for k in scores.index]
    scores["group"] = [k.split("|")[-1] for k in scores.index]
    scores.to_csv(os.path.join(OUT_DIR, "GSE178341_COAD_donor_scores.csv"))
    epi_scores = scores[scores["cell_compartment"] == "Epithelial"]
    fb_scores = scores[scores["cell_compartment"] == "Fibroblast"]
    summ = summarize_cohort(epi_scores, "COAD", "GSE178341")
    summ["epi_vs_fibro_caf_ratio"] = float(epi_scores["caf_score"].median() / max(fb_scores["caf_score"].median(), 1e-6))
    print("  COAD SUMMARY:", summ, flush=True)
    return summ


def run_gse176078_brca():
    print("\n=== [4/5] GSE176078 BRCA (Wu Nat Genet 2021, 26 Breast Cancer patients, Cancer Epi vs Normal Epi) ===", flush=True)
    url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE176nnn/GSE176078/suppl/GSE176078_RAW.tar"
    f_tar = dl(url, os.path.join(RAW_DIR, "GSE176078_RAW.tar"))
    rows_pb, libs, meta_rows = {}, {}, {}
    with tarfile.open(f_tar, "r") as tf:
        members = [m for m in tf.getmembers() if m.name.endswith(".tar.gz")]
        print(f"  Found {len(members)} BRCA patient tar.gz archives", flush=True)
        for mem in members:
            pat = os.path.basename(mem.name).replace(".tar.gz", "")
            raw_bytes = tf.extractfile(mem).read()
            with tarfile.open(fileobj=io.BytesIO(raw_bytes), mode="r:gz") as sub:
                names = sub.getnames()
                f_mtx = [n for n in names if n.endswith(".mtx") or n.endswith(".mtx.gz")][0]
                f_bar = [n for n in names if "barcode" in n.lower()][0]
                f_gen = [n for n in names if "gene" in n.lower() or "feature" in n.lower()][0]
                f_met = [n for n in names if "metadata.csv" in n.lower()][0]
                from scipy.io import mmread
                mat_b = sub.extractfile(f_mtx).read()
                mat = mmread(io.BytesIO(gzip.decompress(mat_b) if f_mtx.endswith(".gz") else mat_b)).tocsc()
                bar_b = sub.extractfile(f_bar).read()
                bcs = (gzip.decompress(bar_b) if f_bar.endswith(".gz") else bar_b).decode("utf-8").splitlines()
                gen_b = sub.extractfile(f_gen).read()
                glines = (gzip.decompress(gen_b) if f_gen.endswith(".gz") else gen_b).decode("utf-8").splitlines()
                genes = [l.split("\t")[1].upper() if "\t" in l else l.strip().upper() for l in glines]
                met_df = pd.read_csv(io.BytesIO(sub.extractfile(f_met).read()))
                cid_col = met_df.columns[0]
                ct_col = [c for c in met_df.columns if "celltype_major" in c.lower()][0]
                bc_to_ct = dict(zip(met_df[cid_col].astype(str), met_df[ct_col].astype(str)))
                gmap = {gn: idx for idx, gn in enumerate(genes) if gn in TRACK_GENES}
                for ct_label, comp, grp in [("Cancer Epithelial", "Epithelial", "Tumor"), ("Normal Epithelial", "Epithelial", "Normal"), ("CAFs", "Fibroblast", "Tumor")]:
                    idxs = [i for i, b in enumerate(bcs) if bc_to_ct.get(b) == ct_label]
                    if len(idxs) < 15:
                        continue
                    sub_m = mat[:, idxs]
                    key = f"{comp}|{pat}|{grp}"
                    libs[key] = float(sub_m.sum())
                    rows_pb[key] = {gn: float(sub_m[gi, :].sum()) for gn, gi in gmap.items()}
                    meta_rows[key] = {"n_cells": len(idxs), "cell_compartment": comp, "patient_id": pat, "group": grp}
    pb_df = pd.DataFrame.from_dict(rows_pb, orient="index").fillna(0.0)
    scores = score_donor_pb(pb_df, pd.Series(libs))
    mdf = pd.DataFrame.from_dict(meta_rows, orient="index")
    scores = scores.join(mdf)
    scores.to_csv(os.path.join(OUT_DIR, "GSE176078_BRCA_donor_scores.csv"))
    epi_scores = scores[scores["cell_compartment"] == "Epithelial"]
    fb_scores = scores[scores["cell_compartment"] == "Fibroblast"]
    summ = summarize_cohort(epi_scores, "BRCA", "GSE176078")
    summ["epi_vs_fibro_caf_ratio"] = float(epi_scores["caf_score"].median() / max(fb_scores["caf_score"].median(), 1e-6)) if len(fb_scores) else np.nan
    print("  BRCA SUMMARY:", summ, flush=True)
    return summ


if __name__ == "__main__":
    res = []
    for fn in [run_gse178341_coad, run_gse176078_brca]:
        try:
            res.append(fn())
            gc.collect()
        except Exception as e:
            import traceback
            traceback.print_exc()
    pd.DataFrame(res).to_csv(os.path.join(OUT_DIR, "stage13_local_pancan_part2_summary.csv"), index=False)
    print("\nPart 2 done!", flush=True)
