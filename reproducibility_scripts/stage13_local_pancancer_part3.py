"""Local PC (./data_raw, 0 cost) Runner Part 3:
1. Retry GSE131907 (LUAD 44 patients) with robust SSL retries
2. GSE159115 (KIRC ccRCC 7 Tumor vs 6 Benign Kidney, 115 MB)
3. GSE155698 (PAAD PDAC 16 Tumor vs 3 AdjNormal, 877 MB)
4. Kang et al. Nat Commun 2024 (Zenodo 10651059, 17.36 GB: 30 cancer types ~1,000 tumors + pan-cancer spatial!)
"""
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
from scipy.io import mmread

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
TRACK_GENES = U4_UP | U4_DN | CAF_MARKERS | AP1_GENES | {
    "EPCAM", "KRT8", "KRT18", "KRT19", "PTPRC", "PECAM1", "PAX8", "CA9", "SLC34A1", "CUBN", "CDH1"
}


def dl(url: str, dst: str) -> str:
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        print(f"  [CACHE] {os.path.basename(dst)} ({os.path.getsize(dst)/1e6:.1f} MB)", flush=True)
        return dst
    tmp = dst + ".part"
    for attempt in range(5):
        try:
            print(f"  [DL attempt {attempt+1}] {os.path.basename(dst)} ...", flush=True)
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
        except Exception as e:
            print(f"  [RETRY {attempt+1}] {e}", flush=True)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Failed download {url}")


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


def run_gse131907_luad():
    print("\n=== [RETRY] GSE131907 LUAD (44 patients, pure Epithelial tLung vs nLung) ===", flush=True)
    base = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE131nnn/GSE131907/suppl/"
    f_meta = dl(base + "GSE131907_Lung_Cancer_cell_annotation.txt.gz", os.path.join(RAW_DIR, "GSE131907_meta.txt.gz"))
    f_cnt = dl(base + "GSE131907_Lung_Cancer_raw_UMI_matrix.txt.gz", os.path.join(RAW_DIR, "GSE131907_umi.txt.gz"))
    meta = pd.read_csv(f_meta, sep="\t")
    epi_m = meta[(meta["Cell_type"] == "Epithelial cells") & (meta["Sample_Origin"].isin(["tLung", "nLung"]))].copy()
    fb_m = meta[(meta["Cell_type"] == "Fibroblasts") & (meta["Sample_Origin"].isin(["tLung", "nLung"]))].copy()
    def pat_id(s):
        return str(s).replace("LUNG_T", "P").replace("LUNG_N", "P").replace("_T", "_P").replace("_N", "_P")
    for dfm, pref in [(epi_m, ""), (fb_m, "FIBRO|")]:
        dfm["patient_id"] = dfm["Sample"].map(pat_id)
        dfm["group"] = np.where(dfm["Sample_Origin"] == "tLung", "Tumor", "Normal")
        dfm["key"] = pref + dfm["Sample"].astype(str) + "|" + dfm["patient_id"] + "|" + dfm["group"]
    both = pd.concat([epi_m, fb_m])
    keep_map = dict(zip(both["Index"], both["key"]))
    keys = sorted(set(keep_map.values()))
    k2i = {k: i for i, k in enumerate(keys)}
    lib_sizes = np.zeros(len(keys), dtype=np.float64)
    gene_sums = {}
    with gzip.open(f_cnt, "rt", encoding="utf-8", errors="ignore") as f:
        header = f.readline().strip().split("\t")
        sample_cols = header[1:] if header[0] not in keep_map else header
        col_idx_keep, col_to_ki = [], []
        for idx, cid in enumerate(sample_cols):
            cid_c = cid.strip('"')
            if cid_c in keep_map:
                col_idx_keep.append(idx)
                col_to_ki.append(k2i[keep_map[cid_c]])
        col_idx_keep = np.array(col_idx_keep, dtype=np.int64)
        col_to_ki = np.array(col_to_ki, dtype=np.int64)
        print(f"  Matched {len(col_idx_keep):,} Epi+Fibro cells across {len(keys)} donor-samples", flush=True)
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


def run_gse159115_kirc():
    print("\n=== GSE159115 KIRC (ccRCC vs Benign Kidney, 115 MB .h5) ===", flush=True)
    # Fetch series_matrix to map GSM -> Tumor vs Benign accurately!
    sm_url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE159nnn/GSE159115/matrix/GSE159115_series_matrix.txt.gz"
    f_sm = dl(sm_url, os.path.join(RAW_DIR, "GSE159115_series_matrix.txt.gz"))
    gsm_grp, gsm_pat = {}, {}
    with gzip.open(f_sm, "rt", encoding="utf-8", errors="ignore") as f:
        gsms, titles = [], []
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                gsms = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                titles = [x.strip('"') for x in line.strip().split("\t")[1:]]
        for g, t in zip(gsms, titles):
            tl = t.lower()
            grp = "Normal" if ("benign" in tl or "normal" in tl) else ("Tumor" if ("ccrcc" in tl or "tumor" in tl or "chrc" in tl) else "Other")
            gsm_grp[g] = grp
            gsm_pat[g] = t
    print("  Sample groups:", pd.Series(gsm_grp).value_counts().to_dict(), flush=True)
    f_tar = dl("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE159nnn/GSE159115/suppl/GSE159115_RAW.tar", os.path.join(RAW_DIR, "GSE159115_RAW.tar"))
    rows_pb, libs, meta_rows = {}, {}, {}
    with tarfile.open(f_tar, "r") as tf:
        for mem in [m for m in tf.getmembers() if m.name.endswith(".h5")]:
            gsm = os.path.basename(mem.name).split("_")[0]
            grp = gsm_grp.get(gsm, "Other")
            if grp not in ("Tumor", "Normal"):
                continue
            raw_b = tf.extractfile(mem).read()
            with h5py.File(io.BytesIO(raw_b), "r") as hf:
                gn = list(hf.keys())[0]
                g = hf[gn]
                genes = [x.decode("utf-8").upper() if isinstance(x, bytes) else str(x).upper() for x in (g["features"]["name"][:] if "features" in g else g["gene_names"][:])]
                mat = sparse.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g["shape"][:]))
            gmap = {gn_s: i for i, gn_s in enumerate(genes)}
            # Strict pure epithelial gate: (EPCAM|PAX8|CA9|SLC34A1|CUBN|KRT8|KRT18) >= 2 AND (COL1A1|DCN|PTPRC|PECAM1) == 0
            epi_pos = [gmap[x] for x in ["EPCAM", "PAX8", "CA9", "SLC34A1", "CUBN", "KRT8", "KRT18"] if x in gmap]
            non_epi = [gmap[x] for x in ["COL1A1", "DCN", "LUM", "PTPRC", "PECAM1"] if x in gmap]
            epi_sum = np.asarray(mat[epi_pos, :].sum(axis=0)).ravel()
            non_sum = np.asarray(mat[non_epi, :].sum(axis=0)).ravel()
            tot_umi = np.asarray(mat.sum(axis=0)).ravel()
            epi_idx = np.where((tot_umi >= 500) & (epi_sum >= 2) & (non_sum == 0))[0]
            if len(epi_idx) >= 20:
                sub = mat[:, epi_idx]
                key = f"Epithelial|{gsm}|{grp}"
                libs[key] = float(sub.sum())
                rows_pb[key] = {gn_s: float(sub[gmap[gn_s], :].sum()) for gn_s in TRACK_GENES if gn_s in gmap}
                meta_rows[key] = {"n_cells": len(epi_idx), "cell_compartment": "Epithelial", "patient_id": gsm, "group": grp}
            # Fibro control
            fb_pos = [gmap[x] for x in ["COL1A1", "DCN", "LUM"] if x in gmap]
            fb_sum = np.asarray(mat[fb_pos, :].sum(axis=0)).ravel()
            fb_idx = np.where((tot_umi >= 500) & (fb_sum >= 2) & (epi_sum == 0))[0]
            if len(fb_idx) >= 15:
                sub = mat[:, fb_idx]
                key = f"Fibroblast|{gsm}|{grp}"
                libs[key] = float(sub.sum())
                rows_pb[key] = {gn_s: float(sub[gmap[gn_s], :].sum()) for gn_s in TRACK_GENES if gn_s in gmap}
                meta_rows[key] = {"n_cells": len(fb_idx), "cell_compartment": "Fibroblast", "patient_id": gsm, "group": grp}
    pb_df = pd.DataFrame.from_dict(rows_pb, orient="index").fillna(0.0)
    scores = score_donor_pb(pb_df, pd.Series(libs)).join(pd.DataFrame.from_dict(meta_rows, orient="index"))
    scores.to_csv(os.path.join(OUT_DIR, "GSE159115_KIRC_donor_scores.csv"))
    epi_s = scores[scores["cell_compartment"] == "Epithelial"]
    fb_s = scores[scores["cell_compartment"] == "Fibroblast"]
    summ = summarize_cohort(epi_s, "KIRC", "GSE159115")
    summ["epi_vs_fibro_caf_ratio"] = float(epi_s["caf_score"].median() / max(fb_s["caf_score"].median(), 1e-6)) if len(fb_s) else np.nan
    print("  KIRC SUMMARY:", summ, flush=True)
    return summ


def run_gse155698_paad():
    print("\n=== GSE155698 PAAD (Steele Nat Cancer 2020, 16 PDAC vs 3 AdjNormal, 877 MB) ===", flush=True)
    f_tar = dl("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE155nnn/GSE155698/suppl/GSE155698_RAW.tar", os.path.join(RAW_DIR, "GSE155698_RAW.tar"))
    rows_pb, libs, meta_rows = {}, {}, {}
    with tarfile.open(f_tar, "r") as tf:
        members = [m for m in tf.getmembers() if m.name.endswith(".tar.gz") and ("PDAC_TISSUE" in m.name or "AdjNorm_TISSUE" in m.name)]
        print(f"  Found {len(members)} PDAC/AdjNorm tissue archives", flush=True)
        for mem in members:
            bn = os.path.basename(mem.name).replace(".tar.gz", "")
            grp = "Normal" if "AdjNorm" in bn else "Tumor"
            raw_b = tf.extractfile(mem).read()
            try:
                with tarfile.open(fileobj=io.BytesIO(raw_b), mode="r:gz") as sub:
                    names = sub.getnames()
                    f_mtx = [n for n in names if "matrix.mtx" in n and "filtered" in n.lower()] or [n for n in names if "matrix.mtx" in n]
                    f_gen = [n for n in names if ("features.tsv" in n or "genes.tsv" in n) and "filtered" in n.lower()] or [n for n in names if "features.tsv" in n or "genes.tsv" in n]
                    if not f_mtx or not f_gen:
                        continue
                    mb = sub.extractfile(f_mtx[0]).read()
                    mat = mmread(io.BytesIO(gzip.decompress(mb) if f_mtx[0].endswith(".gz") else mb)).tocsc()
                    gb = sub.extractfile(f_gen[0]).read()
                    gl = (gzip.decompress(gb) if f_gen[0].endswith(".gz") else gb).decode("utf-8").splitlines()
                    genes = [l.split("\t")[1].upper() if "\t" in l else l.strip().upper() for l in gl]
            except Exception as e:
                print(f"  [SKIP {bn}] {e}", flush=True)
                continue
            gmap = {gn_s: i for i, gn_s in enumerate(genes)}
            epi_pos = [gmap[x] for x in ["EPCAM", "KRT19", "KRT8", "KRT18", "CDH1"] if x in gmap]
            non_epi = [gmap[x] for x in ["COL1A1", "DCN", "LUM", "PTPRC", "PECAM1"] if x in gmap]
            epi_sum = np.asarray(mat[epi_pos, :].sum(axis=0)).ravel()
            non_sum = np.asarray(mat[non_epi, :].sum(axis=0)).ravel()
            tot_umi = np.asarray(mat.sum(axis=0)).ravel()
            epi_idx = np.where((tot_umi >= 500) & (epi_sum >= 3) & (non_sum == 0))[0]
            if len(epi_idx) >= 20:
                subm = mat[:, epi_idx]
                key = f"Epithelial|{bn}|{grp}"
                libs[key] = float(subm.sum())
                rows_pb[key] = {gn_s: float(subm[gmap[gn_s], :].sum()) for gn_s in TRACK_GENES if gn_s in gmap}
                meta_rows[key] = {"n_cells": len(epi_idx), "cell_compartment": "Epithelial", "patient_id": bn, "group": grp}
            fb_pos = [gmap[x] for x in ["COL1A1", "DCN", "LUM"] if x in gmap]
            fb_sum = np.asarray(mat[fb_pos, :].sum(axis=0)).ravel()
            fb_idx = np.where((tot_umi >= 500) & (fb_sum >= 3) & (epi_sum == 0))[0]
            if len(fb_idx) >= 15:
                subm = mat[:, fb_idx]
                key = f"Fibroblast|{bn}|{grp}"
                libs[key] = float(subm.sum())
                rows_pb[key] = {gn_s: float(subm[gmap[gn_s], :].sum()) for gn_s in TRACK_GENES if gn_s in gmap}
                meta_rows[key] = {"n_cells": len(fb_idx), "cell_compartment": "Fibroblast", "patient_id": bn, "group": grp}
    pb_df = pd.DataFrame.from_dict(rows_pb, orient="index").fillna(0.0)
    scores = score_donor_pb(pb_df, pd.Series(libs)).join(pd.DataFrame.from_dict(meta_rows, orient="index"))
    scores.to_csv(os.path.join(OUT_DIR, "GSE155698_PAAD_donor_scores.csv"))
    epi_s = scores[scores["cell_compartment"] == "Epithelial"]
    fb_s = scores[scores["cell_compartment"] == "Fibroblast"]
    summ = summarize_cohort(epi_s, "PAAD", "GSE155698")
    summ["epi_vs_fibro_caf_ratio"] = float(epi_s["caf_score"].median() / max(fb_s["caf_score"].median(), 1e-6)) if len(fb_s) else np.nan
    print("  PAAD SUMMARY:", summ, flush=True)
    return summ


if __name__ == "__main__":
    res = []
    for fn in [run_gse131907_luad, run_gse159115_kirc, run_gse155698_paad]:
        try:
            res.append(fn())
            gc.collect()
        except Exception as e:
            import traceback
            traceback.print_exc()
    pd.DataFrame(res).to_csv(os.path.join(OUT_DIR, "stage13_local_pancan_part3_summary.csv"), index=False)
    print("\nPart 3 done!", flush=True)
