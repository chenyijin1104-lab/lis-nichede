"""Fixed GSE159115 KIRC (ccRCC vs Benign Adjacent Kidney, with paired patient IDs!)."""
import gzip
import io
import os
import sys
import tarfile
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, os.path.join(".", "scripts"))
from stage13_local_pancancer_part3 import RAW_DIR, OUT_DIR, TRACK_GENES, score_donor_pb, summarize_cohort

f_sm = os.path.join(RAW_DIR, "GSE159115_series_matrix.txt.gz")
f_tar = os.path.join(RAW_DIR, "GSE159115_RAW.tar")
gsms, pats, tissues, subtypes = [], [], [], []
with gzip.open(f_sm, "rt", encoding="utf-8", errors="ignore") as f:
    for line in f:
        if line.startswith("!Sample_geo_accession"):
            gsms = [x.strip('"') for x in line.strip().split("\t")[1:]]
        elif line.startswith("!Sample_characteristics_ch1"):
            vals = [x.strip('"') for x in line.strip().split("\t")[1:]]
            if vals and vals[0].startswith("individual:"):
                pats = [v.replace("individual:", "").strip() for v in vals]
            elif vals and vals[0].startswith("tissue:"):
                tissues = [v.replace("tissue:", "").strip() for v in vals]
            elif vals and vals[0].startswith("tumor subtype:"):
                subtypes = [v.replace("tumor subtype:", "").strip() for v in vals]

gsm_info = {}
for g, p, t, s in zip(gsms, pats, tissues, subtypes):
    if "benign" in t.lower():
        grp = "Normal"
    elif "tumor" in t.lower() and "chromophobe" not in s.lower():
        grp = "Tumor"
    else:
        grp = "Other"
    gsm_info[g] = (p, grp, t, s)
print("KIRC GSM map:", {k: v[:2] for k, v in gsm_info.items()})

rows_pb, libs, meta_rows = {}, {}, {}
with tarfile.open(f_tar, "r") as tf:
    for mem in [m for m in tf.getmembers() if m.name.endswith(".h5")]:
        gsm = os.path.basename(mem.name).split("_")[0]
        if gsm not in gsm_info:
            continue
        pat, grp, _, _ = gsm_info[gsm]
        if grp not in ("Tumor", "Normal"):
            continue
        raw_b = tf.extractfile(mem).read()
        with h5py.File(io.BytesIO(raw_b), "r") as hf:
            gn = list(hf.keys())[0]
            g = hf[gn]
            genes = [x.decode("utf-8").upper() if isinstance(x, bytes) else str(x).upper() for x in (g["features"]["name"][:] if "features" in g else g["gene_names"][:])]
            mat = sparse.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g["shape"][:]))
        gmap = {gn_s: i for i, gn_s in enumerate(genes)}
        epi_pos = [gmap[x] for x in ["EPCAM", "PAX8", "CA9", "SLC34A1", "CUBN", "KRT8", "KRT18"] if x in gmap]
        non_epi = [gmap[x] for x in ["COL1A1", "DCN", "LUM", "PTPRC", "PECAM1"] if x in gmap]
        epi_sum = np.asarray(mat[epi_pos, :].sum(axis=0)).ravel()
        non_sum = np.asarray(mat[non_epi, :].sum(axis=0)).ravel()
        tot_umi = np.asarray(mat.sum(axis=0)).ravel()
        epi_idx = np.where((tot_umi >= 500) & (epi_sum >= 2) & (non_sum == 0))[0]
        if len(epi_idx) >= 20:
            sub = mat[:, epi_idx]
            key = f"Epithelial|{gsm}|{pat}|{grp}"
            libs[key] = float(sub.sum())
            rows_pb[key] = {gn_s: float(sub[gmap[gn_s], :].sum()) for gn_s in TRACK_GENES if gn_s in gmap}
            meta_rows[key] = {"n_cells": len(epi_idx), "cell_compartment": "Epithelial", "patient_id": pat, "group": grp}
        fb_pos = [gmap[x] for x in ["COL1A1", "DCN", "LUM"] if x in gmap]
        fb_sum = np.asarray(mat[fb_pos, :].sum(axis=0)).ravel()
        fb_idx = np.where((tot_umi >= 500) & (fb_sum >= 2) & (epi_sum == 0))[0]
        if len(fb_idx) >= 15:
            sub = mat[:, fb_idx]
            key = f"Fibroblast|{gsm}|{pat}|{grp}"
            libs[key] = float(sub.sum())
            rows_pb[key] = {gn_s: float(sub[gmap[gn_s], :].sum()) for gn_s in TRACK_GENES if gn_s in gmap}
            meta_rows[key] = {"n_cells": len(fb_idx), "cell_compartment": "Fibroblast", "patient_id": pat, "group": grp}

pb_df = pd.DataFrame.from_dict(rows_pb, orient="index").fillna(0.0)
scores = score_donor_pb(pb_df, pd.Series(libs)).join(pd.DataFrame.from_dict(meta_rows, orient="index"))
scores.to_csv(os.path.join(OUT_DIR, "GSE159115_KIRC_donor_scores.csv"))
epi_s = scores[scores["cell_compartment"] == "Epithelial"]
fb_s = scores[scores["cell_compartment"] == "Fibroblast"]
summ = summarize_cohort(epi_s, "KIRC", "GSE159115")
summ["epi_vs_fibro_caf_ratio"] = float(epi_s["caf_score"].median() / max(fb_s["caf_score"].median(), 1e-6)) if len(fb_s) else np.nan
print("\nKIRC SUMMARY:", summ)
