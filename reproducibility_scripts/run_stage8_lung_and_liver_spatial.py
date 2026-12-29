import os, io, gzip, tarfile, re
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp
from scipy import stats
from scipy.spatial import cKDTree

D = r"./data_raw\nature_expansion_s7_10\spatial_ext"
BASE = r".\results"
OUT = os.path.join(BASE, "stage8_spatial_multiorgan")
os.makedirs(OUT, exist_ok=True)

# Strictly DISJOINT gene sets (Section 10 Rule 2: ZERO overlap!)
SETS = {
    "Epi_Attractor": ["KRT7", "ITGB6", "ITGAV", "LAMC2", "CLDN1", "SOX4", "MMP7", "PMEPA1", "ANXA3", "PERP", "TSPAN15", "BACE2", "TNFRSF12A", "GDF15", "ANXA1", "ANXA2"],
    "Epi_StrictNoStrom": ["KRT7", "ITGB6", "LAMC2", "CLDN1", "MMP7", "PERP", "TSPAN15", "BACE2"],
    "Myofib_ECM": ["CTHRC1", "POSTN", "COL1A1", "COL1A2", "COL3A1", "FN1", "ACTA2", "TAGLN", "TIMP1", "FAP", "LUM", "DCN"],
    "Healthy_AT2": ["SFTPC", "SFTPB", "SFTPA1", "SFTPA2", "ABCA3", "NAPSA", "NKX2-1", "LAMP3", "SELENBP1"],
}
all_g = SETS["Epi_Attractor"] + SETS["Myofib_ECM"] + SETS["Healthy_AT2"]
assert len(all_g) == len(set(all_g)), "Overlap!"

# ==================== 1. LUNG IPF 2D VISIUM (GSE285246, ALL SLIDES) ====================
# Parse slide metadata from both GPL series_matrix files
smeta = {}
for fn in ["GSE285246-GPL20795_series_matrix.txt.gz", "GSE285246-GPL28038_series_matrix.txt.gz"]:
    fp = os.path.join(D, fn)
    if not os.path.exists(fp): continue
    titles, gsms, chars = [], [], []
    with gzip.open(fp, "rt", errors="ignore") as f:
        for l in f:
            if l.startswith("!Sample_title"): titles = [x.strip('"') for x in l.strip().split("\t")[1:]]
            elif l.startswith("!Sample_geo_accession"): gsms = [x.strip('"') for x in l.strip().split("\t")[1:]]
            elif l.startswith("!Sample_characteristics_ch1"): chars.append([x.strip('"') for x in l.strip().split("\t")[1:]])
    for i, g in enumerate(gsms):
        smeta[g] = {"gsm": g, "title": titles[i] if i < len(titles) else g}
        for c in chars:
            if i < len(c) and ": " in c[i]:
                k, v = c[i].split(": ", 1)
                smeta[g][k.strip().lower()] = v.strip()

print(f"=== 1. LUNG IPF VISIUM 2D SPATIAL COLOCALIZATION (GSE285246, n_gsm={len(smeta)}) ===", flush=True)
rows = []
band_rows = []
with tarfile.open(os.path.join(D, "GSE285246_Lung_IPF_Spatial_RAW.tar")) as tf:
    names = tf.getnames()
    mtx_names = sorted([n for n in names if n.endswith("_matrix.mtx.gz")])
    for mn in mtx_names:
        pref = mn.replace("_matrix.mtx.gz", "")
        gsm = os.path.basename(pref).split("_")[0]
        title = smeta.get(gsm, {}).get("title", os.path.basename(pref))
        cond = next((v for k, v in smeta.get(gsm, {}).items() if "disease" in k or "diagnosis" in k or "condition" in k), "IPF_or_Ctrl")

        bcs = gzip.decompress(tf.extractfile(pref + "_barcodes.tsv.gz").read()).decode("utf-8").splitlines()
        feats = [l.split("\t")[1] if "\t" in l else l for l in gzip.decompress(tf.extractfile(pref + "_features.tsv.gz").read()).decode("utf-8").splitlines()]
        pos_cand = [n for n in names if n.startswith(pref) and "tissue_positions" in n]
        if not pos_cand:
            continue
        pos_raw = gzip.decompress(tf.extractfile(pos_cand[0]).read()).decode("utf-8")
        # Detect header vs no-header tissue_positions
        first_l = pos_raw.splitlines()[0]
        if first_l.startswith("barcode"):
            pos = pd.read_csv(io.StringIO(pos_raw))
            pos.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]
        else:
            pos = pd.read_csv(io.StringIO(pos_raw), header=None, names=["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"])
        pos = pos.set_index("barcode").reindex(bcs)
        in_tis = (pos["in_tissue"].fillna(0).values == 1)

        mat = sio.mmread(io.BytesIO(gzip.decompress(tf.extractfile(mn).read()))).tocsc()[:, in_tis]
        pos_t = pos.loc[in_tis].copy()
        tot = np.asarray(mat.sum(axis=0)).ravel().astype(np.float64)
        keep = tot >= 300
        mat = mat[:, keep]; pos_t = pos_t.iloc[keep].copy(); tot = tot[keep]
        n_sp = mat.shape[1]
        if n_sp < 100: continue

        f2i = {}
        for i, g in enumerate(feats): f2i.setdefault(g, []).append(i)
        scores = {}
        for k, gs in SETS.items():
            idxs = [i for g in gs for i in f2i.get(g, [])]
            sub = mat[idxs, :].toarray().astype(np.float64)
            scores[k] = np.log2(sub / np.maximum(tot, 1.0)[None, :] * 1e4 + 1.0).mean(axis=0)
        sdf = pd.DataFrame(scores)

        # Exact 2D 1-hop Visium hex neighbor graph (excluding self!)
        coords = np.column_stack([pos_t["array_row"].values * np.sqrt(3.0), pos_t["array_col"].values.astype(float)])
        nbrs = cKDTree(coords).query_ball_point(coords, r=2.25)
        nbr_fib = np.array([sdf["Myofib_ECM"].values[[j for j in nl if j != i]].mean() if len(nl) > 1 else np.nan for i, nl in enumerate(nbrs)])
        val = ~np.isnan(nbr_fib)

        r_same = stats.spearmanr(sdf["Epi_Attractor"], sdf["Myofib_ECM"]).statistic
        r_st_same = stats.spearmanr(sdf["Epi_StrictNoStrom"], sdf["Myofib_ECM"]).statistic
        r_at2_same = stats.spearmanr(sdf["Healthy_AT2"], sdf["Myofib_ECM"]).statistic
        r_1hop = stats.spearmanr(sdf["Epi_Attractor"].values[val], nbr_fib[val]).statistic
        r_st_1hop = stats.spearmanr(sdf["Epi_StrictNoStrom"].values[val], nbr_fib[val]).statistic
        r_at2_1hop = stats.spearmanr(sdf["Healthy_AT2"].values[val], nbr_fib[val]).statistic

        # Fibrotic core boundary-band gradient (d=0, 1, 2, >=3 hops)
        fib_core = sdf["Myofib_ECM"].values >= np.quantile(sdf["Myofib_ECM"].values, 0.85)
        dhop = np.full(n_sp, 99, dtype=np.int32); dhop[fib_core] = 0
        front = list(np.where(fib_core)[0])
        for d in (1, 2, 3):
            nxt = []
            for u in front:
                for v in nbrs[u]:
                    if dhop[v] == 99: dhop[v] = d; nxt.append(v)
            front = nxt
        for dl, msk in [("d0_FibFoci", dhop == 0), ("d1_100um", dhop == 1), ("d2_200um", dhop == 2), ("d3plus_Alveoli", dhop >= 3)]:
            if msk.sum() > 0:
                band_rows.append({"gsm": gsm, "title": title, "cond": cond, "band": dl,
                                  "Epi_Attractor": float(sdf["Epi_Attractor"].values[msk].mean()),
                                  "Epi_StrictNoStrom": float(sdf["Epi_StrictNoStrom"].values[msk].mean()),
                                  "Healthy_AT2": float(sdf["Healthy_AT2"].values[msk].mean()),
                                  "Myofib_ECM": float(sdf["Myofib_ECM"].values[msk].mean())})

        rows.append({
            "gsm": gsm, "title": title, "cond": cond, "n_spots": n_sp,
            "same_EpiAttr": round(r_same, 4), "same_StrictEpi": round(r_st_same, 4), "same_HealthyAT2": round(r_at2_same, 4),
            "hop1_EpiAttr": round(r_1hop, 4), "hop1_StrictEpi": round(r_st_1hop, 4), "hop1_HealthyAT2": round(r_at2_1hop, 4),
        })

rdf = pd.DataFrame(rows)
bdf = pd.DataFrame(band_rows)
rdf.to_csv(os.path.join(OUT, "lung_ipf_gse285246_2d_spatial_coloc.csv"), index=False)
bdf.to_csv(os.path.join(OUT, "lung_ipf_gse285246_boundary_bands.csv"), index=False)
print(rdf.to_string(index=False))
if len(rdf) >= 4:
    w_attr = stats.wilcoxon(rdf["hop1_EpiAttr"]).pvalue
    w_str = stats.wilcoxon(rdf["hop1_StrictEpi"]).pvalue
    w_diff = stats.wilcoxon(rdf["hop1_EpiAttr"], rdf["hop1_HealthyAT2"]).pvalue
    print(f"\n  SLIDE-LEVEL CONSERVATIVE INFERENCE (n={len(rdf)} LUNG SECTIONS):")
    print(f"    1-hop Epi_Attractor vs Myofib_ECM : med={rdf['hop1_EpiAttr'].median():+.4f} (pos={(rdf['hop1_EpiAttr']>0).sum()}/{len(rdf)}, Wilcox p={w_attr:.4e})")
    print(f"    1-hop StrictEpiOnly vs Myofib_ECM : med={rdf['hop1_StrictEpi'].median():+.4f} (pos={(rdf['hop1_StrictEpi']>0).sum()}/{len(rdf)}, Wilcox p={w_str:.4e})")
    print(f"    1-hop Healthy_AT2   vs Myofib_ECM : med={rdf['hop1_HealthyAT2'].median():+.4f} (neg={(rdf['hop1_HealthyAT2']<0).sum()}/{len(rdf)})")
    print(f"    Paired Delta (Attr vs HealthyAT2) : med={(rdf['hop1_EpiAttr']-rdf['hop1_HealthyAT2']).median():+.4f} (paired Wilcox p={w_diff:.4e})")
print("\n  LUNG IPF FIBROBLASTIC FOCI -> ALVEOLI 2D BOUNDARY-BAND GRADIENT (MEAN ACROSS SECTIONS):")
print(bdf.groupby("band")[["Epi_Attractor", "Epi_StrictNoStrom", "Healthy_AT2", "Myofib_ECM"]].mean().loc[["d0_FibFoci", "d1_100um", "d2_200um", "d3plus_Alveoli"]].round(4).to_string())

# ==================== 2. MULTI-DONOR LIVER MASH SPATIAL HEPATOCYTE TMA (GSE287826, CK8/18+) ====================
print("\n=== 2. MULTI-CORE HUMAN LIVER MASH SPATIAL HEPATOCYTE GeoMx TMA (GSE287826, CK8/18+) ===", flush=True)
xl = os.path.join(D, "GSE287826_Liver_WTA.xlsx")
sp_df = pd.read_excel(xl, sheet_name="SegmentProperties")
q3 = pd.read_excel(xl, sheet_name="Q3 Norm").set_index("TargetName")
# Parse genotype from GSE287826 series_matrix
t287, g287, c287 = [], [], []
with gzip.open(os.path.join(D, "GSE287826_series_matrix.txt.gz"), "rt", errors="ignore") as f:
    for l in f:
        if l.startswith("!Sample_title"): t287 = [x.strip('"') for x in l.strip().split("\t")[1:]]
        elif l.startswith("!Sample_geo_accession"): g287 = [x.strip('"') for x in l.strip().split("\t")[1:]]
        elif l.startswith("!Sample_characteristics_ch1"):
            vals = [x.strip('"') for x in l.strip().split("\t")[1:]]
            if any("genotype:" in v for v in vals): c287 = vals
print("  Q3 Norm shape:", q3.shape, "| Sample cols[:5]:", list(q3.columns[:5]))
print("  SegmentProperties cols:", list(sp_df.columns))
# Match SegmentProperties to genotype if condition column exists in SegmentProperties
for c in sp_df.columns:
    if sp_df[c].nunique() <= 10:
        print(f"  sp[{c}]:", sp_df[c].value_counts().to_dict())
