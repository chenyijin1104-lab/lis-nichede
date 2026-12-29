import os, io, gzip, tarfile
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import stats
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

D_SP = r"./data_raw\nature_expansion_s7_10\spatial_ext"
BASE = r".\results"
OUT = os.path.join(BASE, "stage8_spatial_multiorgan")

u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
u4_up = [g for g in u4_up if g not in ECM_BAN]
u4_dn = [g for g in u4_dn if g not in ECM_BAN]
SEC10 = ["GDF15", "MMP7", "TNFRSF12A", "LAMC2", "IL32", "ICAM1", "ANXA1", "ANXA2", "ITGB6", "ITGAV"]

# ==================== 1. GSE287826 MULTI-CORE HUMAN LIVER MASH SPATIAL HEPATOCYTE TMA (CK8/18+) ====================
xl = os.path.join(D_SP, "GSE287826_Liver_WTA.xlsx")
sp_df = pd.read_excel(xl, sheet_name="SegmentProperties")
q3 = pd.read_excel(xl, sheet_name="Q3 Norm").set_index("TargetName")

# Map GSM series_matrix genotype (Healthy vs MASH) to Q3 Norm columns!
titles, gsms, geno, desc = [], [], [], []
with gzip.open(os.path.join(D_SP, "GSE287826_series_matrix.txt.gz"), "rt", errors="ignore") as f:
    for l in f:
        if l.startswith("!Sample_title"): titles = [x.strip('"') for x in l.strip().split("\t")[1:]]
        elif l.startswith("!Sample_geo_accession"): gsms = [x.strip('"') for x in l.strip().split("\t")[1:]]
        elif l.startswith("!Sample_description"): desc.append([x.strip('"') for x in l.strip().split("\t")[1:]])
        elif l.startswith("!Sample_characteristics_ch1"):
            vals = [x.strip('"') for x in l.strip().split("\t")[1:]]
            if any("genotype:" in v for v in vals): geno = vals

print("=== 1. GSE287826 HUMAN LIVER SPATIAL CK8/18+ HEPATOCYTE TMA (MASH vs HEALTHY) ===")
# Check mapping between series_matrix description / ROI label and Q3 Norm columns
roi_map = {}
for dline in desc:
    for i, v in enumerate(dline):
        if "TMA_NASH" in v:
            roi_map[v.replace(" | ", "|")] = geno[i].replace("genotype: ", "") if i < len(geno) else ""
print(f"  Matched TMA_NASH ROI descriptions to genotype: {len(roi_map)}/{q3.shape[1]}")
if len(roi_map) < 10:
    # Print first 5 descriptions & titles to align cleanly
    for dl in desc[:3]: print("  DESC sample:", dl[:5])
    print("  TITLES sample:", titles[:5], "| GENO sample:", geno[:5])
    print("  Q3 cols sample:", list(q3.columns[:5]))
    # Check if Q3 Norm columns order matches GSMs (excluding the 1 empty genotype control!)
    print("  n_gsm:", len(gsms), "n_nonempty_geno:", sum(1 for x in geno if x))
else:
    q3_log = np.log2(q3 + 1.0)
    cols_m = [c for c in q3_log.columns if roi_map.get(c) == "MASH"]
    cols_h = [c for c in q3_log.columns if roi_map.get(c) == "Healthy"]
    def zsig(df, ug, dg=None):
        u = [g for g in ug if g in df.index]
        sc = df.loc[u].sub(df.loc[u].mean(axis=1), axis=0).div(df.loc[u].std(axis=1).replace(0, np.nan), axis=0).mean(axis=0)
        if dg:
            d = [g for g in dg if g in df.index]
            if d: sc = sc - df.loc[d].sub(df.loc[d].mean(axis=1), axis=0).div(df.loc[d].std(axis=1).replace(0, np.nan), axis=0).mean(axis=0)
        return sc
    sc_att = zsig(q3_log[cols_m + cols_h], u4_up, u4_dn)
    sc_sec = zsig(q3_log[cols_m + cols_h], SEC10)
    y = [1]*len(cols_m) + [0]*len(cols_h)
    print(f"  Spatial CK8/18+ Hepatocyte Cores: MASH n={len(cols_m)} vs Healthy n={len(cols_h)}")
    print(f"    Attr4 (UP-DN): MASH med={sc_att[cols_m].median():+.3f} vs Healthy {sc_att[cols_h].median():+.3f} | AUROC={roc_auc_score(y, sc_att):.4f} (MW p={stats.mannwhitneyu(sc_att[cols_m], sc_att[cols_h]).pvalue:.2e})")
    print(f"    Sec10        : MASH med={sc_sec[cols_m].median():+.3f} vs Healthy {sc_sec[cols_h].median():+.3f} | AUROC={roc_auc_score(y, sc_sec):.4f} (MW p={stats.mannwhitneyu(sc_sec[cols_m], sc_sec[cols_h]).pvalue:.2e})")
    lfc = q3_log[cols_m].mean(axis=1) - q3_log[cols_h].mean(axis=1)
    iu, ou = lfc.index.intersection(u4_up), lfc.index.difference(u4_up)
    idn, odn = lfc.index.intersection(u4_dn), lfc.index.difference(u4_dn)
    print(f"    Gene-level MASH vs Healthy CK8/18+ Hep: 4-Org UP(n={len(iu)}) med={lfc.loc[iu].median():+.3f} (p={stats.mannwhitneyu(lfc.loc[iu], lfc.loc[ou]).pvalue:.2e}) | DN(n={len(idn)}) med={lfc.loc[idn].median():+.3f} (p={stats.mannwhitneyu(lfc.loc[idn], lfc.loc[odn]).pvalue:.2e})")

# ==================== 2. COMPOSITION-DECONFOUNDED (MacSGP RULE 5) LUNG IPF VISIUM (GSE285246, 9 SLIDES) ====================
# Inside EPITHELIAL-CONTAINING SPOTS ONLY (EPCAM+ or SFTPC/KRT8+ > median), test INTRINSIC epithelial shift (Epi_Attractor - Healthy_AT2) vs 1-hop neighbor Myofib_ECM!
SETS = {
    "Epi_Attractor": ["KRT7", "ITGB6", "ITGAV", "LAMC2", "CLDN1", "SOX4", "MMP7", "PMEPA1", "ANXA3", "PERP", "TSPAN15", "BACE2", "TNFRSF12A", "GDF15", "ANXA1", "ANXA2"],
    "Myofib_ECM": ["CTHRC1", "POSTN", "COL1A1", "COL1A2", "COL3A1", "FN1", "ACTA2", "TAGLN", "TIMP1", "FAP", "LUM", "DCN"],
    "Healthy_AT2": ["SFTPC", "SFTPB", "SFTPA1", "SFTPA2", "ABCA3", "NAPSA", "NKX2-1", "LAMP3", "SELENBP1"],
    "Basaloid_KRT17": ["KRT17", "TP63", "KRT5", "SOX4", "ITGB6", "LAMC2", "MMP7", "GDF15"],
    "Epi_Pan": ["EPCAM", "KRT8", "KRT18", "CDH1"],
}
print("\n=== 2. COMPOSITION-DECONFOUNDED LUNG IPF VISIUM (GSE285246, INTRINSIC STATE SHIFT: Epi_Attractor - Healthy_AT2 vs 1-HOP Myofib_ECM) ===")
lrows = []
with tarfile.open(os.path.join(D_SP, "GSE285246_Lung_IPF_Spatial_RAW.tar")) as tf:
    names = tf.getnames()
    for mn in sorted([n for n in names if n.endswith("_matrix.mtx.gz")]):
        pref = mn.replace("_matrix.mtx.gz", "")
        pos_cand = [n for n in names if n.startswith(pref) and "tissue_positions" in n]
        if not pos_cand: continue
        gsm = os.path.basename(pref).split("_")[0]
        bcs = gzip.decompress(tf.extractfile(pref + "_barcodes.tsv.gz").read()).decode("utf-8").splitlines()
        feats = [l.split("\t")[1] if "\t" in l else l for l in gzip.decompress(tf.extractfile(pref + "_features.tsv.gz").read()).decode("utf-8").splitlines()]
        pos_raw = gzip.decompress(tf.extractfile(pos_cand[0]).read()).decode("utf-8")
        if pos_raw.splitlines()[0].startswith("barcode"):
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
        f2i = {}
        for i, g in enumerate(feats): f2i.setdefault(g, []).append(i)
        sc = {k: np.log2(mat[[i for g in gs for i in f2i.get(g, [])], :].toarray().astype(np.float64) / np.maximum(tot, 1.0)[None, :] * 1e4 + 1.0).mean(axis=0) for k, gs in SETS.items()}
        sdf = pd.DataFrame(sc)
        coords = np.column_stack([pos_t["array_row"].values * np.sqrt(3.0), pos_t["array_col"].values.astype(float)])
        nbrs = cKDTree(coords).query_ball_point(coords, r=2.25)
        nbr_fib = np.array([sdf["Myofib_ECM"].values[[j for j in nl if j != i]].mean() if len(nl) > 1 else np.nan for i, nl in enumerate(nbrs)])
        # Intrinsic epithelial state ratio (z(Epi_Attractor) - z(Healthy_AT2)) inside EPCAM/KRT8+ epithelial spots (top 60% Epi_Pan)!
        epi_mask = (~np.isnan(nbr_fib)) & (sdf["Epi_Pan"].values >= np.quantile(sdf["Epi_Pan"].values, 0.40))
        z_att = (sdf["Epi_Attractor"] - sdf["Epi_Attractor"].mean()) / sdf["Epi_Attractor"].std()
        z_at2 = (sdf["Healthy_AT2"] - sdf["Healthy_AT2"].mean()) / sdf["Healthy_AT2"].std()
        z_bas = (sdf["Basaloid_KRT17"] - sdf["Basaloid_KRT17"].mean()) / sdf["Basaloid_KRT17"].std()
        shift_att = (z_att - z_at2).values
        shift_bas = (z_bas - z_at2).values
        r_all = stats.spearmanr(shift_att[~np.isnan(nbr_fib)], nbr_fib[~np.isnan(nbr_fib)]).statistic
        r_epi = stats.spearmanr(shift_att[epi_mask], nbr_fib[epi_mask]).statistic
        r_bas = stats.spearmanr(shift_bas[epi_mask], nbr_fib[epi_mask]).statistic
        r_krt17 = stats.spearmanr(sdf["Basaloid_KRT17"].values[epi_mask], nbr_fib[epi_mask]).statistic
        lrows.append({"gsm": gsm, "slide": os.path.basename(pref), "n_epi_spots": int(epi_mask.sum()),
                      "shift_AttrMinusAT2_all": round(r_all, 4), "shift_AttrMinusAT2_EpiOnly": round(r_epi, 4),
                      "shift_BasMinusAT2_EpiOnly": round(r_bas, 4), "raw_Basaloid_EpiOnly": round(r_krt17, 4)})
ldf = pd.DataFrame(lrows)
print(ldf.to_string(index=False))
ldf.to_csv(os.path.join(OUT, "lung_ipf_gse285246_deconfounded_shift.csv"), index=False)
for c in ["shift_AttrMinusAT2_EpiOnly", "shift_BasMinusAT2_EpiOnly", "raw_Basaloid_EpiOnly"]:
    print(f"  {c:28s}: med={ldf[c].median():+.4f} (pos={(ldf[c]>0).sum()}/{len(ldf)}, Wilcox p={stats.wilcoxon(ldf[c]).pvalue:.4f})")
