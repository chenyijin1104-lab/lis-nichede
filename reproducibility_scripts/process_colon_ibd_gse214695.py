import os
import io
import re
import gzip
import tarfile
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import stats

TAR_PATH = r"./data_raw\stage5_expansion\GSE214695_RAW.tar"
ANN_PATH = r"./data_raw\stage5_expansion\GSE214695_cell_annotation.csv.gz"
BASE = r".\results"
OUT_DIR = os.path.join(BASE, "colon_ibd_gse214695")
os.makedirs(OUT_DIR, exist_ok=True)

ann = pd.read_csv(ANN_PATH)
ann["sample_clean"] = ann["sample"].str.replace("-", "", regex=False)
ann["cond"] = ann["sample_clean"].str.extract(r"^(HC|UC|CD)")
print(f"Loaded annotations: {len(ann):,} cells across {ann['sample_clean'].nunique()} donors", flush=True)

# Map author subclusters into clean lineage/state buckets (will verify CASSIA purity below!)
def map_state(a):
    if a in {"Colonocyte 1", "Colonocyte 2"}:
        return "Mature_Colonocyte"
    if a == "Inflammatory colonocyte":
        return "Inflam_Colonocyte"
    if a == "Laminin colonocytes":
        return "Laminin_Colonocyte"
    if a in {"PLCG2 colonocytes", "Epithelium Ribhi", "Cycling TA", "BEST4 OTOP2"}:
        return "Other_Colonocyte"
    if a in {"Goblet", "Mature goblet", "Secretory progenitor", "Tuft cells", "Paneth-like", "Enteroendocrine"}:
        return "Secretory_Epi"
    if a in {"Inflammatory fibroblasts", "Myofibroblasts", "Fibroblasts Ribhi", "MT fibroblasts", "IER fibroblasts", "S1", "S1.2", "S1 Ribhi", "S2a", "S2b", "S3"}:
        return "Fibroblast"
    if a in {"IDA macrophage", "M0", "M0_Ribhi", "M1 ACOD1", "M1 CXCL5", "M2", "M2.2", "Inflammatory monocytes"}:
        return "Macrophage"
    return "Other"

ann["state_group"] = ann["annotation"].map(map_state)
ann_lookup = {}
for s, sub in ann.groupby("sample_clean"):
    ann_lookup[s] = dict(zip(sub["cell_id"], sub["state_group"]))

# Aggregate donor x state_group pseudobulk directly from GSE214695_RAW.tar (zero extra disk bloat)
pb_counts = {}
n_cells_rows = []
genes_ref = None

with tarfile.open(TAR_PATH, "r") as tf:
    members = tf.getnames()
    prefixes = sorted(set(re.sub(r"_(barcodes\.tsv|features\.tsv|matrix\.mtx)\.gz$", "", m) for m in members))
    for pref in prefixes:
        m = re.search(r"_(HC|UC|CD)-?(\d+)$", pref)
        if not m:
            continue
        sid = f"{m.group(1)}{m.group(2)}"
        cond = m.group(1)
        b_bytes = gzip.decompress(tf.extractfile(f"{pref}_barcodes.tsv.gz").read()).decode("utf-8").splitlines()
        f_bytes = gzip.decompress(tf.extractfile(f"{pref}_features.tsv.gz").read()).decode("utf-8").splitlines()
        genes = [l.split("\t")[1] if "\t" in l else l for l in f_bytes]
        if genes_ref is None:
            genes_ref = genes
        mat = sio.mmread(io.BytesIO(gzip.decompress(tf.extractfile(f"{pref}_matrix.mtx.gz").read()))).tocsc()
        lu = ann_lookup.get(sid, {})
        bc_states = [lu.get(b, "Unannotated") for b in b_bytes]
        st_arr = np.array(bc_states)
        rec = {"donor": sid, "condition": cond}
        for grp in ["Mature_Colonocyte", "Inflam_Colonocyte", "Laminin_Colonocyte", "Other_Colonocyte", "Fibroblast", "Macrophage"]:
            idx = np.where(st_arr == grp)[0]
            rec[grp] = int(len(idx))
            if len(idx) > 0:
                pb_counts[f"{sid}__{grp}"] = np.asarray(mat[:, idx].sum(axis=1)).ravel().astype(np.float64)
        # Also compute All_Colonocyte (Mature + Inflam + Laminin + Other_Colonocyte) for unbiased donor contrast!
        idx_all = np.where(np.isin(st_arr, ["Mature_Colonocyte", "Inflam_Colonocyte", "Laminin_Colonocyte", "Other_Colonocyte"]))[0]
        rec["All_Colonocyte"] = int(len(idx_all))
        if len(idx_all) > 0:
            pb_counts[f"{sid}__All_Colonocyte"] = np.asarray(mat[:, idx_all].sum(axis=1)).ravel().astype(np.float64)
        n_cells_rows.append(rec)
        print(f"  {sid:4s} ({cond}): AllCol={rec['All_Colonocyte']:4d} | Mature={rec['Mature_Colonocyte']:3d} Inflam={rec['Inflam_Colonocyte']:3d} Laminin={rec['Laminin_Colonocyte']:3d} | Fib={rec['Fibroblast']:3d} Mac={rec['Macrophage']:3d}", flush=True)

qc_df = pd.DataFrame(n_cells_rows).sort_values(["condition", "donor"])
qc_df.to_csv(os.path.join(OUT_DIR, "colon_gse214695_donor_qc.csv"), index=False)

pb_df = pd.DataFrame(pb_counts, index=genes_ref)
pb_df = pb_df.groupby(level=0).sum()  # collapse any duplicate gene symbols
pb_df.to_parquet(os.path.join(OUT_DIR, "colon_gse214695_pb_counts.parquet"))

# CASSIA Lineage Purity Audit (Positive epithelial EPCAM/KRT8/KRT18/CDH1 vs Negative PTPRC/COL1A1/PECAM1)
cpm = pb_df.div(np.maximum(pb_df.sum(axis=0), 1.0), axis=1) * 1e6
log_cpm = np.log2(cpm + 1.0)
print("\n=== CASSIA PURITY AUDIT (MEAN CPM BY STATE GROUP) ===")
chk_genes = [g for g in ["EPCAM", "KRT8", "KRT18", "CDH1", "CA1", "CA2", "SLC26A3", "LAMC2", "ITGB6", "ITGAV", "SOX4", "KRT7", "ANXA1", "ANXA2", "MMP7", "GDF15", "SELENBP1", "COL1A1", "DCN", "PTPRC", "C1QA"] if g in cpm.index]
grp_means = {}
for grp in ["Mature_Colonocyte", "Inflam_Colonocyte", "Laminin_Colonocyte", "Fibroblast", "Macrophage"]:
    cols = [c for c in cpm.columns if c.endswith(f"__{grp}") and pb_df[c].sum() >= 50000]
    grp_means[grp] = cpm.loc[chk_genes, cols].mean(axis=1)
print(pd.DataFrame(grp_means).round(1).to_string())

# Compute Donor-Level LFCs (keep donors with >= 20 cells per state!)
def state_lfc(grp_a, grp_b, conds_a=None, conds_b=None, min_cells=20):
    ca = [f"{r['donor']}__{grp_a}" for _, r in qc_df.iterrows() if r[grp_a] >= min_cells and (conds_a is None or r["condition"] in conds_a)]
    cb = [f"{r['donor']}__{grp_b}" for _, r in qc_df.iterrows() if r[grp_b] >= min_cells and (conds_b is None or r["condition"] in conds_b)]
    ca = [c for c in ca if c in log_cpm.columns]
    cb = [c for c in cb if c in log_cpm.columns]
    return log_cpm[ca].mean(axis=1) - log_cpm[cb].mean(axis=1), len(ca), len(cb)

lfc_infl, na1, nb1 = state_lfc("Inflam_Colonocyte", "Mature_Colonocyte", {"UC", "CD"}, {"HC"})
lfc_lam, na2, nb2 = state_lfc("Laminin_Colonocyte", "Mature_Colonocyte", {"UC", "CD"}, {"HC"})
lfc_all_ibd, na3, nb3 = state_lfc("All_Colonocyte", "All_Colonocyte", {"UC", "CD"}, {"HC"})
lfc_fib_ibd, na4, nb4 = state_lfc("Fibroblast", "Fibroblast", {"UC", "CD"}, {"HC"})
lfc_mac_ibd, na5, nb5 = state_lfc("Macrophage", "Macrophage", {"UC", "CD"}, {"HC"})

col_df = pd.DataFrame({
    "Colon_InflamCol_vs_Mature": lfc_infl,
    "Colon_LamininCol_vs_Mature": lfc_lam,
    "Colon_AllCol_IBD_vs_HC": lfc_all_ibd,
    "Colon_Fib_IBD_vs_HC": lfc_fib_ibd,
    "Colon_Mac_IBD_vs_HC": lfc_mac_ibd,
})
col_df.to_csv(os.path.join(OUT_DIR, "colon_ibd_state_lfcs.csv"))

# Cross-organ convergence against Liver Hep_C6, Kidney aPT, Lung KRT17+, and Heart Failing CM!
mal = pd.read_csv(os.path.join(BASE, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
comb = mal.join(col_df, how="inner")
print(f"\n=== 4TH EPITHELIAL ORGAN CONVERGENCE: COLON IBD (n={na1}v{nb1} Inflam, {na2}v{nb2} Laminin, {na3}v{nb3} AllCol) ===")
for c_col in ["Colon_InflamCol_vs_Mature", "Colon_LamininCol_vs_Mature", "Colon_AllCol_IBD_vs_HC", "Colon_Fib_IBD_vs_HC", "Colon_Mac_IBD_vs_HC"]:
    print(f"\n  --- {c_col} ---")
    for ref_col in ["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos", "Lung_TransAT2", "Heart_FailingCM"]:
        sub = comb[[c_col, ref_col]].dropna()
        r_all, p_all = stats.spearmanr(sub[c_col], sub[ref_col])
        sub_hi = sub[(sub[c_col].abs() > 1.0) & (sub[ref_col].abs() > 1.0)]
        r_hi = stats.spearmanr(sub_hi[c_col], sub_hi[ref_col]).statistic if len(sub_hi) >= 20 else np.nan
        sm = (sub_hi[c_col] * sub_hi[ref_col] > 0).mean() * 100 if len(sub_hi) >= 20 else np.nan
        print(f"    vs {ref_col:16s} | ALL (n={len(sub):5d}): rho={r_all:+.4f} (p={p_all:.1e}) | |LFC|>1 (n={len(sub_hi):4d}): rho={r_hi:+.4f}, same-sign={sm:5.1f}%")

# Check the 80-gene 3-Organ Epithelial Attractor inside Colon IBD!
core3 = mal[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos"]].dropna()
a_up = core3[(core3["Liver_HepC6"] > 1.0) & (core3["Kidney_aPT"] > 1.0) & (core3["Lung_KRT17pos"] > 0.2)].index
a_dn = core3[(core3["Liver_HepC6"] < -0.5) & (core3["Kidney_aPT"] < -0.5) & (core3["Lung_KRT17pos"] < -0.1)].index
print("\n=== 3-ORGAN ATTRACTOR GENE-SET VALIDATION IN 4TH ORGAN (COLON IBD) ===")
for c_col in ["Colon_InflamCol_vs_Mature", "Colon_LamininCol_vs_Mature", "Colon_AllCol_IBD_vs_HC"]:
    iu, ou = col_df.index.intersection(a_up), col_df.index.difference(a_up)
    idn, odn = col_df.index.intersection(a_dn), col_df.index.difference(a_dn)
    pu = stats.mannwhitneyu(col_df.loc[iu, c_col], col_df.loc[ou, c_col]).pvalue
    pdn = stats.mannwhitneyu(col_df.loc[idn, c_col], col_df.loc[odn, c_col]).pvalue
    print(f"  {c_col:27s} | UP (n={len(iu)}): med={col_df.loc[iu, c_col].median():+.3f} (p={pu:.2e}) | DN (n={len(idn)}): med={col_df.loc[idn, c_col].median():+.3f} (p={pdn:.2e})")
