import os, glob, gzip, time, sys
import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
sys.path.insert(0, os.path.join(WS, "lis_nichede"))
from lis_nichede.spatial import compute_nearest_distances

OUT = os.path.join(WS, "results", "stage17_v42_verified_repairs")
os.makedirs(OUT, exist_ok=True)
attr_df = pd.read_csv(os.path.join(WS, "results", "stage15_v31_repairs", "universal_4organ_epi_attractor_74genes.csv"))
UP58 = set(attr_df[attr_df["direction"] == "UP_58"].iloc[:, 0].astype(str).str.strip())

# =========================================================================
# 1. GSE286184: Deduplicated 18-biopsy NON-CIRCULAR canonical benchmark
# =========================================================================
D28 = r"./data_raw\stage16_upgrade3_spatial\GSE286184"
pfiles = sorted(glob.glob(os.path.join(D28, "*_transcripts.parquet.gz")))
f0 = pd.read_csv(pfiles[0].replace("_transcripts.parquet.gz", "_features.tsv.gz"), sep="\t", header=None)
real_genes = [str(g).strip() for g in (f0[1] if f0.shape[1] > 1 else f0[0]).tolist()
              if not any(str(g).startswith(p) for p in ("NegControl", "BLANK", "Deprecated", "Unassigned", "antisense"))]
g2i = {g: i for i, g in enumerate(real_genes)}
N_G = len(real_genes)
PT_M = [g for g in ("LRP2", "CUBN", "SLC34A1", "SLC5A12", "ALDOB", "AQP1", "GPX3", "PDZK1") if g in g2i]
FB_M = [g for g in ("COL1A1", "COL1A2", "COL3A1", "POSTN", "PDGFRB", "FN1", "ACTA2", "DCN", "LUM", "FAP") if g in g2i]
IM_M = [g for g in ("PTPRC", "CD68", "CD163", "CD3E", "C1QA", "LYZ", "MS4A1", "CD14") if g in g2i]

seen_sig = set()
nf, ff, nt, ft, nn, fn, ef, ff_m, en, fn_m = [], [], [], [], [], [], [], [], [], []
qc_cells_18 = qc_mols_18 = qc_nuc_18 = 0
t_ram_nuc = t_ram_lis = 0.0
used_b = []

for pf in pfiles:
    pref = pf.replace("_transcripts.parquet.gz", "")
    bid = os.path.basename(pref)
    cells = pd.read_csv(pref + "_cells.csv.gz")
    sig = (len(cells), round(float(cells["x_centroid"].sum()), 1), round(float(cells["y_centroid"].sum()), 1))
    if sig in seen_sig:
        print(f"  [DEDUP] Skipping byte-identical duplicate biopsy: {bid}")
        continue
    seen_sig.add(sig)
    tp = pd.read_parquet(gzip.open(pf, "rb"), columns=["cell_id", "overlaps_nucleus", "feature_name", "qv", "nucleus_distance"])
    tp = tp[(tp["qv"] >= 20.0) & (tp["cell_id"] != "UNASSIGNED") & (tp["feature_name"].isin(g2i))]
    cids = cells["cell_id"].astype(str).values
    c2i = {c: i for i, c in enumerate(cids)}
    tp_ci = tp["cell_id"].astype(str).map(c2i)
    ok = tp_ci.notna().values
    ci = tp_ci.values[ok].astype(np.int32)
    gi = tp["feature_name"].map(g2i).values[ok].astype(np.int32)
    is_nuc = (tp["overlaps_nucleus"].values[ok] == 1)
    is_trim = is_nuc | (tp["nucleus_distance"].values[ok] <= 2.0)
    n_c = len(cids)

    def bdense(mask=None):
        mat = np.zeros((n_c, N_G), dtype=np.float32)
        if mask is None: np.add.at(mat, (ci, gi), 1.0)
        else: np.add.at(mat, (ci[mask], gi[mask]), 1.0)
        return np.log1p(mat / np.maximum(mat.sum(axis=1, keepdims=True), 1.0) * 1e4), mat.sum(axis=1)

    t0 = time.perf_counter()
    X_nuc, cnt_nuc = bdense(is_nuc)
    t_ram_nuc += time.perf_counter() - t0
    X_full, cnt_full = bdense(None)
    X_trim, _ = bdense(is_trim)

    keep_c = (cnt_full >= 15) & (cnt_nuc >= 5)
    pt_s = X_nuc[:, [g2i[g] for g in PT_M]].mean(axis=1)
    fb_s = X_nuc[:, [g2i[g] for g in FB_M]].mean(axis=1)
    im_s = X_nuc[:, [g2i[g] for g in IM_M]].mean(axis=1)
    pi = np.where(keep_c & (pt_s > 0.5) & (pt_s > fb_s * 1.5) & (pt_s > im_s * 1.5))[0]
    fi = np.where(keep_c & (fb_s > 0.5) & (fb_s > pt_s * 1.5) & (fb_s > im_s * 1.2))[0]
    if len(pi) < 40 or len(fi) < 20: continue

    coords = np.column_stack([cells["x_centroid"].values, cells["y_centroid"].values])
    t1 = time.perf_counter()
    dfb = compute_nearest_distances(coords[pi], coords[fi])
    nm, fm = (dfb <= 15.0), (dfb >= 60.0)
    t_ram_lis += time.perf_counter() - t1
    if nm.sum() < 15 or fm.sum() < 15: continue

    used_b.append(bid)
    qc_cells_18 += int(keep_c.sum())
    qc_mols_18 += int(ok.sum())
    qc_nuc_18 += int(is_nuc.sum())
    nf.append(X_full[pi[nm]].mean(axis=0)); ff.append(X_full[pi[fm]].mean(axis=0))
    nt.append(X_trim[pi[nm]].mean(axis=0)); ft.append(X_trim[pi[fm]].mean(axis=0))
    nn.append(X_nuc[pi[nm]].mean(axis=0));  fn.append(X_nuc[pi[fm]].mean(axis=0))
    ef.append(X_full[pi].mean(axis=0));     ff_m.append(X_full[fi].mean(axis=0))
    en.append(X_nuc[pi].mean(axis=0));      fn_m.append(X_nuc[fi].mean(axis=0))

NF, FF, NT, FT, NN, FN = map(np.vstack, (nf, ff, nt, ft, nn, fn))
EF, FFM = np.vstack(ef).mean(axis=0), np.vstack(ff_m).mean(axis=0)
CANON_STR = {"COL1A1", "FN1", "PDGFRB", "POSTN", "TGFB1"}
CANON_IMM = {"PECAM1", "CD3D", "CD4", "CD8A", "CD38", "CD68", "FCGR3A", "HLA-DRA", "IL10RA", "ITGAX", "MS4A1", "PTPRC"}
CANON_INJ = {"LAMC2", "IL18", "TNFAIP2", "JUN", "ETS1", "VCAM1", "C3"}

rows50 = []
for i, g in enumerate(real_genes):
    df_, dt_, dn_ = NF[:, i] - FF[:, i], NT[:, i] - FT[:, i], NN[:, i] - FN[:, i]
    pf_ = float(stats.wilcoxon(df_).pvalue) if np.sum(df_ != 0) >= 5 else 1.0
    pt_ = float(stats.wilcoxon(dt_).pvalue) if np.sum(dt_ != 0) >= 5 else 1.0
    pn_ = float(stats.wilcoxon(dn_).pvalue) if np.sum(dn_ != 0) >= 5 else 1.0
    lr = float(np.log2((EF[i] + 1e-4) / (FFM[i] + 1e-4)))
    cls = "Canonical_Stromal_ECM" if g in CANON_STR else ("Canonical_Immune_Endo" if g in CANON_IMM else ("Canonical_Epi_Injury" if g in CANON_INJ else "Other_Tubule_Panel"))
    rows50.append({"gene": g, "bio_class": cls, "n_biopsies": len(used_b),
                   "full_med_delta": float(np.median(df_)), "full_p": pf_,
                   "trim2um_med_delta": float(np.median(dt_)), "trim2um_p": pt_,
                   "nuc_med_delta": float(np.median(dn_)), "nuc_p": pn_,
                   "log2_epi_fib_full": lr, "passes_lis_gate": lr > 0.0})
df50 = pd.DataFrame(rows50)
df50["full_q"] = stats.false_discovery_control(df50["full_p"].values, method="bh")
df50["trim2um_q"] = stats.false_discovery_control(df50["trim2um_p"].values, method="bh")
df50["nuc_q"] = stats.false_discovery_control(df50["nuc_p"].values, method="bh")
df50.to_csv(os.path.join(OUT, "gse286184_v42_18dedup_50genes.csv"), index=False)

# Non-circular biological confusion metrics across 5 canonical stromal + 12 immune/endo neg controls & 6 active epithelial injury targets (excl null VCAM1)
neg17 = df50[df50["bio_class"].isin(["Canonical_Stromal_ECM", "Canonical_Immune_Endo"])]
ecm5 = df50[df50["bio_class"] == "Canonical_Stromal_ECM"]
inj6 = df50[(df50["bio_class"] == "Canonical_Epi_Injury") & (df50["gene"] != "VCAM1")]
b_rows = []
for mname, dcol, qcol, use_g in [
    ("Raw_FullCell", "full_med_delta", "full_q", False),
    ("Trimmed_le2um", "trim2um_med_delta", "trim2um_q", False),
    ("NucleusOnly_Unfiltered", "nuc_med_delta", "nuc_q", False),
    ("NucleusOnly_plus_LISGate", "nuc_med_delta", "nuc_q", True),
    ("LIS_NicheDE_MatrixOnly", "full_med_delta", "full_q", True),
]:
    call = lambda d: ((d[dcol] > 0) & (d[qcol] < 0.05) & (d["passes_lis_gate"] if use_g else True))
    ecm_fp = int(call(ecm5).sum()); neg_fp = int(call(neg17).sum()); tp = int(call(inj6).sum()); fn_c = len(inj6) - tp
    prec = tp / max(tp + neg_fp, 1); rec = tp / len(inj6); f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    b_rows.append({"method": mname, "ECM_5_FP": ecm_fp, "ECM_FPR_pct": round(ecm_fp/5*100, 1),
                   "AllNeg17_FP": neg_fp, "AllNeg17_FPR_pct": round(neg_fp/17*100, 1),
                   "EpiInj6_TP": tp, "Precision": round(prec, 3), "Recall": round(rec, 3), "F1": round(f1, 3)})
bdf = pd.DataFrame(b_rows)
bdf.to_csv(os.path.join(OUT, "gse286184_v42_18dedup_canonical_benchmark.csv"), index=False)
print(f"\n[1] GSE286184 DEDUP n={len(used_b)} UNIQUE BIOPSIES | QC_cells={qc_cells_18:,} | QC_mols={qc_mols_18:,} | nuc_mols={qc_nuc_18:,} ({qc_nuc_18/qc_mols_18*100:.1f}%) | In-RAM build={t_ram_nuc:.2f}s vs LIS={t_ram_lis:.2f}s")
print(bdf.to_string(index=False))
