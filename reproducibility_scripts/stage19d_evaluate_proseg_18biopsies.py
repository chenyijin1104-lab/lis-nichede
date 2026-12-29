import glob, gzip, os, sys
import numpy as np
import pandas as pd
from scipy import io, stats

WS = r"."
sys.path.insert(0, os.path.join(WS, "lis_nichede"))
from lis_nichede.spatial import compute_nearest_distances

PROSEG_DIR = r"./data_raw\stage19_v44_bench\proseg_18"
OUT = os.path.join(WS, "results", "stage19_v44_spatial_benchmark")
os.makedirs(OUT, exist_ok=True)

D28 = r"./data_raw\stage16_upgrade3_spatial\GSE286184"
f0 = pd.read_csv(sorted(glob.glob(os.path.join(D28, "*_features.tsv.gz")))[0], sep="\t", header=None)
real_genes = [
    str(g).strip()
    for g in (f0[1] if f0.shape[1] > 1 else f0[0]).tolist()
    if not any(str(g).startswith(p) for p in ("NegControl", "BLANK", "Deprecated", "Unassigned", "antisense"))
]
g2i = {g: i for i, g in enumerate(real_genes)}
N_G = len(real_genes)

PT_M = [g for g in ("LRP2", "CUBN", "SLC34A1", "SLC5A12", "ALDOB", "AQP1", "GPX3", "PDZK1") if g in g2i]
FB_M = [g for g in ("COL1A1", "COL1A2", "COL3A1", "POSTN", "PDGFRB", "FN1", "ACTA2", "DCN", "LUM", "FAP") if g in g2i]
IM_M = [g for g in ("PTPRC", "CD68", "CD163", "CD3E", "C1QA", "LYZ", "MS4A1", "CD14") if g in g2i]

CANON_STR = {"COL1A1", "FN1", "PDGFRB", "POSTN", "TGFB1"}
CANON_IMM = {"PECAM1", "CD3D", "CD4", "CD8A", "CD38", "CD68", "FCGR3A", "HLA-DRA", "IL10RA", "ITGAX", "MS4A1", "PTPRC"}
CANON_INJ7 = {"LAMC2", "IL18", "TNFAIP2", "JUN", "ETS1", "VCAM1", "C3"}
CANON_INJ6 = CANON_INJ7 - {"VCAM1"}

meta_files = sorted(glob.glob(os.path.join(PROSEG_DIR, "*_cell_metadata.csv.gz")))
print(f"Found {len(meta_files)} completed Proseg v3.2.0 biopsies in {PROSEG_DIR}")

acc = {
    "Proseg_v32_Expected_MatchedCells": ([], [], [], []),
    "Proseg_v32_Hard_MatchedCells": ([], [], [], []),
    "Proseg_v32_Expected_SelfTyped": ([], [], [], []),
}
qc_rows = []

for mf in meta_files:
    bid = os.path.basename(mf).replace("_cell_metadata.csv.gz", "")
    gf = os.path.join(PROSEG_DIR, f"{bid}_gene_metadata.csv.gz")
    cf = os.path.join(PROSEG_DIR, f"{bid}_counts.mtx.gz")
    ef = os.path.join(PROSEG_DIR, f"{bid}_expected_counts.mtx.gz")
    if not (os.path.exists(gf) and os.path.exists(cf) and os.path.exists(ef)):
        continue

    # Load Proseg outputs
    cmeta = pd.read_csv(mf)
    gmeta = pd.read_csv(gf)
    p_genes = [str(g).strip() for g in gmeta["gene"].tolist()]
    col_map = [p_genes.index(g) for g in real_genes]

    def load_mtx(path):
        M = io.mmread(gzip.open(path, "rb")).tocsr()
        M = np.asarray(M[:, col_map].todense(), dtype=np.float32)
        tot = M.sum(axis=1)
        X = np.log1p(M / np.maximum(tot[:, None], 1.0) * 1e4)
        return X, tot

    X_hard, cnt_hard = load_mtx(cf)
    X_exp, cnt_exp = load_mtx(ef)

    # 1. Strictly identical cell-set evaluation (matching original_cell_id to physical-nucleus-defined PT/Fib arms)
    pref = os.path.join(D28, bid)
    cells = pd.read_csv(pref + "_cells.csv.gz")
    tp = pd.read_parquet(gzip.open(pref + "_transcripts.parquet.gz", "rb"), columns=["cell_id", "overlaps_nucleus", "feature_name", "qv"])
    tp = tp[(tp["qv"] >= 20.0) & (tp["cell_id"] != "UNASSIGNED") & (tp["feature_name"].isin(g2i))]
    cids = cells["cell_id"].astype(str).values
    c2i = {c: i for i, c in enumerate(cids)}
    tp_ci = tp["cell_id"].astype(str).map(c2i)
    ok = tp_ci.notna().values
    ci = tp_ci.values[ok].astype(np.int32)
    gi = tp["feature_name"].map(g2i).values[ok].astype(np.int32)
    is_nuc = (tp["overlaps_nucleus"].values[ok] == 1)
    n_c = len(cids)

    mat_full = np.zeros((n_c, N_G), dtype=np.float32)
    np.add.at(mat_full, (ci, gi), 1.0)
    mat_nuc = np.zeros((n_c, N_G), dtype=np.float32)
    np.add.at(mat_nuc, (ci[is_nuc], gi[is_nuc]), 1.0)
    cnt_full = mat_full.sum(axis=1)
    cnt_nuc = mat_nuc.sum(axis=1)
    X_nuc = np.log1p(mat_nuc / np.maximum(cnt_nuc[:, None], 1.0) * 1e4)
    keep_c = (cnt_full >= 15) & (cnt_nuc >= 5)

    pt_s = X_nuc[:, [g2i[g] for g in PT_M]].mean(axis=1)
    fb_s = X_nuc[:, [g2i[g] for g in FB_M]].mean(axis=1)
    im_s = X_nuc[:, [g2i[g] for g in IM_M]].mean(axis=1)
    pi = np.where(keep_c & (pt_s > 0.5) & (pt_s > fb_s * 1.5) & (pt_s > im_s * 1.5))[0]
    fi = np.where(keep_c & (fb_s > 0.5) & (fb_s > pt_s * 1.5) & (fb_s > im_s * 1.2))[0]
    coords_orig = np.column_stack([cells["x_centroid"].values, cells["y_centroid"].values])
    dfb = compute_nearest_distances(coords_orig[pi], coords_orig[fi])
    nm, fm = (dfb <= 15.0), (dfb >= 60.0)

    # Map original_cell_id -> Proseg row index
    p_cid2row = {str(cid): idx for idx, cid in enumerate(cmeta["original_cell_id"].astype(str).values)}
    pi_near_p = np.array([p_cid2row[cids[i]] for i in pi[nm] if cids[i] in p_cid2row], dtype=np.int32)
    pi_far_p = np.array([p_cid2row[cids[i]] for i in pi[fm] if cids[i] in p_cid2row], dtype=np.int32)
    pi_all_p = np.array([p_cid2row[cids[i]] for i in pi if cids[i] in p_cid2row], dtype=np.int32)
    fi_all_p = np.array([p_cid2row[cids[i]] for i in fi if cids[i] in p_cid2row], dtype=np.int32)

    if len(pi_near_p) >= 15 and len(pi_far_p) >= 15:
        acc["Proseg_v32_Expected_MatchedCells"][0].append(X_exp[pi_near_p].mean(axis=0))
        acc["Proseg_v32_Expected_MatchedCells"][1].append(X_exp[pi_far_p].mean(axis=0))
        acc["Proseg_v32_Expected_MatchedCells"][2].append(X_exp[pi_all_p].mean(axis=0))
        acc["Proseg_v32_Expected_MatchedCells"][3].append(X_exp[fi_all_p].mean(axis=0))

        acc["Proseg_v32_Hard_MatchedCells"][0].append(X_hard[pi_near_p].mean(axis=0))
        acc["Proseg_v32_Hard_MatchedCells"][1].append(X_hard[pi_far_p].mean(axis=0))
        acc["Proseg_v32_Hard_MatchedCells"][2].append(X_hard[pi_all_p].mean(axis=0))
        acc["Proseg_v32_Hard_MatchedCells"][3].append(X_hard[fi_all_p].mean(axis=0))

    # 2. Proseg self-typed sensitivity check (using Proseg's own counts and centroids)
    coords_p = np.column_stack([cmeta["centroid_x"].values, cmeta["centroid_y"].values]).astype(np.float64)
    keep_p = cnt_exp >= 15.0
    pt_p = X_exp[:, [g2i[g] for g in PT_M]].mean(axis=1)
    fb_p = X_exp[:, [g2i[g] for g in FB_M]].mean(axis=1)
    im_p = X_exp[:, [g2i[g] for g in IM_M]].mean(axis=1)
    pi2 = np.where(keep_p & (pt_p > 0.5) & (pt_p > fb_p * 1.5) & (pt_p > im_p * 1.5))[0]
    fi2 = np.where(keep_p & (fb_p > 0.5) & (fb_p > pt_p * 1.5) & (fb_p > im_p * 1.2))[0]
    if len(pi2) >= 40 and len(fi2) >= 20:
        dfb2 = compute_nearest_distances(coords_p[pi2], coords_p[fi2])
        nm2, fm2 = (dfb2 <= 15.0), (dfb2 >= 60.0)
        if nm2.sum() >= 15 and fm2.sum() >= 15:
            acc["Proseg_v32_Expected_SelfTyped"][0].append(X_exp[pi2[nm2]].mean(axis=0))
            acc["Proseg_v32_Expected_SelfTyped"][1].append(X_exp[pi2[fm2]].mean(axis=0))
            acc["Proseg_v32_Expected_SelfTyped"][2].append(X_exp[pi2].mean(axis=0))
            acc["Proseg_v32_Expected_SelfTyped"][3].append(X_exp[fi2].mean(axis=0))

    qc_rows.append({
        "biopsy_id": bid, "proseg_cells_total": len(cmeta),
        "matched_pt_near": len(pi_near_p), "matched_pt_far": len(pi_far_p),
        "match_rate_pt_pct": round(len(pi_all_p) / max(len(pi), 1) * 100, 2),
    })

summary_rows, gene_rows = [], []
for mname, (n_list, f_list, e_list, fb_list) in acc.items():
    if not n_list:
        continue
    N_arr, F_arr = np.vstack(n_list), np.vstack(f_list)
    E_m, FB_m = np.vstack(e_list).mean(axis=0), np.vstack(fb_list).mean(axis=0)
    lr = np.log2((E_m + 1e-4) / (FB_m + 1e-4))
    pvals, deltas = [], []
    for i in range(N_G):
        d = N_arr[:, i] - F_arr[:, i]
        deltas.append(float(np.median(d)))
        pvals.append(float(stats.wilcoxon(d).pvalue) if np.sum(d != 0) >= 5 else 1.0)
    qvals = stats.false_discovery_control(np.array(pvals), method="bh")
    for i, g in enumerate(real_genes):
        cls = "Canonical_Stromal_ECM" if g in CANON_STR else ("Canonical_Immune_Endo" if g in CANON_IMM else ("Canonical_Epi_Injury" if g in CANON_INJ7 else "Other_Tubule_Panel"))
        gene_rows.append({"method": mname, "gene": g, "bio_class": cls, "n_biopsies": len(n_list), "med_delta": deltas[i], "p": pvals[i], "q": qvals[i], "log2_ef": float(lr[i])})
    for suffix, use_gate in [("", False), ("_plus_LISGate", True)]:
        ecm_fp = neg_fp = tp6 = tp7 = 0
        for i, g in enumerate(real_genes):
            called = (deltas[i] > 0) and (qvals[i] < 0.05) and (lr[i] > 0.0 if use_gate else True)
            if called:
                if g in CANON_STR: ecm_fp += 1; neg_fp += 1
                elif g in CANON_IMM: neg_fp += 1
                elif g in CANON_INJ6: tp6 += 1; tp7 += 1
                elif g in CANON_INJ7: tp7 += 1
        prec6 = tp6 / max(tp6 + neg_fp, 1); rec6 = tp6 / 6.0; f1_6 = 2 * prec6 * rec6 / max(prec6 + rec6, 1e-9)
        prec7 = tp7 / max(tp7 + neg_fp, 1); rec7 = tp7 / 7.0; f1_7 = 2 * prec7 * rec7 / max(prec7 + rec7, 1e-9)
        summary_rows.append({
            "method": mname + suffix, "n_biopsies": len(n_list),
            "ECM_5_FP": ecm_fp, "ECM_FPR_pct": round(ecm_fp / 5 * 100, 1),
            "AllNeg17_FP": neg_fp, "AllNeg17_FPR_pct": round(neg_fp / 17 * 100, 1),
            "Active6_TP": tp6, "All7_TP": tp7,
            "Precision_active6": round(prec6, 3), "Recall_active6": round(rec6, 3),
            "F1_active6": round(f1_6, 3), "F1_all7": round(f1_7, 3),
        })

pd.DataFrame(summary_rows).to_csv(os.path.join(OUT, "v44_proseg_summary.csv"), index=False)
pd.DataFrame(gene_rows).to_csv(os.path.join(OUT, "v44_proseg_50genes.csv"), index=False)
pd.DataFrame(qc_rows).to_csv(os.path.join(OUT, "v44_proseg_qc_cells.csv"), index=False)
print("=== PROSEG v3.2.0 BENCHMARK SUMMARY (CURRENT COMPLETED BIOPSIES) ===")
print(pd.DataFrame(summary_rows).to_string(index=False))
