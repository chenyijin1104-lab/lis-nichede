import glob, gzip, os, sys, time, tracemalloc
from collections import defaultdict
import numpy as np
import pandas as pd
import psutil
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests

WS = r"."
RES = os.path.join(WS, "results")
OUT = os.path.join(RES, "stage21_cell_genomics_v45")
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(WS, "lis_nichede"))
from lis_nichede.spatial import compute_nearest_distances

# -----------------------------------------------------------------------------
# 1. STRICT VISCERAL SIMPLE-EPITHELIAL ENCODE ChIP-seq (Purging MCF-7/T47D/PC-3/HEK293/ECC-1)
#    + COWLEY 2026 CpG-DINUCLEOTIDE PERSISTENCE TEST ON 144 vs 98 TRIPLE_UP ENHANCERS
# -----------------------------------------------------------------------------
BED_GZ = r"./data_raw\stage7_encode_chip\encRegTfbsClusteredWithCells.hg38.bed.gz"
p_epi = pd.read_csv(os.path.join(RES, "kidney_gse195460_snatac", "clean_dual_organ_pure_epi_enhancers_hg38.csv"), index_col=0)
p_epi["mid"] = (p_epi["start"] + p_epi["end"]) // 2
p_epi["win_start"] = np.maximum(0, p_epi["mid"] - 250)
p_epi["win_end"] = p_epi["win_start"] + 500
p_epi["mean_acc"] = 0.5 * (p_epi["mean_log2cpm_Liv"] + p_epi["mean_log2cpm_Kid"])
p_epi["acc_bin"] = pd.qcut(p_epi["mean_acc"], 10, labels=False)
is_up = ((p_epi["lfc_Liv_MASH"] > 0.30) & (p_epi["lfc_Liv_ALD_AC"] > 0.30) & (p_epi["lfc_Kid_DN_PT"] > 0.20)).values
is_dn = ((p_epi["lfc_Liv_MASH"] < -0.25) & (p_epi["lfc_Liv_ALD_AC"] < -0.25) & (p_epi["lfc_Kid_DN_PT"] < -0.20)).values
is_rest = ~is_up
acc_bins = p_epi["acc_bin"].values
n_enh = len(p_epi)

enh_by_chr = defaultdict(list)
for i, (_, r) in enumerate(p_epi.iterrows()):
    enh_by_chr[str(r["chr"])].append((int(r["win_start"]), int(r["win_end"]), i))
chr_idx = {c: (np.array([x[0] for x in sorted(l)], np.int64), np.array([x[1] for x in sorted(l)], np.int64), np.array([x[2] for x in sorted(l)], np.int64)) for c, l in enh_by_chr.items()}

STRICT_VISC = {"HepG2", "A549", "HCT116", "Caco-2", "LoVo", "liver", "kidney", "hepatocyte"}
hits_visc = defaultdict(lambda: np.zeros(n_enh, dtype=bool))
v_csv = os.path.join(OUT, "encode_chip_12k_acc10_strict_visceral_only.csv")
if not os.path.exists(v_csv):
    with gzip.open(BED_GZ, "rt", errors="ignore") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) < 6: continue
            ci = chr_idx.get(p[0])
            if ci is None: continue
            s, e, tf = int(p[1]), int(p[2]), p[3]
            ls, le, lx = ci
            k = int(np.searchsorted(ls, e, side="right")) - 1
            matched = []
            while k >= 0 and ls[k] >= s - 5000:
                if le[k] >= s and ls[k] <= e: matched.append(int(lx[k]))
                k -= 1
            if matched and (set(p[5].split(",")) & STRICT_VISC):
                hv = hits_visc[tf]
                for idx in matched: hv[idx] = True
    def cmh10(vec, m1, m2):
        tabs = []
        for b in range(10):
            mb1, mb2 = m1 & (acc_bins == b), m2 & (acc_bins == b)
            if mb1.sum() == 0 or mb2.sum() == 0: continue
            a, c = int(vec[mb1].sum()), int(vec[mb2].sum())
            tabs.append(np.array([[a, int(mb1.sum() - a)], [c, int(mb2.sum() - c)]], dtype=np.float64))
        st = StratifiedTable(tabs)
        return float(st.oddsratio_pooled), float(st.test_null_odds().pvalue)
    v_rows = []
    for tf, vec in hits_visc.items():
        if vec.sum() < 50: continue
        or_r, p_r = cmh10(vec, is_up, is_rest)
        or_d, p_d = cmh10(vec, is_up, is_dn)
        v_rows.append({"tf": tf, "up_pct": round(100*vec[is_up].mean(), 1), "rest_pct": round(100*vec[is_rest].mean(), 1),
                       "dn_pct": round(100*vec[is_dn].mean(), 1), "OR_UPvREST": round(or_r, 2), "p_UPvREST": p_r,
                       "OR_UPvDN": round(or_d, 2), "p_UPvDN": p_d})
    v_df = pd.DataFrame(v_rows)
    v_df["q_UPvREST"] = multipletests(v_df["p_UPvREST"], method="fdr_bh")[1]
    v_df["q_UPvDN"] = multipletests(v_df["p_UPvDN"], method="fdr_bh")[1]
    v_df = v_df.sort_values(["p_UPvREST", "OR_UPvREST"], ascending=[True, False])
    v_df.to_csv(v_csv, index=False)
else:
    v_df = pd.read_csv(v_csv)
print(f"[1A STRICT VISCERAL ENCODE ChIP] Tested {len(v_df)} TFs:")
print(v_df[v_df["OR_UPvREST"] > 1].head(10)[["tf", "up_pct", "rest_pct", "OR_UPvREST", "q_UPvREST"]].to_string(index=False))

# Check Cowley 2026 CpG persistence on 242 TRIPLE_UP enhancers
col_atac = pd.read_csv(os.path.join(RES, "stage7c_organ3_colon_atac", "three_organ_real_epi_atac_12k_hg38.csv"), index_col=0)
seq_pq = pd.read_parquet(os.path.join(RES, "stage4_motif_grammar", "dual_organ_enhancer_seqs_500bp_hg38.parquet"))
print("seq_pq cols:", list(seq_pq.columns), "col_atac cols:", list(col_atac.columns))
seq_col = [c for c in seq_pq.columns if "seq" in c.lower() or "dna" in c.lower()][0]
up242 = col_atac.loc[p_epi.index[is_up]].copy()
common_up = up242.index.intersection(seq_pq.index)
if len(common_up) > 0:
    seqs = seq_pq.loc[common_up, seq_col].astype(str).str.upper()
    cpg_cnt = seqs.apply(lambda s: s.count("CG"))
    c_frac = seqs.apply(lambda s: s.count("C") / max(len(s), 1))
    g_frac = seqs.apply(lambda s: s.count("G") / max(len(s), 1))
    oe_cpg = (cpg_cnt / seqs.str.len()) / np.maximum(c_frac * g_frac, 1e-6)
    open_col = [c for c in up242.columns if "open" in c.lower() or "pres" in c.lower()][0]
    is_pers = (up242.loc[common_up, open_col] >= 3) if up242[open_col].max() > 1 else (up242.loc[common_up, open_col] >= (3.0/26.0))
    p_cpg = stats.mannwhitneyu(cpg_cnt[is_pers], cpg_cnt[~is_pers]).pvalue
    p_oe = stats.mannwhitneyu(oe_cpg[is_pers], oe_cpg[~is_pers]).pvalue
    print(f"[1B COWLEY 2026 CpG RULE on n={len(common_up)} TRIPLE_UP] Persistent(n={is_pers.sum()}) med_CpG={cpg_cnt[is_pers].median():.1f} (O/E={oe_cpg[is_pers].median():.3f}) vs Closed(n={(~is_pers).sum()}) med_CpG={cpg_cnt[~is_pers].median():.1f} (O/E={oe_cpg[~is_pers].median():.3f}) | MW p_CpG={p_cpg:.3e}, p_OE={p_oe:.3e}")

# -----------------------------------------------------------------------------
# 2. STAGE 19 SPATIAL BENCHMARK NON-CIRCULAR DISJOINT TYPING + ACTUAL RAW TIMING & OS RSS
# -----------------------------------------------------------------------------
D28 = r"./data_raw\stage16_upgrade3_spatial\GSE286184"
pfiles = sorted(glob.glob(os.path.join(D28, "*_transcripts.parquet.gz")))
f0 = pd.read_csv(pfiles[0].replace("_transcripts.parquet.gz", "_features.tsv.gz"), sep="\t", header=None)
real_genes = [str(g).strip() for g in (f0[1] if f0.shape[1] > 1 else f0[0]).tolist() if not any(str(g).startswith(p) for p in ("NegControl", "BLANK", "Deprecated", "Unassigned", "antisense"))]
g2i = {g: i for i, g in enumerate(real_genes)}
N_G = len(real_genes)
PT_M = [g for g in ("LRP2", "CUBN") if g in g2i]
IM_M = [g for g in ("PTPRC", "CD68", "MS4A1") if g in g2i]
DIST_NEPH = {"UMOD", "AQP2", "NPHS1", "SLC12A3"}
CANON_IMM = {"PECAM1", "CD3D", "CD4", "CD8A", "CD38", "CD68", "FCGR3A", "HLA-DRA", "IL10RA", "ITGAX", "MS4A1", "PTPRC"}
CANON_INJ6 = {"LAMC2", "IL18", "TNFAIP2", "JUN", "ETS1", "C3"}

proc = psutil.Process(os.getpid())
rss0_mb = proc.memory_info().rss / 1e6
biopsies_raw = []
seen_sig = set()
raw_eval_sec = 0.0
full_build_sec = 0.0

for pf in pfiles:
    pref = pf.replace("_transcripts.parquet.gz", "")
    cells = pd.read_csv(pref + "_cells.csv.gz")
    sig = (len(cells), round(float(cells["x_centroid"].sum()), 1), round(float(cells["y_centroid"].sum()), 1))
    if sig in seen_sig: continue
    seen_sig.add(sig)
    tp = pd.read_parquet(gzip.open(pf, "rb"), columns=["cell_id", "overlaps_nucleus", "feature_name", "qv"])
    tp = tp[(tp["qv"] >= 20.0) & (tp["cell_id"] != "UNASSIGNED") & (tp["feature_name"].isin(g2i))]
    cids = cells["cell_id"].astype(str).values
    c2i = {c: i for i, c in enumerate(cids)}
    tp_ci = tp["cell_id"].astype(str).map(c2i)
    ok = tp_ci.notna().values
    ci, gi = tp_ci.values[ok].astype(np.int32), tp["feature_name"].map(g2i).values[ok].astype(np.int32)
    is_nuc = (tp["overlaps_nucleus"].values[ok] == 1)
    n_c = len(cids)

    tb0 = time.perf_counter()
    mat_f = np.zeros((n_c, N_G), dtype=np.float32); np.add.at(mat_f, (ci, gi), 1.0)
    tot_f = mat_f.sum(axis=1); X_full = np.log1p(mat_f / np.maximum(tot_f[:, None], 1.0) * 1e4)
    full_build_sec += (time.perf_counter() - tb0)

    mat_n = np.zeros((n_c, N_G), dtype=np.float32); np.add.at(mat_n, (ci[is_nuc], gi[is_nuc]), 1.0)
    tot_n = mat_n.sum(axis=1); X_nuc = np.log1p(mat_n / np.maximum(tot_n[:, None], 1.0) * 1e4)
    keep_c = (tot_f >= 15) & (tot_n >= 5)
    coords = np.column_stack([cells["x_centroid"].values, cells["y_centroid"].values])
    biopsies_raw.append((os.path.basename(pref), keep_c, X_full, X_nuc, coords))

rss_peak_mb = proc.memory_info().rss / 1e6

def run_disjoint_split(split_name, fb_type_genes, heldout_ecm_genes):
    nf, ff, ef, ffm = [], [], [], []
    t0 = time.perf_counter()
    for bid, keep_c, X_full, X_nuc, coords in biopsies_raw:
        pt_s = X_nuc[:, [g2i[g] for g in PT_M]].mean(axis=1)
        fb_s = X_nuc[:, [g2i[g] for g in fb_type_genes]].mean(axis=1)
        im_s = X_nuc[:, [g2i[g] for g in IM_M]].mean(axis=1)
        pi = np.where(keep_c & (pt_s > 0.5) & (pt_s > fb_s * 1.5) & (pt_s > im_s * 1.5))[0]
        fi = np.where(keep_c & (fb_s > 0.5) & (fb_s > pt_s * 1.5) & (fb_s > im_s * 1.2))[0]
        if len(pi) < 40 or len(fi) < 20: continue
        dfb = compute_nearest_distances(coords[pi], coords[fi])
        nm, fm = (dfb <= 15.0), (dfb >= 60.0)
        if nm.sum() < 15 or fm.sum() < 15: continue
        nf.append(X_full[pi][nm].mean(axis=0)); ff.append(X_full[pi][fm].mean(axis=0))
        ef.append(X_full[pi].mean(axis=0)); ffm.append(X_full[fi].mean(axis=0))
    dt = time.perf_counter() - t0
    NF, FF = np.vstack(nf), np.vstack(ff)
    lr = np.log2((np.vstack(ef).mean(axis=0) + 1e-4) / (np.vstack(ffm).mean(axis=0) + 1e-4))
    deltas = [float(np.median(NF[:, i] - FF[:, i])) for i in range(N_G)]
    pvals = [float(stats.wilcoxon(NF[:, i] - FF[:, i]).pvalue) if np.sum((NF[:, i] - FF[:, i]) != 0) >= 5 else 1.0 for i in range(N_G)]
    qvals = stats.false_discovery_control(np.array(pvals), method="bh")
    res_rows = []
    for mode, use_gate in [("Raw_NoGate", False), ("LIS_Gate_0.0", True)]:
        ecm_fp = imm_fp = dist_fp = tp6 = 0
        for i, g in enumerate(real_genes):
            called = (deltas[i] > 0) and (qvals[i] < 0.05) and (True if not use_gate else (lr[i] > 0.0))
            if called:
                if g in heldout_ecm_genes: ecm_fp += 1
                elif g in CANON_IMM: imm_fp += 1
                elif g in DIST_NEPH: dist_fp += 1
                elif g in CANON_INJ6: tp6 += 1
        tot_neg = len(heldout_ecm_genes) + len(CANON_IMM) + len(DIST_NEPH)
        tot_fp = ecm_fp + imm_fp + dist_fp
        prec = tp6 / max(tp6 + tot_fp, 1); rec = tp6 / 6.0
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        res_rows.append({"split": split_name, "mode": mode, "n_biopsies": len(nf), "typing_genes": "+".join(fb_type_genes),
                         "heldout_ECM_FP": f"{ecm_fp}/{len(heldout_ecm_genes)}", "ImmEndo12_FP": f"{imm_fp}/12",
                         "DistNeph4_FP": f"{dist_fp}/4", "TotalDisjoint19_FP": f"{tot_fp}/{tot_neg}",
                         "Active6_TP": tp6, "Precision": round(prec, 3), "Recall": round(rec, 3), "F1_active6": round(f1, 3),
                         "eval_sec": round(dt, 4), "os_rss_mb": round(rss_peak_mb, 1)})
    return res_rows

disj = []
disj.extend(run_disjoint_split("SplitA_Type_COL1A1_PDGFRB", ["COL1A1", "PDGFRB"], {"FN1", "POSTN", "TGFB1"}))
disj.extend(run_disjoint_split("SplitB_Type_FN1_POSTN", ["FN1", "POSTN"], {"COL1A1", "PDGFRB", "TGFB1"}))
disj.extend(run_disjoint_split("Full4_Standard", ["COL1A1", "POSTN", "PDGFRB", "FN1"], {"COL1A1", "FN1", "PDGFRB", "POSTN", "TGFB1"}))
disj_df = pd.DataFrame(disj)
disj_df.to_csv(os.path.join(OUT, "gse286184_disjoint_typing_and_distalnephron_v45.csv"), index=False)
print("\n[2 DISJOINT FIBROBLAST TYPING + DISTAL NEPHRON BLEED AUDIT (18 BIOPSIES)]")
print(disj_df.to_string(index=False))
print(f"Full dense matrix build sec={full_build_sec:.3f}s | OS RSS delta={(rss_peak_mb-rss0_mb):.1f} MB (total RSS={rss_peak_mb:.1f} MB)")
