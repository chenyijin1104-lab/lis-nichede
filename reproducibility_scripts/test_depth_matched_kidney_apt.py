import os, re, glob
from collections import defaultdict
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats

KID_H5_DIR = r"./data_raw\gse195460_kidney_multiome"
RES_LIV = r"./archive_output"
EXT_LIV = os.path.join(RES_LIV, "gse281574_extracted")
BASE = r".\results"
OUT_DIR = os.path.join(BASE, "kidney_gse195460_snatac")

# Test Depth-Matched Within-Donor VCAM1/HAVCR1/PROM1/DCDC2/CDH6+ aPT vs Healthy PT (exact same tot_q window 10k-35k!)
PT_GENES = {"LRP2", "CUBN", "SLC34A1", "SLC5A12", "SLC13A3", "SLC22A6", "SLC22A8", "ALDOB", "MIOX", "GATM", "PCK1", "HNF4A"}
STRICT_APT = {"VCAM1", "HAVCR1", "PROM1", "DCDC2", "CDH6"}
NONPT_EPI = {"UMOD", "SLC12A1", "SLC12A3", "AQP2", "SCNN1G", "ATP6V1G3", "NPHS1", "NPHS2", "PODXL"}
STROMA_IMM = {"DCN", "COL1A1", "COL1A2", "PDGFRA", "PDGFRB", "LUM", "POSTN", "PECAM1", "KDR", "EMCN", "FLT1", "CDH5", "VWF", "PTPRC", "CD163", "C1QA", "C1QB", "CD3D"}

atac28_sc = pd.read_csv(os.path.join(EXT_LIV, "pb_atac_sample_celltype.csv"), index_col=0, usecols=[0])
liv_peaks = atac28_sc.index.tolist()
n_liv = len(liv_peaks)
liv_by_chr = defaultdict(list)
for idx, pid in enumerate(liv_peaks):
    p = pid.rsplit("-", 2)
    if len(p) == 3:
        liv_by_chr[p[0]].append((int(p[1]), int(p[2]), idx))
liv_idx = {c: (np.array([x[0] for x in sorted(l)], np.int64), np.array([x[1] for x in sorted(l)], np.int64), np.array([x[2] for x in sorted(l)], np.int64)) for c, l in liv_by_chr.items()}

tss_df = pd.read_csv(os.path.join(EXT_LIV, "hg38_gene_tss.csv"))
m_win = defaultdict(list)
for _, r in tss_df.iterrows():
    g = r["gene_name"]
    cls = 0 if g in PT_GENES else (1 if g in STRICT_APT else (2 if g in NONPT_EPI else (3 if g in STROMA_IMM else -1)))
    if cls >= 0:
        m_win[str(r["chr"])].append((max(0, int(r["tss"]) - 3000), int(r["tss"]) + 25000, cls))
for c in m_win:
    m_win[c].sort(key=lambda x: x[0])

# Also build nearest-TSS map for distal enhancers
rna28_sc = pd.read_csv(os.path.join(EXT_LIV, "pb_rna_sample_celltype.csv"), index_col=0, usecols=[0])
tss_valid = tss_df[tss_df["gene_name"].isin(rna28_sc.index)].copy()
peaks = pd.Series(liv_peaks).str.extract(r"^([^-]+)-(\d+)-(\d+)$")
peaks.columns = ["chr", "start", "end"]
peaks["mid"] = (peaks["start"].astype(np.int64) + peaks["end"].astype(np.int64)) // 2
peaks["peak_id"] = liv_peaks
pg_rows = []
for chrom, gp in peaks.groupby("chr"):
    gt = tss_valid[tss_valid["chr"] == chrom].sort_values("tss")
    if gt.empty: continue
    tp, tn, pm = gt["tss"].values, gt["gene_name"].values, gp["mid"].values
    idx = np.searchsorted(tp, pm)
    il, ir = np.clip(idx - 1, 0, len(tp) - 1), np.clip(idx, 0, len(tp) - 1)
    dl, dr = np.abs(pm - tp[il]), np.abs(pm - tp[ir])
    cr = dr < dl
    pg_rows.append(pd.DataFrame({"peak_id": gp["peak_id"].values, "gene": tn[np.where(cr, ir, il)], "dist": np.where(cr, dr, dl)}))
pg = pd.concat(pg_rows, ignore_index=True).set_index("peak_id")
enh_ids = pg.index[(pg["dist"] > 2000) & (pg["dist"] <= 100000)]

apt_dm, hpt_dm = {}, {}
for p in sorted(glob.glob(os.path.join(KID_H5_DIR, "*DN[1-5]_filtered_peak_bc_matrix.h5"))):
    did = re.search(r"(DN\d+)", os.path.basename(p)).group(1)
    with h5py.File(p, "r") as h:
        mat = sp.csc_matrix((h["matrix/data"][:], h["matrix/indices"][:], h["matrix/indptr"][:]), shape=tuple(h["matrix/shape"][:]), dtype=np.float32)
        pids = [x.decode("ascii", errors="ignore") for x in h["matrix/features/id"][:]]
    tot = np.asarray(mat.sum(axis=0)).ravel()
    # STRICT DEPTH-MATCHED WINDOW: 10,000 <= tot <= 30,000!
    qc = (tot >= 10000) & (tot <= 30000)
    mq, tq = mat[:, qc], tot[qc]
    cm = [np.zeros(len(pids), bool) for _ in range(4)]
    rl, ck = [], []
    for ki, pk in enumerate(pids):
        if ":" not in pk or "-" not in pk: continue
        c, rng = pk.split(":", 1)
        s, e = map(int, rng.split("-", 1))
        mid = (s + e) >> 1
        for ms, me, mc in m_win.get(c, ()):
            if ms > mid: break
            if me >= mid: cm[mc][ki] = True
        li = liv_idx.get(c)
        if li is not None:
            ls, le, lx = li
            k = int(np.searchsorted(ls, e, side="right")) - 1
            while k >= 0 and ls[k] >= s - 50000:
                if le[k] >= s and ls[k] <= e: rl.append(int(lx[k])); ck.append(ki)
                k -= 1
    sp_pt = np.asarray(mq[cm[0], :].sum(axis=0)).ravel()
    sp_ap = np.asarray(mq[cm[1], :].sum(axis=0)).ravel()
    sp_ne = np.asarray(mq[cm[2], :].sum(axis=0)).ravel()
    sp_st = np.asarray(mq[cm[3], :].sum(axis=0)).ravel()
    r_pt, r_ne, r_st = sp_pt/tq*1e4, sp_ne/tq*1e4, sp_st/tq*1e4
    pt = (sp_pt >= 6) & (r_pt > 1.5 * np.maximum(r_ne, r_st))
    # Within EXACT matched depth [10k-30k], compare top 10% VCAM1/HAVCR1+ vs bottom 50% (0-1) AND verify median tot_q!
    a_hi = pt & (sp_ap >= np.quantile(sp_ap[pt], 0.90)) & (sp_ap >= 4)
    a_lo = pt & (sp_ap <= 1)
    # Subsample a_lo to exact same median depth? Even simpler: check median tot_q of both!
    P = sp.csr_matrix((np.ones(len(rl), np.float32), (rl, ck)), shape=(n_liv, len(pids)))
    apt_dm[did] = np.asarray(P.dot(np.asarray(mq[:, a_hi].sum(axis=1)).ravel().astype(np.float64))).ravel()
    hpt_dm[did] = np.asarray(P.dot(np.asarray(mq[:, a_lo].sum(axis=1)).ravel().astype(np.float64))).ravel()
    print(f"  {did}: n_hi={a_hi.sum():4d} (medFrag={np.median(tq[a_hi]):.0f}) vs n_lo={a_lo.sum():4d} (medFrag={np.median(tq[a_lo]):.0f})", flush=True)

df_hi = pd.DataFrame(apt_dm, index=liv_peaks).loc[enh_ids]
df_lo = pd.DataFrame(hpt_dm, index=liv_peaks).loc[enh_ids]
def g_l2(df):
    lib = np.maximum(df.sum(axis=0), 1.0)
    m = df.copy(); m["gene"] = pg.loc[enh_ids, "gene"].values
    return np.log2(m.groupby("gene").sum().div(lib, axis=1) * 1e6 + 1.0)
gl_hi, gl_lo = g_l2(df_hi), g_l2(df_lo)
dlfc = (gl_hi - gl_lo).mean(axis=1)

ag2 = pd.read_csv(os.path.join(BASE, "ag2_cross_organ_500bp_enhancer_grammar.csv")).set_index("gene")
print("\n=== DEPTH-MATCHED [10k-30k] WITHIN-DN VCAM1/HAVCR1-HIGH vs LOW PT CHECK ===")
kp, ko = [], []
for g in ag2.index:
    v = dlfc.get(g, np.nan)
    kp.append(ag2.loc[g, "ag2_Kid_aPT_sum_lfc"]); ko.append(v)
    print(f"  {g:9s}: AG2_Kid={ag2.loc[g,'ag2_Kid_aPT_sum_lfc']:+6.2f} | DepthMatched_WithinDN_aPT={v:+6.3f}")
r, p = stats.spearmanr(kp, ko)
print(f"  -> Spearman rho={r:+.4f} (p={p:.4f}) | Sign match={(np.array(kp)*np.array(ko)>0).mean()*100:.1f}%")

mal_df = pd.read_csv(os.path.join(BASE, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
core3 = mal_df[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos"]].dropna()
excl = PT_GENES | STRICT_APT | {"CFH", "SPP1", "TPM1"}
a_up = [g for g in core3[(core3["Liver_HepC6"] > 1.0) & (core3["Kidney_aPT"] > 1.0) & (core3["Lung_KRT17pos"] > 0.2)].index if g not in excl]
a_dn = [g for g in core3[(core3["Liver_HepC6"] < -0.5) & (core3["Kidney_aPT"] < -0.5) & (core3["Lung_KRT17pos"] < -0.1)].index if g not in excl]
in_u, out_u = dlfc.index.intersection(a_up), dlfc.index.difference(a_up)
in_d, out_d = dlfc.index.intersection(a_dn), dlfc.index.difference(a_dn)
print(f"  Disjoint Attractor UP (n={len(in_u)}): med={dlfc.loc[in_u].median():+.4f} vs bg={dlfc.loc[out_u].median():+.4f} (MW p={stats.mannwhitneyu(dlfc.loc[in_u], dlfc.loc[out_u]).pvalue:.2e})")
print(f"  Disjoint Attractor DN (n={len(in_d)}): med={dlfc.loc[in_d].median():+.4f} vs bg={dlfc.loc[out_d].median():+.4f} (MW p={stats.mannwhitneyu(dlfc.loc[in_d], dlfc.loc[out_d]).pvalue:.2e})")
pd.DataFrame(apt_dm, index=liv_peaks).to_parquet(os.path.join(OUT_DIR, "kidney_116k_DepthMatched_aPT_DN1to5.parquet"))
pd.DataFrame(hpt_dm, index=liv_peaks).to_parquet(os.path.join(OUT_DIR, "kidney_116k_DepthMatched_HPT_DN1to5.parquet"))
