import os, gzip, time
from collections import defaultdict
import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests

BED_GZ = r"./data_raw\stage7_encode_chip\encRegTfbsClusteredWithCells.hg38.bed.gz"
BASE = r".\results"
P_EPI = os.path.join(BASE, "kidney_gse195460_snatac", "clean_dual_organ_pure_epi_enhancers_hg38.csv")
OUT_DIR = os.path.join(BASE, "stage7_encode_chip")

p_epi = pd.read_csv(P_EPI, index_col=0)
p_epi["mid"] = (p_epi["start"] + p_epi["end"]) // 2
p_epi["win_start"] = np.maximum(0, p_epi["mid"] - 250)
p_epi["win_end"] = p_epi["win_start"] + 500
p_epi["mean_acc"] = 0.5 * (p_epi["mean_log2cpm_Liv"] + p_epi["mean_log2cpm_Kid"])
p_epi["acc_bin"] = pd.qcut(p_epi["mean_acc"], 10, labels=False)  # 10 fine accessibility deciles across ALL 12,303 pure-epi enhancers!

is_up = ((p_epi["lfc_Liv_MASH"] > 0.30) & (p_epi["lfc_Liv_ALD_AC"] > 0.30) & (p_epi["lfc_Kid_DN_PT"] > 0.20)).values
is_dn = ((p_epi["lfc_Liv_MASH"] < -0.25) & (p_epi["lfc_Liv_ALD_AC"] < -0.25) & (p_epi["lfc_Kid_DN_PT"] < -0.20)).values
is_rest = ~is_up
acc_bins = p_epi["acc_bin"].values
n_enh = len(p_epi)
print(f"Testing ALL {n_enh:,} dual-organ pure-epi 500-bp hg38 enhancers (UP={is_up.sum()}, DN={is_dn.sum()}, REST={is_rest.sum()}) across 10 fine accessibility deciles...", flush=True)

enh_by_chr = defaultdict(list)
for i, (pid, r) in enumerate(p_epi.iterrows()):
    enh_by_chr[str(r["chr"])].append((int(r["win_start"]), int(r["win_end"]), i))
chr_idx = {c: (np.array([x[0] for x in sorted(l)], np.int64), np.array([x[1] for x in sorted(l)], np.int64), np.array([x[2] for x in sorted(l)], np.int64)) for c, l in enh_by_chr.items()}

EPI_CELLS = {"HepG2", "A549", "HCT116", "Caco-2", "HEK293", "HEK293T", "MCF-7", "PC-3", "liver", "kidney", "hepatocyte", "LoVo", "T47D", "ECC-1", "Ishikawa"}
hits_all = defaultdict(lambda: np.zeros(n_enh, dtype=bool))
hits_epi = defaultdict(lambda: np.zeros(n_enh, dtype=bool))
hits_a549 = defaultdict(lambda: np.zeros(n_enh, dtype=bool))

t0 = time.time()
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
            if le[k] >= s and ls[k] <= e:
                matched.append(int(lx[k]))
            k -= 1
        if not matched: continue
        cells = set(p[5].split(","))
        ha = hits_all[tf]
        for idx in matched: ha[idx] = True
        if cells & EPI_CELLS:
            he = hits_epi[tf]
            for idx in matched: he[idx] = True
        if "A549" in cells:
            hl = hits_a549[tf]
            for idx in matched: hl[idx] = True
print(f"Full 12,303-enhancer ENCODE ChIP-seq scan done in {time.time()-t0:.1f}s", flush=True)

def cmh10(vec, m1, m2):
    tabs = []
    for b in range(10):
        mb1, mb2 = m1 & (acc_bins == b), m2 & (acc_bins == b)
        if mb1.sum() == 0 or mb2.sum() == 0: continue
        a = int(vec[mb1].sum()); b_ = int(mb1.sum() - a)
        c = int(vec[mb2].sum()); d = int(mb2.sum() - c)
        tabs.append(np.array([[a, b_], [c, d]], dtype=np.float64))
    st = StratifiedTable(tabs)
    return float(st.oddsratio_pooled), float(st.test_null_odds().pvalue)

for lbl, hd, fn in [
    ("ALL-BIOSAMPLE ENCODE ChIP (10-Decile Acc-Stratified CMH vs ALL 12,061 Pure-Epi Enhancers)", hits_all, "encode_chip_12k_acc10_all.csv"),
    ("EPITHELIAL-ONLY ENCODE ChIP (10-Decile Acc-Stratified CMH vs ALL 12,061 Pure-Epi Enhancers)", hits_epi, "encode_chip_12k_acc10_epi.csv"),
    ("LUNG A549 ENCODE ChIP (10-Decile Acc-Stratified CMH vs ALL 12,061 Pure-Epi Enhancers)", hits_a549, "encode_chip_12k_acc10_a549.csv"),
]:
    rows = []
    for tf, vec in hd.items():
        if vec.sum() < 50: continue
        or_r, p_r = cmh10(vec, is_up, is_rest)
        or_d, p_d = cmh10(vec, is_up, is_dn)
        rows.append({"tf": tf, "up_pct": round(100*vec[is_up].mean(), 1), "rest_pct": round(100*vec[is_rest].mean(), 1), "dn_pct": round(100*vec[is_dn].mean(), 1),
                     "OR_UPvREST": round(or_r, 2), "p_UPvREST": p_r, "OR_UPvDN": round(or_d, 2), "p_UPvDN": p_d})
    df = pd.DataFrame(rows)
    df["q_UPvREST"] = multipletests(df["p_UPvREST"], method="fdr_bh")[1]
    df["q_UPvDN"] = multipletests(df["p_UPvDN"], method="fdr_bh")[1]
    df = df.sort_values(["p_UPvREST", "OR_UPvREST"], ascending=[True, False])
    df.to_csv(os.path.join(OUT_DIR, fn), index=False)
    print(f"\n=== {lbl} (Tested {len(df)} TFs) ===")
    print("  TOP ENRICHED (OR > 1):")
    print(df[df["OR_UPvREST"] > 1].head(12)[["tf", "up_pct", "rest_pct", "dn_pct", "OR_UPvREST", "q_UPvREST", "OR_UPvDN", "q_UPvDN"]].to_string(index=False))
    print("  TOP DEPLETED (OR < 1):")
    print(df[df["OR_UPvREST"] < 1].head(6)[["tf", "up_pct", "rest_pct", "dn_pct", "OR_UPvREST", "q_UPvREST", "OR_UPvDN", "q_UPvDN"]].to_string(index=False))
