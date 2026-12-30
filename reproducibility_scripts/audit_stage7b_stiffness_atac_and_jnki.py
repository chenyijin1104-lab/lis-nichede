import os, gzip, tarfile
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats

D = r"./data_raw\nature_expansion_s7_10\perturb"
BASE = r".\results"
u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()

# 1. GSE267599: Check ALL arms including JNK inhibitor (Jnki) in A549 & normal human bronchial BEAS-2B (B2B)!
cnt = {}
with tarfile.open(os.path.join(D, "GSE267599_RAW.tar")) as tf:
    for mem in tf.getmembers():
        if not mem.name.endswith(".gz"): continue
        s = {}
        for l in gzip.decompress(tf.extractfile(mem).read()).decode("utf-8", errors="ignore").splitlines():
            p = l.split("\t")
            if len(p) == 2 and not p[0].startswith("__"): s[p[0]] = float(p[1])
        cnt[mem.name] = s
e267 = pd.DataFrame(cnt).fillna(0.0)
lc = np.log2(e267.div(np.maximum(e267.sum(axis=0), 1.0), axis=1) * 1e6 + 1.0)
print("=== 1. GSE267599 FULL ARMS (SR11302 AP-1i & JNKi IN A549 AND NORMAL HUMAN BEAS-2B) ===")
for lbl, t_k, c_k in [
    ("A549 SR11302 vs NT", "A549_SR11302", "A549_NT"),
    ("A549 JNKi vs NT", "A549_Jnki", "A549_NT"),
    ("BEAS-2B SR11302 vs NT", "B2B_SR11302", "B2B_1"),
    ("BEAS-2B JNKi vs NT", "B2B_Jnki", "B2B_1"),
]:
    tc = [c for c in lc.columns if t_k in c]
    cc = [c for c in lc.columns if (c_k in c if c_k != "B2B_1" else ("B2B_1" in c or "B2B_2" in c))]
    lfc = lc[tc].mean(axis=1) - lc[cc].mean(axis=1)
    iu, ou = lfc.index.intersection(u4_up), lfc.index.difference(u4_up)
    idn, odn = lfc.index.intersection(u4_dn), lfc.index.difference(u4_dn)
    pu = stats.mannwhitneyu(lfc.loc[iu], lfc.loc[ou]).pvalue
    pdn = stats.mannwhitneyu(lfc.loc[idn], lfc.loc[odn]).pvalue
    print(f"  {lbl:25s} | 4-Org UP(n={len(iu)}): med={lfc.loc[iu].median():+.3f} (<0:{(lfc.loc[iu]<0).mean()*100:4.1f}%, MW p={pu:.2e}) | DN(n={len(idn)}): med={lfc.loc[idn].median():+.3f} (p={pdn:.2e})")

# 2. GSE243753 Matrix Stiffness (50 kPa vs 1 kPa) ATAC-seq exact hg38 overlap onto 12,303 Dual-Organ Pure-Epithelial Enhancers!
a_st = pd.read_csv(os.path.join(D, "GSE243753_SuppTable3_ATAC.csv.gz"))
c1k = [c for c in a_st.columns if c.startswith("1kPa_")]
c50k = [c for c in a_st.columns if c.startswith("50kPa_")]
# Recompute clean log2FC(50kPa / 1kPa) directly from normalized tag counts so sign direction is 100% verified!
a_st["lfc_50v1"] = np.log2((a_st[c50k].mean(axis=1) + 1.0) / (a_st[c1k].mean(axis=1) + 1.0))
print(f"\n=== 2. GSE243753 MATRIX STIFFNESS ATAC (50 kPa vs 1 kPa, n_peaks={len(a_st):,}) ===")
print(f"  Sign check: corr(recomputed lfc_50v1, table LFC) = {stats.spearmanr(a_st['lfc_50v1'], a_st['LFC'].fillna(0)).statistic:+.4f}")

p_epi = pd.read_csv(os.path.join(BASE, "kidney_gse195460_snatac", "clean_dual_organ_pure_epi_enhancers_hg38.csv"), index_col=0)
p_epi["mid"] = (p_epi["start"] + p_epi["end"]) // 2
p_epi["win_start"] = np.maximum(0, p_epi["mid"] - 250)
p_epi["win_end"] = p_epi["win_start"] + 500
is_up = ((p_epi["lfc_Liv_MASH"] > 0.30) & (p_epi["lfc_Liv_ALD_AC"] > 0.30) & (p_epi["lfc_Kid_DN_PT"] > 0.20)).values
is_dn = ((p_epi["lfc_Liv_MASH"] < -0.25) & (p_epi["lfc_Liv_ALD_AC"] < -0.25) & (p_epi["lfc_Kid_DN_PT"] < -0.20)).values

enh_by_chr = defaultdict(list)
for i, (_, r) in enumerate(p_epi.iterrows()):
    enh_by_chr[str(r["chr"])].append((int(r["win_start"]), int(r["win_end"]), i))
chr_idx = {c: (np.array([x[0] for x in sorted(l)], np.int64), np.array([x[1] for x in sorted(l)], np.int64), np.array([x[2] for x in sorted(l)], np.int64)) for c, l in enh_by_chr.items()}

stiff_lfc = np.full(len(p_epi), np.nan)
stiff_open = np.zeros(len(p_epi), dtype=bool)
for chrom, s, e, val, fdr in zip(a_st["Chr"], a_st["Start"], a_st["End"], a_st["lfc_50v1"], a_st["FDR"].fillna(1.0)):
    ci = chr_idx.get(str(chrom))
    if ci is None: continue
    s, e = int(s), int(e)
    ls, le, lx = ci
    k = int(np.searchsorted(ls, e, side="right")) - 1
    while k >= 0 and ls[k] >= s - 5000:
        if le[k] >= s and ls[k] <= e:
            idx = int(lx[k])
            if np.isnan(stiff_lfc[idx]) or abs(val) > abs(stiff_lfc[idx]):
                stiff_lfc[idx] = val
            if val > 0.5 and fdr < 0.05:
                stiff_open[idx] = True
        k -= 1

valid = ~np.isnan(stiff_lfc)
vu, vr, vd = stiff_lfc[valid & is_up], stiff_lfc[valid & ~is_up], stiff_lfc[valid & is_dn]
print(f"  Overlap with 12,303 Dual-Organ Pure-Epithelial hg38 Enhancers: n={valid.sum():,}")
print(f"  TRIPLE_UP (n={len(vu)}): med 50kPa/1kPa LFC={np.median(vu):+.3f} vs REST (n={len(vr)}): {np.median(vr):+.3f} (MW p={stats.mannwhitneyu(vu, vr).pvalue:.2e}) | vs TRIPLE_DN (n={len(vd)}): {np.median(vd):+.3f} (MW p={stats.mannwhitneyu(vu, vd).pvalue:.2e})")
or_r, p_r = stats.fisher_exact([[stiff_open[is_up].sum(), (~stiff_open[is_up]).sum()], [stiff_open[~is_up].sum(), (~stiff_open[~is_up]).sum()]])
or_d, p_d = stats.fisher_exact([[stiff_open[is_up].sum(), (~stiff_open[is_up]).sum()], [stiff_open[is_dn].sum(), (~stiff_open[is_dn]).sum()]])
print(f"  FDR<0.05 Stiffness-Opened (>+0.5 LFC) in TRIPLE_UP: {100*stiff_open[is_up].mean():.1f}% vs REST {100*stiff_open[~is_up].mean():.1f}% (OR={or_r:.2f}, p={p_r:.2e}) vs TRIPLE_DN {100*stiff_open[is_dn].mean():.1f}% (OR={or_d:.2f}, p={p_d:.2e})")
