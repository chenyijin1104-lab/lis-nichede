import os, gzip, tarfile
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats

D = r"./data_raw\nature_expansion_s7_10\perturb"
BASE = r".\results"
OUT = os.path.join(BASE, "stage7b_wetlab_perturbations")
os.makedirs(OUT, exist_ok=True)

# Load Universal 4-Organ Epithelial Attractor UP (58) & DN (16) + 8-Layer Core (34)
u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()
mal = pd.read_csv(os.path.join(BASE, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
core3 = mal[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos"]].dropna()
attr3_up = core3[(core3["Liver_HepC6"] > 1.0) & (core3["Kidney_aPT"] > 1.0) & (core3["Lung_KRT17pos"] > 0.2)].index.tolist()
attr3_dn = core3[(core3["Liver_HepC6"] < -0.5) & (core3["Kidney_aPT"] < -0.5) & (core3["Lung_KRT17pos"] < -0.1)].index.tolist()

def eval_lfc_series(lfc_s, label):
    lfc_s = lfc_s.dropna()
    iu, ou = lfc_s.index.intersection(u4_up), lfc_s.index.difference(u4_up)
    idn, odn = lfc_s.index.intersection(u4_dn), lfc_s.index.difference(u4_dn)
    pu = stats.mannwhitneyu(lfc_s.loc[iu], lfc_s.loc[ou]).pvalue
    pdn = stats.mannwhitneyu(lfc_s.loc[idn], lfc_s.loc[odn]).pvalue if len(idn) >= 5 else np.nan
    iu3, ou3 = lfc_s.index.intersection(attr3_up), lfc_s.index.difference(attr3_up)
    pu3 = stats.mannwhitneyu(lfc_s.loc[iu3], lfc_s.loc[ou3]).pvalue
    pct_down = (lfc_s.loc[iu] < 0).mean() * 100
    pct_up = (lfc_s.loc[iu] > 0).mean() * 100
    print(f"  {label:46s} | 4-Org UP(n={len(iu):2d}): med={lfc_s.loc[iu].median():+.3f} (bg={lfc_s.loc[ou].median():+.3f}, >0:{pct_up:4.1f}%, <0:{pct_down:4.1f}%, MW p={pu:.2e}) | 3-Org UP(n={len(iu3):2d}) p={pu3:.2e} | DN(n={len(idn):2d}) med={lfc_s.loc[idn].median():+.3f} (p={pdn:.2e})")
    return {"arm": label, "n_u4_up": len(iu), "med_u4_up": float(lfc_s.loc[iu].median()), "med_bg": float(lfc_s.loc[ou].median()), "p_u4_up": float(pu), "pct_pos": float(pct_up), "pct_neg": float(pct_down), "med_u4_dn": float(lfc_s.loc[idn].median()), "p_u4_dn": float(pdn)}

summary = []

# ==================== 1. GSE347695: Selective Fra1/AP-1 Antagonist (ST712) across human epithelial cell lines ====================
print("=== 1. GSE347695 (2026-12): SELECTIVE FOSL1/Fra1-AP1 ANTAGONIST (ST712) IN HUMAN EPITHELIAL LINES ===")
df347 = pd.read_csv(os.path.join(D, "GSE347695_FPKMs_allSamples.csv.gz"))
print("  Columns:", list(df347.columns))
g347 = df347.drop(columns=["gene_id"]).groupby("gene_name").sum()
g347 = np.log2(g347 + 1.0)
# Detect cell-line prefixes automatically (Vehicle *_0_* vs Treated *_712_*)
veh_cols = [c for c in g347.columns if "_0_" in c]
trt_cols = [c for c in g347.columns if "_712_" in c]
lines = sorted(set(c.split("_")[0] for c in trt_cols))
for ln in lines:
    vc = [c for c in veh_cols if c.startswith(ln + "_")]
    tc = [c for c in trt_cols if c.startswith(ln + "_")]
    if vc and tc:
        lfc = g347[tc].mean(axis=1) - g347[vc].mean(axis=1)
        summary.append(eval_lfc_series(lfc, f"GSE347695 ST712 Fra1/AP1-i [{ln}]"))
lfc_347_all = pd.concat([g347[[c for c in trt_cols if c.startswith(ln + "_")]].mean(axis=1) - g347[[c for c in veh_cols if c.startswith(ln + "_")]].mean(axis=1) for ln in lines], axis=1).mean(axis=1)
summary.append(eval_lfc_series(lfc_347_all, f"GSE347695 ST712 Fra1/AP1-i [ALL {len(lines)} LINES]"))
chk_g = [g for g in ["ITGAV", "ITGB6", "LAMC2", "KRT7", "MMP7", "PMEPA1", "SOX4", "ANXA1", "ANXA2", "TNFRSF12A", "GDF15", "SERPINE1", "CLDN1", "SELENBP1"] if g in lfc_347_all.index]
print("  Key flagship LFC under ST712 (ALL lines):", {g: round(float(lfc_347_all[g]), 2) for g in chk_g})

# ==================== 2. GSE267599: AP-1 Inhibitor (SR11302) in Human Lung Epithelial Cells (A549 & BEAS-2B) ====================
print("\n=== 2. GSE267599 (2026-05): AP-1 INHIBITOR (SR11302) IN HUMAN LUNG EPITHELIAL CELLS ===")
cnt267 = {}
with tarfile.open(os.path.join(D, "GSE267599_RAW.tar")) as tf:
    for mem in tf.getmembers():
        if not mem.name.endswith(".gz"): continue
        raw = gzip.decompress(tf.extractfile(mem).read()).decode("utf-8", errors="ignore").splitlines()
        s = {}
        for l in raw:
            p = l.split("\t")
            if len(p) == 2 and not p[0].startswith("__"):
                s[p[0]] = float(p[1])
        cnt267[mem.name] = s
e267 = pd.DataFrame(cnt267).fillna(0.0)
print("  Samples:", list(e267.columns))
lc267 = np.log2(e267.div(np.maximum(e267.sum(axis=0), 1.0), axis=1) * 1e6 + 1.0)
for nm, trt_k, ctl_k in [
    ("A549 SR11302 vs NT", "A549_SR", "A549_NT"),
    ("BEAS-2B SR11302 vs NT", "B2B_SR", "B2B_NT"),
]:
    tc = [c for c in lc267.columns if trt_k in c]
    cc = [c for c in lc267.columns if ctl_k in c]
    if tc and cc:
        summary.append(eval_lfc_series(lc267[tc].mean(axis=1) - lc267[cc].mean(axis=1), f"GSE267599 {nm}"))

# ==================== 3. GSE351288 (2026-10): TGF-beta1 Induction in Human Alveolar Epithelial A549 ====================
print("\n=== 3. GSE351288 (2026-10): TGF-BETA1 INDUCTION IN HUMAN LUNG EPITHELIAL A549 ===")
df351 = pd.read_csv(os.path.join(D, "GSE351288_A549_counts.tsv.gz"), sep="\t")
# Read GSE351288 series_matrix titles to map A1-A3, M1-M3, Y9_1-3 cleanly!
t351 = {}
with gzip.open(os.path.join(D, "GSE351288_series_matrix.txt.gz"), "rt", errors="ignore") as f:
    for l in f:
        if l.startswith("!Sample_title") or l.startswith("!Sample_characteristics_ch1"):
            print("  META:", l[:140].strip())
c_a = [c for c in df351.columns if c.endswith(("-A1", "-A2", "-A3"))]
c_m = [c for c in df351.columns if c.endswith(("-M1", "-M2", "-M3"))]
c_y = [c for c in df351.columns if "Y9_" in c]
g351 = df351.set_index("gene_name")[c_a + c_m + c_y].groupby(level=0).sum()
lc351 = np.log2(g351.div(np.maximum(g351.sum(axis=0), 1.0), axis=1) * 1e6 + 1.0)
summary.append(eval_lfc_series(lc351[c_m].mean(axis=1) - lc351[c_a].mean(axis=1), "GSE351288 TGF-beta1 (M) vs Ctrl (A) [A549]"))
summary.append(eval_lfc_series(lc351[c_y].mean(axis=1) - lc351[c_m].mean(axis=1), "GSE351288 Osmundacetone (Y9) vs TGFb (M)"))

# ==================== 4. GSE243763 (RNA) + GSE243753 (ATAC): MATRIX STIFFNESS (50 kPa vs 1 kPa) ====================
print("\n=== 4. GSE243763 (RNA) & GSE243753 (ATAC): FIBROTIC MATRIX STIFFNESS (50 kPa vs 1 kPa) ===")
r_st = pd.read_csv(os.path.join(D, "GSE243763_SuppTable2_RNA.csv.gz"))
r_st_g = r_st.groupby("Gene Name")["50kPa"].mean()  # column '50kPa' is log2FC 50kPa vs 1kPa!
summary.append(eval_lfc_series(r_st_g, "GSE243763 Matrix Stiffness (50kPa vs 1kPa) RNA"))

# Check exact hg38 overlap between Matrix-Stiffness-Opened ATAC peaks (GSE243753) and our 12,303 Dual-Organ Pure-Epithelial Enhancers!
a_st = pd.read_csv(os.path.join(D, "GSE243753_SuppTable3_ATAC.csv.gz"))
print("  GSE243753 ATAC cols:", list(a_st.columns))
lfc_col = [c for c in a_st.columns if "50kPa" in c or "logFC" in c or "Log2" in c or "fold" in c.lower()]
print("  Candidate stiffness LFC cols:", lfc_col)

p_epi = pd.read_csv(os.path.join(BASE, "kidney_gse195460_snatac", "clean_dual_organ_pure_epi_enhancers_hg38.csv"), index_col=0)
p_epi["mid"] = (p_epi["start"] + p_epi["end"]) // 2
p_epi["win_start"] = np.maximum(0, p_epi["mid"] - 250)
p_epi["win_end"] = p_epi["win_start"] + 500
is_up = ((p_epi["lfc_Liv_MASH"] > 0.30) & (p_epi["lfc_Liv_ALD_AC"] > 0.30) & (p_epi["lfc_Kid_DN_PT"] > 0.20)).values
is_dn = ((p_epi["lfc_Liv_MASH"] < -0.25) & (p_epi["lfc_Liv_ALD_AC"] < -0.25) & (p_epi["lfc_Kid_DN_PT"] < -0.20)).values

# Map GSE243753 peaks onto 12,303 pure-epi enhancers
enh_by_chr = defaultdict(list)
for i, (_, r) in enumerate(p_epi.iterrows()):
    enh_by_chr[str(r["chr"])].append((int(r["win_start"]), int(r["win_end"]), i))
chr_idx = {c: (np.array([x[0] for x in sorted(l)], np.int64), np.array([x[1] for x in sorted(l)], np.int64), np.array([x[2] for x in sorted(l)], np.int64)) for c, l in enh_by_chr.items()}

if "50kPa" in a_st.columns:
    stiff_lfc = np.full(len(p_epi), np.nan)
    stiff_open = np.zeros(len(p_epi), dtype=bool)
    for _, r in a_st.iterrows():
        ci = chr_idx.get(str(r["Chr"]))
        if ci is None: continue
        s, e = int(r["Start"]), int(r["End"])
        val = float(r["50kPa"])
        ls, le, lx = ci
        k = int(np.searchsorted(ls, e, side="right")) - 1
        while k >= 0 and ls[k] >= s - 5000:
            if le[k] >= s and ls[k] <= e:
                idx = int(lx[k])
                if np.isnan(stiff_lfc[idx]) or abs(val) > abs(stiff_lfc[idx]):
                    stiff_lfc[idx] = val
                if val > 0.5:
                    stiff_open[idx] = True
            k -= 1
    valid = ~np.isnan(stiff_lfc)
    vu = stiff_lfc[valid & is_up]; vr = stiff_lfc[valid & ~is_up]; vd = stiff_lfc[valid & is_dn]
    print(f"  STIFFNESS ATAC OVERLAP (n_overlap={valid.sum():,}/12,303 pure-epi enhancers):")
    print(f"    TRIPLE_UP (n={len(vu)}): med 50kPa LFC={np.median(vu):+.3f} vs REST (n={len(vr)}): {np.median(vr):+.3f} (MW p={stats.mannwhitneyu(vu, vr).pvalue:.2e}) | vs TRIPLE_DN (n={len(vd)}): {np.median(vd):+.3f} (MW p={stats.mannwhitneyu(vu, vd).pvalue:.2e})")
    or_s, p_s = stats.fisher_exact([[stiff_open[is_up].sum(), (~stiff_open[is_up]).sum()], [stiff_open[~is_up].sum(), (~stiff_open[~is_up]).sum()]])
    print(f"    Stiffness-Opened (>+0.5 LFC) Enrichment in TRIPLE_UP: {100*stiff_open[is_up].mean():.1f}% vs REST {100*stiff_open[~is_up].mean():.1f}% (OR={or_s:.2f}, Fisher p={p_s:.2e})")

pd.DataFrame(summary).to_csv(os.path.join(OUT, "stage7b_wetlab_perturbation_summary.csv"), index=False)
