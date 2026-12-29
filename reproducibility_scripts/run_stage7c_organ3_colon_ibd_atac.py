import os, gzip, tarfile, re
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats

D = r"./data_raw\nature_expansion_s7_10\organ3_colon_atac"
BASE = r".\results"
OUT = os.path.join(BASE, "stage7c_organ3_colon_atac")
os.makedirs(OUT, exist_ok=True)

# 1. Parse GSE282442 (n=26 Human IBD Pure Colon Epithelial Organoid ATAC-seq) metadata (title appears BEFORE geo_accession!)
titles, gsms, char_lines = [], [], []
with gzip.open(os.path.join(D, "GSE282442_series_matrix.txt.gz"), "rt", errors="ignore") as f:
    for l in f:
        if l.startswith("!Sample_title"):
            titles = [x.strip('"') for x in l.strip().split("\t")[1:]]
        elif l.startswith("!Sample_geo_accession"):
            gsms = [x.strip('"') for x in l.strip().split("\t")[1:]]
        elif l.startswith("!Sample_characteristics_ch1"):
            char_lines.append([x.strip('"') for x in l.strip().split("\t")[1:]])
meta42 = {g: {"gsm": g, "title": t} for g, t in zip(gsms, titles)}
for vals in char_lines:
    for g, v in zip(gsms, vals):
        if ": " in v:
            k, vv = v.split(": ", 1)
            meta42[g][k.strip().lower()] = vv.strip()
m42 = pd.DataFrame.from_dict(meta42, orient="index")
print("=== GSE282442 COLON IBD PURE EPITHELIAL ORGANOID ATAC-seq (n=%d) ===" % len(m42))
print(m42[["title"] + [c for c in m42.columns if c not in ("gsm", "title")]].to_string())

# 2. Load 12,303 Dual-Organ (Liver + Kidney) Pure-Epithelial 500-bp hg38 Enhancers!
p_epi = pd.read_csv(os.path.join(BASE, "kidney_gse195460_snatac", "clean_dual_organ_pure_epi_enhancers_hg38.csv"), index_col=0)
p_epi["mid"] = (p_epi["start"] + p_epi["end"]) // 2
p_epi["win_start"] = np.maximum(0, p_epi["mid"] - 250)
p_epi["win_end"] = p_epi["win_start"] + 500
n_enh = len(p_epi)
enh_by_chr = defaultdict(list)
for i, (_, r) in enumerate(p_epi.iterrows()):
    enh_by_chr[str(r["chr"])].append((int(r["win_start"]), int(r["win_end"]), i))
chr_idx = {c: (np.array([x[0] for x in sorted(l)], np.int64), np.array([x[1] for x in sorted(l)], np.int64), np.array([x[2] for x in sorted(l)], np.int64)) for c, l in enh_by_chr.items()}

# 3. Project all 26 Human Colon Epithelial Organoid MACS2 peak tracks onto exact 12,303 hg38 enhancers
# Record BOTH binary peak presence AND max MACS2 peak score (-log10 p / fold)!
scores_mat = {}
pres_mat = {}
with tarfile.open(os.path.join(D, "GSE282442_RAW.tar")) as tf:
    for mem in tf.getmembers():
        if not mem.name.endswith(".gz"): continue
        gsm = mem.name.split("_")[0]
        raw = gzip.decompress(tf.extractfile(mem).read()).decode("utf-8", errors="ignore").splitlines()
        sc = np.zeros(n_enh, dtype=np.float32)
        pr = np.zeros(n_enh, dtype=np.int8)
        n_pk = 0
        for line in raw:
            if line.startswith(("track", "browser", "#")) or not line: continue
            p = line.split("\t")
            if len(p) < 5: continue
            n_pk += 1
            ci = chr_idx.get(p[0])
            if ci is None: continue
            s, e, val = int(p[1]), int(p[2]), float(p[4])
            ls, le, lx = ci
            k = int(np.searchsorted(ls, e, side="right")) - 1
            while k >= 0 and ls[k] >= s - 5000:
                if le[k] >= s and ls[k] <= e:
                    idx = int(lx[k])
                    pr[idx] = 1
                    if val > sc[idx]: sc[idx] = val
                k -= 1
        scores_mat[gsm] = sc
        pres_mat[gsm] = pr

S_df = pd.DataFrame(scores_mat, index=p_epi.index)
P_df = pd.DataFrame(pres_mat, index=p_epi.index)

# Collapse technical replicates strictly to SUBJECT x INFLAMMATION_STATUS (zero replicate pseudoreplication!)
m42["subj"] = m42["title"].str.extract(r"Subject\s+(\S+)|^(\d+)")[0].fillna(m42["title"].str.split().str[0])
m42["status"] = np.where(m42["title"].str.contains("Noninflamed|_NI", case=False), "NI",
                np.where(m42["title"].str.contains("Inflamed|_PI|Previously", case=False), "PI", "Other"))
print("\nCollapsed subject x status counts:", m42.groupby(["status"]).size().to_dict(), "Unique subjects:", m42.groupby("status")["subj"].nunique().to_dict())

# Quantile/library normalize peak scores per sample, then average replicates per subject x status
S_norm = S_df.div(np.maximum(S_df.mean(axis=0), 1e-3), axis=1)
S_log = np.log2(S_norm + 1.0)
pi_gsms = [g for g in m42[m42["status"] == "PI"].index if g in S_log.columns]
ni_gsms = [g for g in m42[m42["status"] == "NI"].index if g in S_log.columns]

# Subject-level collapse
pi_subj = {}
for subj, grp in m42.loc[pi_gsms].groupby("subj"):
    pi_subj[subj] = S_log[grp.index].mean(axis=1)
ni_subj = {}
for subj, grp in m42.loc[ni_gsms].groupby("subj"):
    ni_subj[subj] = S_log[grp.index].mean(axis=1)
pi_df = pd.DataFrame(pi_subj)
ni_df = pd.DataFrame(ni_subj)
colon_lfc = pi_df.mean(axis=1) - ni_df.mean(axis=1)
colon_pres_pi = P_df[pi_gsms].mean(axis=1)
colon_pres_ni = P_df[ni_gsms].mean(axis=1)
colon_dp = colon_pres_pi - colon_pres_ni

is_up = ((p_epi["lfc_Liv_MASH"] > 0.30) & (p_epi["lfc_Liv_ALD_AC"] > 0.30) & (p_epi["lfc_Kid_DN_PT"] > 0.20)).values
is_dn = ((p_epi["lfc_Liv_MASH"] < -0.25) & (p_epi["lfc_Liv_ALD_AC"] < -0.25) & (p_epi["lfc_Kid_DN_PT"] < -0.20)).values

# Check 3-ORGAN EXPERIMENTAL EPITHELIAL CHROMATIN CONVERGENCE!
act_col = (P_df.sum(axis=1) >= 3).values
print(f"\n=== 3RD EPITHELIAL ORGAN EXPERIMENTAL CHROMATIN (COLON IBD ORGANOID ATAC-seq: PI n={pi_df.shape[1]} vs NI n={ni_df.shape[1]} SUBJECTS) ===")
print(f"  Dual-Organ (Liver+Kidney) Pure-Epi Enhancers ALSO physically open in Human Colon Epithelium: {act_col.sum():,}/{n_enh:,} ({100*act_col.mean():.1f}%)")
print(f"  In TRIPLE_UP (n=242): {100*act_col[is_up].mean():.1f}% physically open in Human Colon Epithelium vs TRIPLE_DN (n=1023): {100*act_col[is_dn].mean():.1f}% (Fisher p={stats.fisher_exact([[act_col[is_up].sum(), (~act_col[is_up]).sum()], [act_col[is_dn].sum(), (~act_col[is_dn]).sum()]])[1]:.2e})")
print(f"  Colon IBD PI-vs-NI ATAC score LFC:")
print(f"    TRIPLE_UP (n={is_up.sum()}): med={colon_lfc.values[is_up].median() if hasattr(colon_lfc.values[is_up],'median') else np.median(colon_lfc.values[is_up]):+.4f} vs REST: {np.median(colon_lfc.values[~is_up]):+.4f} (MW p={stats.mannwhitneyu(colon_lfc.values[is_up], colon_lfc.values[~is_up]).pvalue:.2e}) | vs TRIPLE_DN: {np.median(colon_lfc.values[is_dn]):+.4f} (MW p={stats.mannwhitneyu(colon_lfc.values[is_up], colon_lfc.values[is_dn]).pvalue:.2e})")
print(f"    Peak presence delta (PI-NI): TRIPLE_UP mean={colon_dp.values[is_up].mean():+.4f} vs TRIPLE_DN mean={colon_dp.values[is_dn].mean():+.4f} (MW p={stats.mannwhitneyu(colon_dp.values[is_up], colon_dp.values[is_dn]).pvalue:.2e})")

for col_ref in ["lfc_Liv_MASH", "lfc_Liv_ALD_AC", "lfc_Kid_DN_PT"]:
    r, p = stats.spearmanr(colon_lfc.values[act_col], p_epi[col_ref].values[act_col])
    print(f"  Peak-level Spearman (active in all 3 organs, n={act_col.sum():,}): Colon IBD ATAC vs {col_ref:15s}: rho={r:+.4f} (p={p:.2e})")

out_p = p_epi.copy()
out_p["colon_ibd_atac_lfc"] = colon_lfc
out_p["colon_ibd_pres_pi"] = colon_pres_pi
out_p["colon_ibd_pres_ni"] = colon_pres_ni
out_p.to_csv(os.path.join(OUT, "three_organ_real_epi_atac_12k_hg38.csv"))

# 4. Also validate paired GSE282444 Human IBD Colon Organoid RNA-seq (PI vs NI)!
rna44 = pd.read_csv(os.path.join(D, "GSE282444_gene_counts.txt.gz"), sep="\t")
pi_c = [c for c in rna44.columns if "_PI_" in c]
ni_c = [c for c in rna44.columns if "_NI_" in c]
if pi_c and ni_c:
    g44 = rna44.set_index("GeneName")[pi_c + ni_c].groupby(level=0).sum()
    lc44 = np.log2(g44.div(np.maximum(g44.sum(axis=0), 1.0), axis=1) * 1e6 + 1.0)
    # Collapse to subject level!
    pi_s = pd.DataFrame({s: lc44[[c for c in pi_c if c.startswith(s + "_")]].mean(axis=1) for s in sorted(set(c.split("_")[0] for c in pi_c))})
    ni_s = pd.DataFrame({s: lc44[[c for c in ni_c if c.startswith(s + "_")]].mean(axis=1) for s in sorted(set(c.split("_")[0] for c in ni_c))})
    lfc44 = pi_s.mean(axis=1) - ni_s.mean(axis=1)
    u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index
    u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index
    iu, ou = lfc44.index.intersection(u4_up), lfc44.index.difference(u4_up)
    idn, odn = lfc44.index.intersection(u4_dn), lfc44.index.difference(u4_dn)
    print(f"\n=== PAIRED GSE282444 IBD COLON EPITHELIAL ORGANOID RNA-seq (PI n={pi_s.shape[1]} vs NI n={ni_s.shape[1]} SUBJECTS) ===")
    print(f"  4-Org UP (n={len(iu)}): med={lfc44.loc[iu].median():+.3f} ({(lfc44.loc[iu]>0).mean()*100:.1f}%>0, MW p={stats.mannwhitneyu(lfc44.loc[iu], lfc44.loc[ou]).pvalue:.2e})")
    print(f"  4-Org DN (n={len(idn)}): med={lfc44.loc[idn].median():+.3f} ({(lfc44.loc[idn]<0).mean()*100:.1f}%<0, MW p={stats.mannwhitneyu(lfc44.loc[idn], lfc44.loc[odn]).pvalue:.2e})")
