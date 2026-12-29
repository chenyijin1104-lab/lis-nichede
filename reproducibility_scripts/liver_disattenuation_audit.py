import os
import numpy as np
import pandas as pd
from scipy import stats

RES_LIV = r"./archive_output"
EXT = os.path.join(RES_LIV, "gse281574_extracted")
OUT_DIR = r".\results"
os.makedirs(OUT_DIR, exist_ok=True)

# Rigorous Split-Half / Donor-Split Reliability Disattenuation on Liver GSE244832 (14 donors) vs GSE281574 (6 pools)
# Formula (Spearman 1904): rho_disattenuated = rho(X, Y) / sqrt(r_XX * r_YY)
# where r_XX = independent split-donor reliability in GSE244832 (even vs odd donors: MASH_A-Norm_A vs MASH_B-Norm_B)
# and   r_YY = independent split-pool reliability in GSE281574 ((AC1-Nor1) vs (AC2-Nor2), zero shared denominator!)
dc24 = pd.read_parquet(os.path.join(RES_LIV, "gse244832_donor_cluster_counts.parquet"))
m24 = pd.read_csv(os.path.join(RES_LIV, "gse244832_donor_cluster_meta.csv"))
rna28_sc = pd.read_csv(os.path.join(EXT, "pb_rna_sample_celltype.csv"), index_col=0)
atac28_sc = pd.read_csv(os.path.join(EXT, "pb_atac_sample_celltype.csv"), index_col=0)
m24_hep_at = pd.read_parquet(os.path.join(RES_LIV, "gse244832_atac_116k_pure_hep.parquet"))
m24_npc_at = pd.read_parquet(os.path.join(RES_LIV, "gse244832_atac_116k_npc.parquet"))

dcond = m24[["orig.ident", "condition"]].drop_duplicates().set_index("orig.ident")["condition"]
n24 = sorted(dcond[dcond == "NORMAL"].index.tolist())
s24 = sorted(dcond[dcond == "NASH"].index.tolist())
# Independent split halves (zero overlapping donors!)
n24_a, n24_b = n24[0::2], n24[1::2]
s24_a, s24_b = s24[0::2], s24[1::2]

samples28 = ["Nor1", "Nor2", "AC1", "AC2", "AH1", "AH2"]
print("=== LIVER SPLIT-HALF RELIABILITY DISATTENUATION (ZERO SHARED DENOMINATOR) ===")
print(f"  GSE244832 split halves: A=({len(s24_a)} NASH vs {len(n24_a)} NORM), B=({len(s24_b)} NASH vs {len(n24_b)} NORM)")
print(f"  GSE281574 split halves: Pool1=(AC1-Nor1), Pool2=(AC2-Nor2) [and AH1-Nor1 vs AH2-Nor2]\n")

rows = []
for lname, cl24, sr28 in [
    ("Hepatocyte", [0, 1, 4, 6, 7], "Hepatocyte"),
    ("HSC", [3, 11, 16], "HSC"),
    ("LSEC", [2, 8, 13, 15, 17], "LSEC"),
    ("Macrophage/KC", [5], "Kupffer_Cell"),
]:
    pb24 = {}
    for d in n24 + s24:
        cols = [f"{d}__C{c}" for c in cl24 if f"{d}__C{c}" in dc24.columns]
        v = dc24[cols].sum(axis=1)
        pb24[d] = np.log2(v / max(v.sum(), 1.0) * 1e6 + 1.0)
    pb24 = pd.DataFrame(pb24, index=dc24.index)
    cols28 = [f"{s}__{sr28}" for s in samples28]
    pb28 = np.log2(rna28_sc[cols28].div(np.maximum(rna28_sc[cols28].sum(axis=0), 1.0), axis=1) * 1e6 + 1.0)
    pb28.columns = samples28

    sh = pb24.index.intersection(pb28.index)
    ex = (pb24.loc[sh].max(axis=1) >= 2.0) & (pb28.loc[sh].max(axis=1) >= 2.0)
    sh = sh[ex]

    # Full LFCs
    lfc_mash = pb24.loc[sh, s24].mean(axis=1) - pb24.loc[sh, n24].mean(axis=1)
    lfc_ac = pb28.loc[sh, ["AC1", "AC2"]].mean(axis=1) - pb28.loc[sh, ["Nor1", "Nor2"]].mean(axis=1)
    lfc_ah = pb28.loc[sh, ["AH1", "AH2"]].mean(axis=1) - pb28.loc[sh, ["Nor1", "Nor2"]].mean(axis=1)

    # Split-half reliabilities -> Spearman-Brown full-sample reliability R = 2*r / (1 + r)
    r_mash_half = stats.spearmanr(
        pb24.loc[sh, s24_a].mean(axis=1) - pb24.loc[sh, n24_a].mean(axis=1),
        pb24.loc[sh, s24_b].mean(axis=1) - pb24.loc[sh, n24_b].mean(axis=1),
    )[0]
    r_ac_half = stats.spearmanr(pb28.loc[sh, "AC1"] - pb28.loc[sh, "Nor1"], pb28.loc[sh, "AC2"] - pb28.loc[sh, "Nor2"])[0]
    r_ah_half = stats.spearmanr(pb28.loc[sh, "AH1"] - pb28.loc[sh, "Nor1"], pb28.loc[sh, "AH2"] - pb28.loc[sh, "Nor2"])[0]

    sb = lambda r: (2 * r / (1 + r)) if r > 0 else np.nan
    R_mash, R_ac, R_ah = sb(r_mash_half), sb(r_ac_half), sb(r_ah_half)

    raw_ac = stats.spearmanr(lfc_mash, lfc_ac)[0]
    raw_ah = stats.spearmanr(lfc_mash, lfc_ah)[0]
    dis_ac = raw_ac / np.sqrt(R_mash * R_ac) if (R_mash > 0 and R_ac > 0) else np.nan
    dis_ah = raw_ah / np.sqrt(R_mash * R_ah) if (R_mash > 0 and R_ah > 0) else np.nan

    rows.append({
        "lineage": lname, "n_genes": len(sh),
        "r_half_MASH": r_mash_half, "R_full_MASH": R_mash,
        "r_half_AC": r_ac_half, "R_full_AC": R_ac,
        "r_half_AH": r_ah_half, "R_full_AH": R_ah,
        "raw_MASH_vs_AC": raw_ac, "disattenuated_MASH_vs_AC": dis_ac,
        "raw_MASH_vs_AH": raw_ah, "disattenuated_MASH_vs_AH": dis_ah,
    })
    print(f"  {lname:14s} (n={len(sh):5d}) | Rel(MASH={R_mash:.3f}, AC={R_ac:.3f}, AH={R_ah:.3f}) | MASH_vs_AC: raw={raw_ac:+.3f} -> true={dis_ac:+.3f} | MASH_vs_AH: raw={raw_ah:+.3f} -> true={dis_ah:+.3f}")

pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "liver_disattenuated_convergence.csv"), index=False)
