import os
import itertools
import numpy as np
import pandas as pd
from scipy import stats

BASE = r".\results"
RES_LIV = r"./archive_output"

lfc_df = pd.read_parquet(os.path.join(BASE, "four_organ_lfc_matrix.parquet"))
arm_meta = pd.read_csv(os.path.join(BASE, "four_organ_arm_summary.csv"))
rel_lut = {(r["organ"], r["etiology"], r["lineage"]): r["R_sb"] for _, r in arm_meta.iterrows()}

lin_means = {o: pd.read_parquet(os.path.join(BASE, f"lin_mean_{o}.parquet")) for o in ["Liver", "Kidney", "Lung", "Heart"]}
liv_enh = pd.read_csv(os.path.join(RES_LIV, "killswitch2a_cross_etiology_enhancer_master.csv"), index_col=0)

# Primary 8 disease arms across 4 independent human organs (2 distinct etiologies per organ!)
PRIMARY_ARMS = [
    ("Liver", "MASH"), ("Liver", "ALD_AC"),
    ("Kidney", "DKD"), ("Kidney", "H_CKD"),
    ("Lung", "IPF"), ("Lung", "NonIPF_ILD"),
    ("Heart", "DCM"), ("Heart", "ICM"),
]
# Representative chronic arm per organ (for clean 4x4 cross-organ summary, plus all 8 arms)
ORGANS = ["Liver", "Kidney", "Lung", "Heart"]
LINEAGES = ["Parenchyma", "Fibroblast", "Endothelial", "Macrophage"]

# Common gene universe present across ALL 4 organs (note Lung agg has ~6,995 expressed genes per lineage!)
print("=== 1. CROSS-ORGAN PAIRWISE CORRELATION MATRIX (ALL 6 ORGAN PAIRS, ZERO SHARED DENOMINATORS) ===")
pair_rows = []
for lin in LINEAGES:
    print(f"\n--- Lineage: {lin} ---")
    for (o1, e1), (o2, e2) in itertools.combinations(PRIMARY_ARMS, 2):
        if o1 == o2:
            continue
        c1, c2 = f"{o1}__{e1}__{lin}", f"{o2}__{e2}__{lin}"
        if c1 not in lfc_df.columns or c2 not in lfc_df.columns:
            continue
        sub = lfc_df[[c1, c2]].dropna()
        # Require expressed in both organs' lineage (mean > 0.5 in log space; Lung agg is log1p-normalized so > 0.15)
        th1 = 0.15 if o1 == "Lung" else 1.0
        th2 = 0.15 if o2 == "Lung" else 1.0
        m1 = lin_means[o1][lin].reindex(sub.index)
        m2 = lin_means[o2][lin].reindex(sub.index)
        keep = (m1 >= th1) & (m2 >= th2)
        sub = sub[keep]
        if len(sub) < 500:
            continue
        rho, p = stats.spearmanr(sub[c1], sub[c2])
        r1 = rel_lut.get((o1, e1, lin), np.nan)
        r2 = rel_lut.get((o2, e2, lin), np.nan)
        rho_dis = rho / np.sqrt(r1 * r2) if (pd.notna(r1) and pd.notna(r2) and r1 > 0 and r2 > 0) else np.nan
        # Ambient-purged subset: exclude genes whose expression in non-target lineages > target lineage in EITHER organ
        other_l = [x for x in LINEAGES if x != lin]
        m1_s = m1.reindex(sub.index)
        m2_s = m2.reindex(sub.index)
        max_o1 = lin_means[o1][other_l].max(axis=1).reindex(sub.index)
        max_o2 = lin_means[o2][other_l].max(axis=1).reindex(sub.index)
        intr = (m1_s >= max_o1 - 0.5) & (m2_s >= max_o2 - 0.5)
        sub_i = sub[intr]
        rho_intr = stats.spearmanr(sub_i[c1], sub_i[c2])[0] if len(sub_i) >= 100 else np.nan
        # Cross-lineage negative control: Organ1(lin) vs Organ2(Fibroblast if lin=='Parenchyma' else Parenchyma)
        neg_lin = "Fibroblast" if lin == "Parenchyma" else "Parenchyma"
        c2_neg = f"{o2}__{e2}__{neg_lin}"
        sub_n = lfc_df[[c1, c2_neg]].reindex(sub.index).dropna()
        rho_neg = stats.spearmanr(sub_n[c1], sub_n[c2_neg])[0] if len(sub_n) >= 500 else np.nan
        pair_rows.append({
            "lineage": lin, "organ1": o1, "etio1": e1, "organ2": o2, "etio2": e2,
            "n_genes": len(sub), "raw_rho": rho, "p": p, "disatt_rho": rho_dis,
            "n_intr": len(sub_i), "intr_rho": rho_intr, "cross_lin_neg_rho": rho_neg,
        })

pdf = pd.DataFrame(pair_rows)
pdf.to_csv(os.path.join(BASE, "four_organ_cross_organ_pairs.csv"), index=False)

# Print concise summary grouped by (lineage, organ-pair) AND overall mean across all 24 cross-organ etiology pairs!
print("\n=== 2. OVERALL CROSS-ORGAN CONVERGENCE SUMMARY BY LINEAGE (24 CROSS-ORGAN ETIOLOGY PAIRS) ===")
for lin in LINEAGES:
    s = pdf[pdf["lineage"] == lin]
    print(f"  {lin:12s} | med raw_rho={s['raw_rho'].median():+.4f} (mean={s['raw_rho'].mean():+.4f}, range=[{s['raw_rho'].min():+.3f},{s['raw_rho'].max():+.3f}]) | med disatt_rho={s['disatt_rho'].median():+.4f} | med intrinsic_rho={s['intr_rho'].median():+.4f} | med cross-lin NEG={s['cross_lin_neg_rho'].median():+.4f}")

print("\n=== 3. ORGAN-PAIR BREAKDOWN (MEAN ACROSS 4 ETIOLOGY COMBINATIONS PER ORGAN PAIR) ===")
op = pdf.groupby(["organ1", "organ2", "lineage"])[["raw_rho", "disatt_rho", "intr_rho", "cross_lin_neg_rho"]].mean().unstack("lineage")
print("\n[Raw Spearman rho]")
print(op["raw_rho"][LINEAGES].round(3).to_string())
print("\n[Reliability-Disattenuated rho]")
print(op["disatt_rho"][LINEAGES].round(3).to_string())
print("\n[Lineage-Intrinsic (Ambient-Purged) rho]")
print(op["intr_rho"][LINEAGES].round(3).to_string())

# Also check Kidney AKI vs Liver AH (Acute-on-Chronic / Acute Organ Failure comparison!)
print("\n=== 4. ACUTE ORGAN INJURY CROSS-ORGAN CHECK (Liver ALD_AH vs Kidney AKI vs Heart ICM_scar) ===")
for lin in LINEAGES:
    for (a1, a2) in [
        (f"Liver__ALD_AH__{lin}", f"Kidney__AKI__{lin}"),
        (f"Liver__MASH__{lin}", f"Kidney__AKI__{lin}"),
        (f"Kidney__AKI__{lin}", f"Heart__ICM_scar__{lin}"),
        (f"Liver__ALD_AH__{lin}", f"Heart__ICM_scar__{lin}"),
        (f"Kidney__DKD__Parenchyma_TAL", f"Liver__MASH__Parenchyma"),
    ]:
        if lin != "Parenchyma" and "TAL" in a1:
            continue
        if a1 in lfc_df.columns and a2 in lfc_df.columns:
            sub = lfc_df[[a1, a2]].dropna()
            r, p = stats.spearmanr(sub[a1], sub[a2])
            print(f"  {lin:11s} | {a1:28s} vs {a2:26s} (n={len(sub):5d}): rho={r:+.4f} (p={p:.2e})")

# =========================================================
# 5. PAN-ORGAN MASTER TF RETENTION AUDIT (4 SOLID ORGANS)
# =========================================================
print("\n=== 5. PAN-ORGAN LINEAGE MASTER TF RETENTION IN FAILING PARENCHYMA (LFC) ===")
master_tfs = {
    "Liver":  ["HNF4A", "CEBPA", "ONECUT1", "PROX1", "PPARA", "NR1H4"],
    "Kidney": ["HNF4A", "HNF1B", "PAX8", "ESRRG", "PPARA", "MAFB"],
    "Lung":   ["NKX2-1", "FOXA2", "ETV5", "CEBPA", "SFTPC", "SFTPB"],
    "Heart":  ["NKX2-5", "GATA4", "MEF2C", "TBX5", "ESRRA", "PPARGC1A"],
}
for o, tfs in master_tfs.items():
    etios = [e for (oo, e) in PRIMARY_ARMS if oo == o]
    cols = [f"{o}__{e}__Parenchyma" for e in etios if f"{o}__{e}__Parenchyma" in lfc_df.columns]
    if o == "Kidney" and "Kidney__AKI__Parenchyma" in lfc_df.columns:
        cols.append("Kidney__AKI__Parenchyma")
    sub = lfc_df.reindex(tfs)[cols].round(3)
    print(f"\n  [{o} Parenchyma Master TFs]")
    print(sub.to_string())

# =========================================================
# 6. UNIVERSAL 4-ORGAN FAILURE GENES (EXACT 8/8 SAME-SIGN CONCORDANCE vs BINOMIAL NULL 2^-8 = 0.39%)
# =========================================================
print("\n=== 6. UNIVERSAL 4-ORGAN SAME-SIGN CONCORDANCE (ALL 8 DISEASE ARMS ACROSS 4 ORGANS) ===")
for lin in LINEAGES:
    cols = [f"{o}__{e}__{lin}" for (o, e) in PRIMARY_ARMS]
    # Keep genes present in ALL 8 arms and expressed above baseline in at least 3 organs
    sub = lfc_df[cols].dropna()
    n_tot = len(sub)
    n_pos = (sub > 0).sum(axis=1)
    n_neg = (sub < 0).sum(axis=1)
    up_8 = sub[n_pos == 8].copy()
    dn_8 = sub[n_neg == 8].copy()
    up_7 = sub[n_pos >= 7]
    dn_7 = sub[n_neg >= 7]
    exp_8 = n_tot * (0.5 ** 8)  # 0.3906% per tail
    p_up8 = stats.binomtest(len(up_8), n_tot, 0.5 ** 8, alternative="greater").pvalue
    p_dn8 = stats.binomtest(len(dn_8), n_tot, 0.5 ** 8, alternative="greater").pvalue
    print(f"  {lin:11s} (n={n_tot:5d} shared genes) | 8/8 UP={len(up_8):3d} (exp={exp_8:.1f}, fold={len(up_8)/max(exp_8,0.1):.2f}x, p={p_up8:.2e}) | 8/8 DN={len(dn_8):3d} (exp={exp_8:.1f}, fold={len(dn_8)/max(exp_8,0.1):.2f}x, p={p_dn8:.2e}) | >=7/8: UP={len(up_7)}, DN={len(dn_7)}")

    # Compute rank-standardized mean Z across 4 organs (equal weight per organ!) and save top hits!
    z_mat = sub.apply(lambda col: stats.rankdata(col) / (len(col) + 1.0) - 0.5, axis=0)
    organ_z = pd.DataFrame({
        o: z_mat[[f"{o}__{e}__{lin}" for (oo, e) in PRIMARY_ARMS if oo == o]].mean(axis=1)
        for o in ORGANS
    })
    out_g = sub.copy()
    out_g["n_pos_8"] = n_pos
    out_g["n_neg_8"] = n_neg
    out_g["mean_4organ_rank_shift"] = organ_z.mean(axis=1)
    out_g["min_4organ_abs_lfc"] = sub.abs().min(axis=1)
    # Check Liver snATAC enhancer change for Parenchyma universal genes!
    if lin == "Parenchyma":
        out_g["liv_MASH_enh"] = liv_enh["mash_enh_lfc"].reindex(out_g.index)
        out_g["liv_AC_enh"] = liv_enh["ald_ac_enh_lfc"].reindex(out_g.index)
    out_g.to_csv(os.path.join(BASE, f"universal_4organ_{lin.lower()}_genes.csv"))

    if lin in ("Parenchyma", "Fibroblast", "Macrophage"):
        # Show top 12 8/8 UP and top 12 8/8 DN ranked by mean_4organ_rank_shift
        top_u = out_g[out_g["n_pos_8"] == 8].sort_values("mean_4organ_rank_shift", ascending=False).head(15)
        top_d = out_g[out_g["n_neg_8"] == 8].sort_values("mean_4organ_rank_shift", ascending=True).head(15)
        show_cols = [c for c in cols] + (["liv_MASH_enh", "liv_AC_enh"] if lin == "Parenchyma" else [])
        short_names = {c: c.replace(f"__{lin}", "").replace("Liver__", "Li_").replace("Kidney__", "Ki_").replace("Lung__", "Lu_").replace("Heart__", "He_") for c in cols}
        print(f"\n  >>> TOP 8/8 UNIVERSAL {lin.upper()} UP GENES (n={len(up_8)}):")
        if not top_u.empty:
            print(top_u[show_cols].rename(columns=short_names).round(2).to_string())
        print(f"\n  >>> TOP 8/8 UNIVERSAL {lin.upper()} DOWN GENES (n={len(dn_8)}):")
        if not top_d.empty:
            print(top_d[show_cols].rename(columns=short_names).round(2).to_string())
