import os, json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

PQ_P = r"./data_raw\stage12_nature_upgrade_pilot\replogle_nadig_hf\all_delta.parquet"
RES_OUT = r".\results\stage12_perturbseq_pilot"
os.makedirs(RES_OUT, exist_ok=True)
BASE_RES = r".\results"

u4_up = pd.read_csv(os.path.join(BASE_RES, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE_RES, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
u4_up = [g for g in u4_up if g not in ECM_BAN]
u4_dn = [g for g in u4_dn if g not in ECM_BAN]

CC_GENES = ["MKI67", "TOP2A", "CDK1", "CCNB1", "CCNA2", "PCNA", "MCM2", "MCM6", "BIRC5", "UBE2C"]
ISR_GENES = ["DDIT3", "ATF4", "CHAC1", "TRIB3", "ASNS", "SESN2", "PPP1R15A", "HERPUD1", "HSPA5"]
AP1_GENES = ["FOSL1", "FOSL2", "JUN", "JUND", "JUNB", "FOS", "ATF3"]

pf = pq.ParquetFile(PQ_P)
all_cols = pf.schema.names
gene_cols = [c for c in all_cols if c not in ("cell_line", "gem_group", "gene")]
print(f"Total rows={pf.metadata.num_rows:,} | Row groups={pf.num_row_groups} | Feature genes={len(gene_cols)}", flush=True)

up_c = [g for g in u4_up if g in gene_cols]
dn_c = [g for g in u4_dn if g in gene_cols]
cc_c = [g for g in CC_GENES if g in gene_cols]
isr_c = [g for g in ISR_GENES if g in gene_cols]
ap1_c = [g for g in AP1_GENES if g in gene_cols]
# Deterministic evenly spaced 300-gene background control sample across all 6,546 genes (zero RNG!)
bg_pool = [g for g in gene_cols if g not in set(up_c + dn_c + cc_c + isr_c)]
bg_c = [bg_pool[int(i)] for i in np.linspace(0, len(bg_pool) - 1, 400)]
read_cols = ["cell_line", "gem_group", "gene"] + list(dict.fromkeys(up_c + dn_c + cc_c + isr_c + ap1_c + bg_c))
print(f"Matched features: UP={len(up_c)}/{len(u4_up)}, DN={len(dn_c)}/{len(u4_dn)}, CC={len(cc_c)}, ISR={len(isr_c)}, AP1={len(ap1_c)}, BG={len(bg_c)}", flush=True)
print(f"  UP genes present: {up_c}")
print(f"  DN genes present: {dn_c}", flush=True)

# Stream columnar read (fast & < 1 GB RAM!)
tbl = pq.read_table(PQ_P, columns=read_cols)
df = tbl.to_pandas()
print(f"Loaded table shape={df.shape} | cell_lines={df['cell_line'].value_counts().to_dict()}", flush=True)

# Aggregate per (cell_line, target_gene) across gem_group batches (true gene-level perturbation mean delta!)
val_cols = [c for c in read_cols if c not in ("cell_line", "gem_group", "gene")]
agg = df.groupby(["cell_line", "gene"], as_index=False)[val_cols].mean()
# Also track n_batches per (cell_line, gene)
nb = df.groupby(["cell_line", "gene"]).size().reset_index(name="n_gem_groups")
agg = agg.merge(nb, on=["cell_line", "gene"])
print(f"Aggregated unique (cell_line, target_gene) perturbations: {len(agg):,}", flush=True)

all_res = {}
for cl, sub in agg.groupby("cell_line"):
    sub = sub.reset_index(drop=True)
    # Exclude non-targeting controls if labeled
    nt_mask = sub["gene"].str.contains("non-targeting|NT|ctrl|control", case=False, na=False)
    sub = sub[~nt_mask].reset_index(drop=True)

    X_up = sub[up_c].values
    X_dn = sub[dn_c].values
    X_bg = sub[bg_c].values
    up_mean = np.nanmean(X_up, axis=1)
    dn_mean = np.nanmean(X_dn, axis=1)
    bg_mean = np.nanmean(X_bg, axis=1)
    cc_mean = np.nanmean(sub[cc_c].values, axis=1)
    isr_mean = np.nanmean(sub[isr_c].values, axis=1)
    ap1_mean = np.nanmean(sub[ap1_c].values, axis=1) if ap1_c else np.zeros(len(sub))
    l2_bg = np.sqrt(np.nanmean(X_bg ** 2, axis=1))

    up_exc = up_mean - bg_mean
    dn_exc = dn_mean - bg_mean
    attr_shift = up_exc - dn_exc

    # Strict anti-confounder OLS residualization removing CC + ISR + global L2 perturbation magnitude!
    Z = np.column_stack([np.ones(len(sub)), cc_mean, isr_mean, l2_bg])
    b_u, _, _, _ = np.linalg.lstsq(Z, up_exc, rcond=None)
    up_resid = up_exc - Z @ b_u
    b_a, _, _, _ = np.linalg.lstsq(Z, attr_shift, rcond=None)
    attr_resid = attr_shift - Z @ b_a

    # Standardize residuals to z-score across all ~2,000 knockdowns in this cell line!
    up_resid_z = (up_resid - np.mean(up_resid)) / max(np.std(up_resid), 1e-8)
    attr_resid_z = (attr_resid - np.mean(attr_resid)) / max(np.std(attr_resid), 1e-8)

    # Per-perturbation gene-level MW p-value (UP genes vs 400 BG genes) for top hits
    out = pd.DataFrame({
        "cell_line": cl, "target_gene": sub["gene"].values, "n_gem": sub["n_gem_groups"].values,
        "up_exc": up_exc, "dn_exc": dn_exc, "attr_shift": attr_shift,
        "up_resid_z": up_resid_z, "attr_resid_z": attr_resid_z,
        "ap1_mean": ap1_mean, "cc_mean": cc_mean, "isr_mean": isr_mean, "l2_bg": l2_bg,
    })
    out.to_csv(os.path.join(RES_OUT, f"perturbseq_4line_{cl}.csv"), index=False)
    all_res[cl] = out.set_index("target_gene")

    r_isr = stats.spearmanr(up_exc, isr_mean).statistic
    r_cc = stats.spearmanr(up_exc, cc_mean).statistic
    r_ap1 = stats.spearmanr(up_exc, ap1_mean).statistic
    print(f"\n================ {cl.upper()} (n={len(out):,} CRISPRi KOs) ================")
    print(f"  Correlations: r(UP, AP1)={r_ap1:+.3f} | r(UP, ISR)={r_isr:+.3f} | r(UP, CC)={r_cc:+.3f}")
    print(f"  TOP 12 ATTRACTOR SUPPRESSORS (KO turns OFF UP & restores DN, residualized for CC+ISR+L2):")
    print(out.sort_values("attr_resid_z").head(12)[["target_gene", "up_exc", "dn_exc", "attr_resid_z", "ap1_mean", "isr_mean", "cc_mean"]].to_string(index=False))
    print(f"  TOP 12 GENETIC BRAKES (KO UNLEASHES UP & suppresses DN, residualized for CC+ISR+L2):")
    print(out.sort_values("attr_resid_z", ascending=False).head(12)[["target_gene", "up_exc", "dn_exc", "attr_resid_z", "ap1_mean", "isr_mean", "cc_mean"]].to_string(index=False))

# CROSS-CELL-LINE CONSERVATION MATRIX (HepG2 LIVER vs RPE1 EPITHELIAL vs K562 vs Jurkat!)
cls = sorted(all_res.keys())
shared = set.intersection(*[set(all_res[c].index) for c in cls])
shared = sorted(shared)
print(f"\n================ CROSS-LINEAGE CONCORDANCE ACROSS ALL 4 CELL LINES (n={len(shared)} shared CRISPRi KOs) ================")
for i, c1 in enumerate(cls):
    for j, c2 in enumerate(cls):
        if j <= i: continue
        r_u, p_u = stats.spearmanr(all_res[c1].loc[shared, "up_resid_z"], all_res[c2].loc[shared, "up_resid_z"])
        r_a, p_a = stats.spearmanr(all_res[c1].loc[shared, "attr_resid_z"], all_res[c2].loc[shared, "attr_resid_z"])
        print(f"  {c1:8s} vs {c2:8s}: UP_resid rho={r_u:+.4f} (p={p_u:.2e}) | Attr_resid rho={r_a:+.4f} (p={p_a:.2e})")

# Epithelial-conserved (HepG2 LIVER + RPE1 EPITHELIAL!) top genetic switches!
epi_lines = [c for c in cls if "hep" in c.lower() or "rpe" in c.lower()]
non_epi = [c for c in cls if c not in epi_lines]
if len(epi_lines) == 2:
    c_h, c_r = epi_lines[0], epi_lines[1]
    sh_hr = sorted(set(all_res[c_h].index) & set(all_res[c_r].index))
    comb = pd.DataFrame({
        f"{c_h}_attr_z": all_res[c_h].loc[sh_hr, "attr_resid_z"],
        f"{c_r}_attr_z": all_res[c_r].loc[sh_hr, "attr_resid_z"],
        f"{c_h}_up": all_res[c_h].loc[sh_hr, "up_exc"],
        f"{c_r}_up": all_res[c_r].loc[sh_hr, "up_exc"],
        f"{c_h}_dn": all_res[c_h].loc[sh_hr, "dn_exc"],
        f"{c_r}_dn": all_res[c_r].loc[sh_hr, "dn_exc"],
        f"{c_h}_ap1": all_res[c_h].loc[sh_hr, "ap1_mean"],
        f"{c_r}_ap1": all_res[c_r].loc[sh_hr, "ap1_mean"],
    })
    comb["mean_epi_attr_z"] = 0.5 * (comb[f"{c_h}_attr_z"] + comb[f"{c_r}_attr_z"])
    # Also add mean non-epi z to spot EPITHELIAL-SPECIFIC vs PAN-CELLULAR regulators!
    if non_epi:
        comb["mean_nonepi_attr_z"] = np.mean([all_res[c].reindex(sh_hr)["attr_resid_z"].values for c in non_epi], axis=0)
    comb.to_csv(os.path.join(RES_OUT, "perturbseq_HepG2_RPE1_conserved_regulators.csv"))
    # Require same sign in BOTH HepG2 & RPE1!
    both_sup = comb[(comb[f"{c_h}_attr_z"] < -1.0) & (comb[f"{c_r}_attr_z"] < -1.0)].sort_values("mean_epi_attr_z")
    both_act = comb[(comb[f"{c_h}_attr_z"] > 1.0) & (comb[f"{c_r}_attr_z"] > 1.0)].sort_values("mean_epi_attr_z", ascending=False)
    print(f"\n=== CONSERVED IN BOTH HUMAN LIVER (HepG2) & EPITHELIAL (RPE1) (n_shared={len(sh_hr)}) ===")
    print(f"TOP 20 CONSERVED SUPPRESSORS (z < -1 in BOTH HepG2 & RPE1, total={len(both_sup)}):")
    print(both_sup.head(20).round(3).to_string())
    print(f"\nTOP 20 CONSERVED GENETIC BRAKES (z > +1 in BOTH HepG2 & RPE1, total={len(both_act)}):")
    print(both_act.head(20).round(3).to_string())
