import os, time
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

X_DIR = r"./data_raw\nature_expansion_s7_10\lung_xenium_gse250346"
BASE = r".\results"
OUT = os.path.join(BASE, "stage8_xenium_45lungs")
os.makedirs(OUT, exist_ok=True)

t0 = time.time()
meta = pd.read_csv(os.path.join(X_DIR, "xenium_cell_metadata.csv"))
expr = pd.read_csv(os.path.join(X_DIR, "xenium_key_genes_per_cell.csv"), index_col=0)
print(f"Loaded Xenium metadata {meta.shape} & 24-gene single-cell matrix {expr.shape} in {time.time()-t0:.1f}s", flush=True)

# 1. Imaging-ST QC Gate (spatial-pathology-multiomics.md Rule 11: <= 5% negcontrol/unassigned!)
qc_keep = (meta["perc_negcontrolorunassigned"].fillna(0) <= 5.0) & (meta["nCount_RNA"] >= 10)
print(f"Imaging-ST QC retained: {qc_keep.sum():,}/{len(meta):,} ({100*qc_keep.mean():.2f}%) single cells across {meta.loc[qc_keep, 'patient'].nunique()} patients / {meta.loc[qc_keep, 'sample'].nunique()} lung samples", flush=True)
meta = meta.loc[qc_keep].reset_index(drop=True)
expr = expr.iloc[qc_keep.values].reset_index(drop=True)

# Inspect exact Epithelial & Mesenchymal cell-type labels
print("\n=== ALL EPITHELIAL & MESENCHYMAL/MACROPHAGE XENIUM CELL TYPES ===")
for lin in ["Epithelial", "Mesenchymal", "Immune"]:
    vc = meta[meta["final_lineage"] == lin]["final_CT"].value_counts()
    print(f"  {lin}: {dict(vc.head(15))}", flush=True)

# Identify exact Failed-Repair Epithelial labels (KRT5-/KRT17+, Transitional AT2, etc.)
cts = set(meta["final_CT"].unique())
fr_ct = next((c for c in cts if "KRT17" in str(c) or "Aberrant" in str(c)), None)
tr_ct = next((c for c in cts if "Transitional" in str(c) or "Differentiating" in str(c)), None)
fb_act = next((c for c in cts if "Activated Fibrotic" in str(c) or "Myofib" in str(c)), None)
fb_alv = "Alveolar FBs" if "Alveolar FBs" in cts else None
mac_spp1 = next((c for c in cts if "SPP1" in str(c)), None)
mac_alv = "Alveolar Macrophages" if "Alveolar Macrophages" in cts else None
print(f"\nResolved canonical Xenium labels: FR_Epi={fr_ct!r}, Trans_AT2={tr_ct!r}, Healthy_AT2='AT2', ActFib={fb_act!r}, AlvFib={fb_alv!r}, SPP1_Mac={mac_spp1!r}", flush=True)

# 2. Verify Single-Cell Expression of Pan-Organ Attractor Genes inside Xenium Epithelial Substates (zero spillover check!)
key_check = [g for g in ["KRT17", "ITGB6", "ITGAV", "SOX4", "MMP7", "GDF15", "SFTPC", "LAMP3", "NAPSA", "NKX2-1", "EPCAM", "CTHRC1", "POSTN", "COL1A1", "SPP1"] if g in expr.columns]
norm_factor = 100.0 / np.maximum(meta["nCount_RNA"].values, 1.0)
print("\n=== SINGLE-CELL EXPRESSION VERIFICATION (MEAN PER-100-TRANSCRIPTS) ===")
ct_show = [c for c in ["AT2", tr_ct, fr_ct, fb_act, fb_alv, mac_spp1] if c]
em = {}
for c in ct_show:
    m = (meta["final_CT"].values == c)
    em[f"{c} (n={m.sum():,})"] = (expr.loc[m, key_check].values * norm_factor[m, None]).mean(axis=0)
print(pd.DataFrame(em, index=key_check).round(3).to_string(), flush=True)

# 3. EXACT MICRON-SCALE (<=30 um juxtacrine & <=50 um triad) SINGLE-CELL CONTACT ANALYSIS PER SAMPLE -> COLLAPSED TO PATIENT LEVEL (N=35 PATIENTS!)
# Use x_centroid, y_centroid per sample (exact physical microns in Xenium!)
attr_cols = [g for g in ["ITGB6", "ITGAV", "SOX4", "MMP7", "GDF15", "KRT17"] if g in expr.columns]
at2_cols = [g for g in ["SFTPC", "LAMP3", "NAPSA"] if g in expr.columns]
attr_sc = np.log2(expr[attr_cols].values * norm_factor[:, None] + 1.0).mean(axis=1)
at2_sc = np.log2(expr[at2_cols].values * norm_factor[:, None] + 1.0).mean(axis=1)

samp_rows = []
for smp, idx in meta.groupby("sample").groups.items():
    sub = meta.loc[idx]
    pat = sub["patient"].iloc[0]
    dstat = sub["disease_status"].iloc[0]
    aff = sub["sample_affect"].iloc[0]
    ppath = float(sub["percent_pathology"].iloc[0])
    ct_v = sub["final_CT"].values
    xy = np.column_stack([sub["x_centroid"].values, sub["y_centroid"].values])
    a_v = attr_sc[idx]
    h_v = at2_sc[idx]

    m_fr = (ct_v == fr_ct) if fr_ct else np.zeros(len(sub), bool)
    m_tr = (ct_v == tr_ct) if tr_ct else np.zeros(len(sub), bool)
    m_at2 = (ct_v == "AT2")
    m_fb = (ct_v == fb_act) if fb_act else np.zeros(len(sub), bool)
    m_af = (ct_v == fb_alv) if fb_alv else np.zeros(len(sub), bool)
    m_sp = (ct_v == mac_spp1) if mac_spp1 else np.zeros(len(sub), bool)
    m_epi = (sub["final_lineage"].values == "Epithelial")

    rec = {
        "sample": smp, "patient": pat, "disease": dstat, "affect": aff, "percent_pathology": ppath,
        "n_cells": len(sub), "n_FR": int(m_fr.sum()), "n_Trans": int(m_tr.sum()), "n_AT2": int(m_at2.sum()),
        "n_ActFB": int(m_fb.sum()), "n_SPP1Mac": int(m_sp.sum()),
        "FR_frac_of_AlvEpi_pct": 100.0 * (m_fr.sum() + m_tr.sum()) / max(m_fr.sum() + m_tr.sum() + m_at2.sum(), 1),
        "KRT17_frac_of_AlvEpi_pct": 100.0 * m_fr.sum() / max(m_fr.sum() + m_tr.sum() + m_at2.sum(), 1),
        "Epi_mean_Attr6": float(a_v[m_epi].mean()) if m_epi.sum() > 0 else np.nan,
    }

    # Exact Micron Distance & <=30 um Contact + <=50 um 3-Body Triad!
    if m_fb.sum() >= 10:
        tree_fb = cKDTree(xy[m_fb])
        tree_af = cKDTree(xy[m_af]) if m_af.sum() >= 10 else None
        tree_sp = cKDTree(xy[m_sp]) if m_sp.sum() >= 10 else None

        if m_fr.sum() >= 10 and m_at2.sum() >= 10:
            d_fr, _ = tree_fb.query(xy[m_fr], k=1)
            d_at2, _ = tree_fb.query(xy[m_at2], k=1)
            rec["med_dist_FR_to_ActFB_um"] = float(np.median(d_fr))
            rec["med_dist_AT2_to_ActFB_um"] = float(np.median(d_at2))
            rec["pct_FR_within30um_ActFB"] = float(100.0 * (d_fr <= 30.0).mean())
            rec["pct_AT2_within30um_ActFB"] = float(100.0 * (d_at2 <= 30.0).mean())
            if tree_af is not None:
                da_fr, _ = tree_af.query(xy[m_fr], k=1)
                da_at2, _ = tree_af.query(xy[m_at2], k=1)
                rec["pct_FR_within30um_AlvFB"] = float(100.0 * (da_fr <= 30.0).mean())
                rec["pct_AT2_within30um_AlvFB"] = float(100.0 * (da_at2 <= 30.0).mean())
            if tree_sp is not None:
                # 3-Body Spatial Triad: cell has BOTH >=1 ActFB AND >=1 SPP1+ Mac within <= 50 um!
                ds_fr, _ = tree_sp.query(xy[m_fr], k=1)
                ds_at2, _ = tree_sp.query(xy[m_at2], k=1)
                rec["triad50um_FR_ActFB_SPP1Mac_pct"] = float(100.0 * ((d_fr <= 50.0) & (ds_fr <= 50.0)).mean())
                rec["triad50um_AT2_ActFB_SPP1Mac_pct"] = float(100.0 * ((d_at2 <= 50.0) & (ds_at2 <= 50.0)).mean())

        # Niche-DE Intrinsic Check strictly INSIDE AT2 + Transitional AT2 (<=30 um vs >100 um from ActFB!)
        m_alv = m_at2 | m_tr
        if m_alv.sum() >= 50:
            d_alv, _ = tree_fb.query(xy[m_alv], k=1)
            near = d_alv <= 30.0
            far = d_alv > 100.0
            if near.sum() >= 15 and far.sum() >= 15:
                rec["AlvEpi_near30_Attr6"] = float(a_v[m_alv][near].mean())
                rec["AlvEpi_far100_Attr6"] = float(a_v[m_alv][far].mean())
                rec["AlvEpi_near30_AT2"] = float(h_v[m_alv][near].mean())
                rec["AlvEpi_far100_AT2"] = float(h_v[m_alv][far].mean())
    samp_rows.append(rec)

sdf = pd.DataFrame(samp_rows)
sdf.to_csv(os.path.join(OUT, "xenium_45samples_micron_contact.csv"), index=False)

# STRICT PATIENT-LEVEL AGGREGATION (Section 10 Rule 1: ZERO sample/cell pseudoreplication! N=35 patients!)
num_cols = [c for c in sdf.columns if c not in ("sample", "patient", "disease", "affect")]
pdf = sdf.groupby(["patient", "disease"], as_index=False)[num_cols].mean()
pdf.to_csv(os.path.join(OUT, "xenium_35patients_micron_contact.csv"), index=False)

print(f"\n=== STAGE 8D: 45-LUNG / 35-PATIENT SINGLE-CELL XENIUM MICRON-SCALE PROOF (1,630,319 CELLS -> STRICT PATIENT-LEVEL N={len(pdf)}) ===")
# 1. Pathology correlation & Disease vs Control across N=35 patients
dis_p = pdf[pdf["disease"] == "Disease"]
ctl_p = pdf[pdf["disease"] == "Control"]
r_pp, p_pp = stats.spearmanr(pdf["percent_pathology"], pdf["FR_frac_of_AlvEpi_pct"])
r_ea, p_ea = stats.spearmanr(pdf["percent_pathology"], pdf["Epi_mean_Attr6"])
print(f"  1. Patient Pathology Coupling (N={len(pdf)} patients: {len(dis_p)} IPF/ILD vs {len(ctl_p)} Control):")
print(f"     FR-Epi % of Alveolar Epi : Disease med={dis_p['FR_frac_of_AlvEpi_pct'].median():.2f}% vs Ctrl {ctl_p['FR_frac_of_AlvEpi_pct'].median():.2f}% (MW p={stats.mannwhitneyu(dis_p['FR_frac_of_AlvEpi_pct'], ctl_p['FR_frac_of_AlvEpi_pct']).pvalue:.2e}) | vs Pathology% rho={r_pp:+.4f} (p={p_pp:.2e})")
print(f"     Epithelial Mean Attr6    : Disease med={dis_p['Epi_mean_Attr6'].median():.3f} vs Ctrl {ctl_p['Epi_mean_Attr6'].median():.3f} (MW p={stats.mannwhitneyu(dis_p['Epi_mean_Attr6'], ctl_p['Epi_mean_Attr6']).pvalue:.2e}) | vs Pathology% rho={r_ea:+.4f} (p={p_ea:.2e})")

# 2. Patient-level Paired Direct Juxtacrine Contact (<= 30 um) & Median Micron Distance!
p_c = pdf.dropna(subset=["med_dist_FR_to_ActFB_um", "med_dist_AT2_to_ActFB_um"])
print(f"  2. Direct Single-Cell Physical Contact (<=30 um) to CTHRC1+ Activated Fibrotic FBs (Paired within N={len(p_c)} patients):")
print(f"     Median Distance to Nearest ActFB : KRT5-/KRT17+ = {p_c['med_dist_FR_to_ActFB_um'].median():.1f} um vs Healthy AT2 = {p_c['med_dist_AT2_to_ActFB_um'].median():.1f} um (paired Wilcox p={stats.wilcoxon(p_c['med_dist_FR_to_ActFB_um'], p_c['med_dist_AT2_to_ActFB_um']).pvalue:.2e})")
print(f"     Fraction <= 30 um of ActFB       : KRT5-/KRT17+ = {p_c['pct_FR_within30um_ActFB'].median():.1f}% vs Healthy AT2 = {p_c['pct_AT2_within30um_ActFB'].median():.1f}% (fold={p_c['pct_FR_within30um_ActFB'].median()/max(p_c['pct_AT2_within30um_ActFB'].median(),0.1):.2f}x, paired Wilcox p={stats.wilcoxon(p_c['pct_FR_within30um_ActFB'], p_c['pct_AT2_within30um_ActFB']).pvalue:.2e})")
if "pct_FR_within30um_AlvFB" in p_c.columns:
    p_af = p_c.dropna(subset=["pct_FR_within30um_AlvFB", "pct_AT2_within30um_AlvFB"])
    print(f"     NEG CTRL <= 30 um of Healthy AlvFB: KRT5-/KRT17+ = {p_af['pct_FR_within30um_AlvFB'].median():.1f}% vs Healthy AT2 = {p_af['pct_AT2_within30um_AlvFB'].median():.1f}% (paired Wilcox p={stats.wilcoxon(p_af['pct_FR_within30um_AlvFB'], p_af['pct_AT2_within30um_AlvFB']).pvalue:.2e})")

# 3. Three-Body Spatial Triad (<= 50 um: Failed-Repair Epi + ActFB + SPP1+ Macrophage)
p_tr = pdf.dropna(subset=["triad50um_FR_ActFB_SPP1Mac_pct", "triad50um_AT2_ActFB_SPP1Mac_pct"])
print(f"  3. Three-Body Spatial Triad (<=50 um: Epi + CTHRC1+ ActFB + SPP1+ Macrophage, N={len(p_tr)} patients):")
print(f"     KRT5-/KRT17+ in Triad = {p_tr['triad50um_FR_ActFB_SPP1Mac_pct'].median():.1f}% vs Healthy AT2 in Triad = {p_tr['triad50um_AT2_ActFB_SPP1Mac_pct'].median():.1f}% (fold={p_tr['triad50um_FR_ActFB_SPP1Mac_pct'].median()/max(p_tr['triad50um_AT2_ActFB_SPP1Mac_pct'].median(),0.1):.2f}x, paired Wilcox p={stats.wilcoxon(p_tr['triad50um_FR_ActFB_SPP1Mac_pct'], p_tr['triad50um_AT2_ActFB_SPP1Mac_pct']).pvalue:.2e})")

# 4. Within-Cell-Type Intrinsic Niche-DE (Strictly INSIDE AT2/TransAT2: <=30 um vs >100 um from ActFB!)
p_nd = pdf.dropna(subset=["AlvEpi_near30_Attr6", "AlvEpi_far100_Attr6"])
print(f"  4. Within-Lineage Intrinsic Niche-DE (Strictly Inside AT2/TransAT2: <=30 um vs >100 um from ActFB, N={len(p_nd)} patients):")
print(f"     Attr6 (ITGB6/ITGAV/SOX4/MMP7/GDF15/KRT17): near={p_nd['AlvEpi_near30_Attr6'].median():.4f} vs far={p_nd['AlvEpi_far100_Attr6'].median():.4f} (higher in {(p_nd['AlvEpi_near30_Attr6']>p_nd['AlvEpi_far100_Attr6']).sum()}/{len(p_nd)} patients, paired Wilcox p={stats.wilcoxon(p_nd['AlvEpi_near30_Attr6'], p_nd['AlvEpi_far100_Attr6']).pvalue:.2e})")
print(f"     Healthy AT2 (SFTPC/LAMP3/NAPSA)          : near={p_nd['AlvEpi_near30_AT2'].median():.4f} vs far={p_nd['AlvEpi_far100_AT2'].median():.4f} (lower in {(p_nd['AlvEpi_near30_AT2']<p_nd['AlvEpi_far100_AT2']).sum()}/{len(p_nd)} patients, paired Wilcox p={stats.wilcoxon(p_nd['AlvEpi_near30_AT2'], p_nd['AlvEpi_far100_AT2']).pvalue:.2e})")
