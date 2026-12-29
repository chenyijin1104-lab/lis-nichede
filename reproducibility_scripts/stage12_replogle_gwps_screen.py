import os, json, urllib.request
import numpy as np
import pandas as pd
import anndata as ad
from scipy import stats

OUT = r"./data_raw\stage12_nature_upgrade_pilot\replogle_perturbseq"
os.makedirs(OUT, exist_ok=True)
RES_OUT = r".\results\stage12_perturbseq_pilot"
os.makedirs(RES_OUT, exist_ok=True)
BASE_RES = r".\results"

# 1. Fetch Figshare download URLs for Replogle 2022 RPE1 (95.4 MB) & K562 GWPS (374.6 MB)
meta = json.loads(urllib.request.urlopen(urllib.request.Request("https://api.figshare.com/v2/articles/20029387", headers={"User-Agent": "Mozilla/5.0"}), timeout=20).read().decode("utf-8"))
targets = ["rpe1_normalized_bulk_01.h5ad", "K562_gwps_normalized_bulk_01.h5ad"]
dl_paths = {}
for f in meta.get("files", []):
    if f["name"] in targets:
        dest = os.path.join(OUT, f["name"])
        dl_paths[f["name"]] = dest
        if not os.path.exists(dest) or os.path.getsize(dest) < f["size"] * 0.99:
            print(f"Downloading {f['name']} ({f['size']/1e6:.1f} MB)...", flush=True)
            req = urllib.request.Request(f["download_url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as fp:
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk: break
                    fp.write(chunk)
            print(f"  DONE {f['name']} ({os.path.getsize(dest)/1e6:.1f} MB)", flush=True)
        else:
            print(f"  CACHED {f['name']} ({os.path.getsize(dest)/1e6:.1f} MB)", flush=True)

# 2. Load 58-UP & 16-DN collagen-free visceral epithelial attractor + anti-confounder gene modules!
u4_up = pd.read_csv(os.path.join(BASE_RES, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE_RES, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
u4_up = [g for g in u4_up if g not in ECM_BAN]
u4_dn = [g for g in u4_dn if g not in ECM_BAN]

CC_GENES = ["MKI67", "TOP2A", "CDK1", "CCNB1", "CCNA2", "PCNA", "MCM2", "MCM6", "BIRC5", "UBE2C"]
ISR_GENES = ["DDIT3", "ATF4", "CHAC1", "TRIB3", "ASNS", "SESN2", "PPP1R15A", "HERPUD1", "HSPA5"]
RIBO_PREF = ("RPL", "RPS")

def screen_perturbseq(h5ad_path, label):
    print(f"\n=== SCREENING {label} ({os.path.basename(h5ad_path)}) ===", flush=True)
    adata = ad.read_h5ad(h5ad_path)
    print(f"  Shape (perturbations x genes): {adata.shape}")
    print(f"  obs cols: {list(adata.obs.columns)[:8]} | var cols: {list(adata.var.columns)[:8]}")
    # Map gene symbols cleanly
    if "gene_name" in adata.var.columns:
        gnames = adata.var["gene_name"].astype(str).values
    else:
        gnames = adata.var_names.astype(str).values
    # Extract target gene symbol from obs
    if "gene" in adata.obs.columns:
        pgenes = adata.obs["gene"].astype(str).values
    else:
        pgenes = [str(x).split("_")[1] if len(str(x).split("_")) >= 2 else str(x) for x in adata.obs_names]

    X = adata.X.toarray() if hasattr(adata.X, "toarray") else np.asarray(adata.X, dtype=np.float32)
    # Build index map (first match if duplicate gene symbols)
    g2i = {}
    for idx, g in enumerate(gnames):
        if g not in g2i: g2i[g] = idx
    up_idx = np.array([g2i[g] for g in u4_up if g in g2i], dtype=int)
    dn_idx = np.array([g2i[g] for g in u4_dn if g in g2i], dtype=int)
    cc_idx = np.array([g2i[g] for g in CC_GENES if g in g2i], dtype=int)
    isr_idx = np.array([g2i[g] for g in ISR_GENES if g in g2i], dtype=int)
    bg_mask = np.ones(X.shape[1], dtype=bool)
    bg_mask[up_idx] = False; bg_mask[dn_idx] = False
    print(f"  Matched genes: UP={len(up_idx)}/{len(u4_up)}, DN={len(dn_idx)}/{len(u4_dn)}, CC={len(cc_idx)}, ISR={len(isr_idx)}")

    up_mean = X[:, up_idx].mean(axis=1)
    up_med = np.median(X[:, up_idx], axis=1)
    dn_mean = X[:, dn_idx].mean(axis=1) if len(dn_idx) > 0 else np.zeros(X.shape[0])
    dn_med = np.median(X[:, dn_idx], axis=1) if len(dn_idx) > 0 else np.zeros(X.shape[0])
    cc_mean = X[:, cc_idx].mean(axis=1) if len(cc_idx) > 0 else np.zeros(X.shape[0])
    isr_mean = X[:, isr_idx].mean(axis=1) if len(isr_idx) > 0 else np.zeros(X.shape[0])
    bg_mean = X[:, bg_mask].mean(axis=1)
    l2_norm = np.sqrt(np.mean(X ** 2, axis=1))
    # Bidirectional score = UP_mean - DN_mean; also UP_excess = UP_mean - bg_mean
    attr_shift = (up_mean - bg_mean) - (dn_mean - bg_mean)
    up_excess = up_mean - bg_mean
    dn_excess = dn_mean - bg_mean

    # Anti-confounder residualization: regress UP_excess on [CC_mean, ISR_mean, L2_norm] via OLS!
    Z_cov = np.column_stack([np.ones(len(up_excess)), cc_mean, isr_mean, l2_norm])
    beta_u, _, _, _ = np.linalg.lstsq(Z_cov, up_excess, rcond=None)
    up_resid = up_excess - Z_cov @ beta_u
    beta_a, _, _, _ = np.linalg.lstsq(Z_cov, attr_shift, rcond=None)
    attr_resid = attr_shift - Z_cov @ beta_a

    # Fast analytical z-score vs gene background SD per perturbation (exact MW for top hits below)
    bg_std = np.maximum(X[:, bg_mask].std(axis=1), 1e-6)
    z_up = up_excess / (bg_std / np.sqrt(len(up_idx)))
    p_up = 2.0 * stats.norm.sf(np.abs(z_up))
    # BH-FDR
    order = np.argsort(p_up)
    q_up = np.empty_like(p_up)
    q_up[order] = np.minimum.accumulate((p_up[order] * len(p_up) / np.arange(1, len(p_up) + 1))[::-1])[::-1]
    q_up = np.clip(q_up, 0, 1)

    res = pd.DataFrame({
        "pert_id": adata.obs_names.astype(str), "target_gene": pgenes,
        "up_excess": up_excess, "dn_excess": dn_excess, "attr_shift": attr_shift,
        "up_resid_noCC_ISR": up_resid, "attr_resid_noCC_ISR": attr_resid,
        "cc_mean": cc_mean, "isr_mean": isr_mean, "l2_norm": l2_norm,
        "z_up": z_up, "p_up": p_up, "q_up": q_up,
    })
    res.to_csv(os.path.join(RES_OUT, f"replogle_{label}_attractor_screen.csv"), index=False)

    print(f"  Correlations with confounders: r(UP, ISR)={stats.spearmanr(up_excess, isr_mean).statistic:+.3f}, r(UP, CC)={stats.spearmanr(up_excess, cc_mean).statistic:+.3f}, r(UP, L2)={stats.spearmanr(up_excess, l2_norm).statistic:+.3f}")
    print(f"  TOP 15 SUPPRESSORS (attr_resid_noCC_ISR most NEGATIVE = KO turns OFF attractor cleanly!):")
    print(res.sort_values("attr_resid_noCC_ISR").head(15)[["target_gene", "up_excess", "dn_excess", "attr_resid_noCC_ISR", "isr_mean", "cc_mean", "q_up"]].to_string(index=False))
    print(f"  TOP 15 ACTIVATORS / GENETIC BRAKES (attr_resid_noCC_ISR most POSITIVE = KO unleashes attractor cleanly!):")
    print(res.sort_values("attr_resid_noCC_ISR", ascending=False).head(15)[["target_gene", "up_excess", "dn_excess", "attr_resid_noCC_ISR", "isr_mean", "cc_mean", "q_up"]].to_string(index=False))

    # Inspect key pathway families explicitly (AP-1, SWI/SNF, Mediator, Hippo/YAP, TGF-b, NF-kB, STAT3)
    key_tfs = ["FOSL1", "FOSL2", "JUN", "JUND", "JUNB", "FOS", "ATF3", "SMARCA4", "SMARCA2", "SMARCE1", "SMARCB1", "SMARCC1", "ARID1A", "DPF2", "STAT3", "RELA", "NFKB1", "YAP1", "WWTR1", "TEAD1", "TEAD4", "SOX4", "SOX9", "SMAD2", "SMAD3", "SMAD4", "TGFBR1", "TGFBR2", "MAPK8", "MAPK9", "EP300", "CREBBP", "BRD4", "MED1", "MED12", "MED14", "MED17"]
    ksub = res[res["target_gene"].isin(key_tfs)].sort_values("attr_resid_noCC_ISR")
    if not ksub.empty:
        print(f"  KEY PATHWAY KNOCKDOWNS PRESENT IN {label} (n={len(ksub)}):")
        print(ksub[["target_gene", "up_excess", "dn_excess", "attr_resid_noCC_ISR", "q_up"]].to_string(index=False))
    return res

r_rpe = screen_perturbseq(dl_paths["rpe1_normalized_bulk_01.h5ad"], "RPE1_essential")
r_k562 = screen_perturbseq(dl_paths["K562_gwps_normalized_bulk_01.h5ad"], "K562_GWPS")

# Cross-lineage genetic concordance across shared target genes!
m_r = r_rpe.groupby("target_gene")[["up_excess", "attr_shift", "up_resid_noCC_ISR", "attr_resid_noCC_ISR"]].mean()
m_k = r_k562.groupby("target_gene")[["up_excess", "attr_shift", "up_resid_noCC_ISR", "attr_resid_noCC_ISR"]].mean()
sh = m_r.index.intersection(m_k.index)
print(f"\n=== CROSS-LINEAGE GENETIC CONCORDANCE (RPE1 epithelial vs K562 hematopoietic, n={len(sh)} shared gene KOs) ===")
for col in ["up_excess", "attr_shift", "up_resid_noCC_ISR", "attr_resid_noCC_ISR"]:
    rho, p = stats.spearmanr(m_r.loc[sh, col], m_k.loc[sh, col])
    print(f"  {col:22s}: Spearman rho = {rho:+.4f} (p = {p:.2e})")
# Conserved cross-lineage top suppressors & genetic brakes!
both = pd.DataFrame({
    "RPE1_up_resid": m_r.loc[sh, "up_resid_noCC_ISR"], "K562_up_resid": m_k.loc[sh, "up_resid_noCC_ISR"],
    "RPE1_attr_resid": m_r.loc[sh, "attr_resid_noCC_ISR"], "K562_attr_resid": m_k.loc[sh, "attr_resid_noCC_ISR"],
    "RPE1_up": m_r.loc[sh, "up_excess"], "K562_up": m_k.loc[sh, "up_excess"],
})
both["rank_sup"] = both["RPE1_up_resid"].rank() + both["K562_up_resid"].rank()
both["rank_act"] = (-both["RPE1_up_resid"]).rank() + (-both["K562_up_resid"]).rank()
both.to_csv(os.path.join(RES_OUT, "replogle_cross_lineage_concordance_shared_genes.csv"))
print("\nTOP 15 CONSERVED CROSS-LINEAGE UP-SUPPRESSORS (both RPE1 & K562 negative after CC/ISR control):")
print(both.sort_values("rank_sup").head(15)[["RPE1_up_resid", "K562_up_resid", "RPE1_up", "K562_up"]].to_string())
print("\nTOP 15 CONSERVED CROSS-LINEAGE GENETIC BRAKES (both RPE1 & K562 positive after CC/ISR control):")
print(both.sort_values("rank_act").head(15)[["RPE1_up_resid", "K562_up_resid", "RPE1_up", "K562_up"]].to_string())
