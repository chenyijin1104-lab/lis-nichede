"""Analyze all 137 pan-cancer spatial Visium slides in Kang 2024 (spatial_dataset.tar, 2.55 GB)
on local PC (0 cost, streaming lzma decompression via temp file -> zero disk bloat).
Computes per-slide:
- Whole-transcriptome log1p(CP10k) scores for 58-UP, 16-DN, Attractor (UP-DN), AP-1, ESCRT, CAF
- Cell2location cell-type abundance correlations & partial regression controlling for Fibroblast abundance
- Epithelial-rich (top quartile Epi/Tumor abundance) spots: High-Fibro-niche vs Low-Fibro-niche contrast
"""
import gc
import lzma
import os
import tarfile
import tempfile
import time
import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
TAR_P = r"./data_raw\stage13_kang2024_30cancers\spatial_dataset.tar"
OUT = os.path.join(WS, "results", "stage13_kang2024_30cancers")
os.makedirs(OUT, exist_ok=True)

U4_UP = set(pd.read_csv(os.path.join(WS, "results/colon_ibd_gse214695/universal_4organ_epi_attractor_UP.csv"), index_col=0).index)
U4_DN = set(pd.read_csv(os.path.join(WS, "results/colon_ibd_gse214695/universal_4organ_epi_attractor_DN.csv"), index_col=0).index)
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
U4_UP -= ECM_BAN
U4_DN -= ECM_BAN
CAF = {"COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "POSTN", "ACTA2"}
AP1 = {"FOS", "FOSB", "FOSL1", "FOSL2", "JUN", "JUNB", "JUND", "ATF3"}
MAC = {"SPP1", "TREM2", "CD68", "C1QA", "C1QB", "APOE"}
EPI_STRICT = {"ITGB6", "ITGAV", "LAMC2", "KRT7", "MMP7", "CLDN1", "CDCP1", "EPCAM"}

CANCER_MAP = {
    "rcc": ("RCC", "Visceral_Kidney"),
    "crc": ("CRC", "Visceral_Colon"),
    "lu": ("LUAD_LUSC", "Visceral_Lung"),
    "paadpan": ("PAAD", "Visceral_Pancreas"),
    "hccpan": ("HCC", "Visceral_Liver"),
    "ov": ("OV", "Visceral_Mullerian"),
    "ovpan": ("OV", "Visceral_Mullerian"),
    "ucecpan": ("UCEC", "Visceral_Mullerian"),
    "bc": ("BLCA", "Urothelial"),
    "br": ("BRCA", "NonVisceral_Breast"),
    "brpan": ("BRCA", "NonVisceral_Breast"),
    "sscc": ("cSCC", "NonVisceral_Skin"),
    "hn": ("HNSC", "NonVisceral_Squamous"),
}


def score_set(X_log, vmap, gset):
    idxs = [vmap[g] for g in gset if g in vmap]
    if not idxs:
        return np.full(X_log.shape[0], np.nan), 0
    sub = X_log[:, idxs]
    if hasattr(sub, "toarray"):
        sub = sub.toarray()
    return np.asarray(sub.mean(axis=1)).ravel(), len(idxs)


def main():
    t0 = time.time()
    rows = []
    with tarfile.open(TAR_P, "r") as tf:
        mems = [m for m in tf.getmembers() if m.name.endswith(".h5ad.xz")]
        print(f"[KANG SPATIAL] Processing {len(mems)} Visium slides...", flush=True)
        for i, m in enumerate(mems, 1):
            bn = os.path.basename(m.name).replace(".h5ad.xz", "")
            pref = bn.split("_")[0]
            cancer, lineage = CANCER_MAP.get(pref, (pref.upper(), "Other"))
            tmp_p = None
            try:
                raw = lzma.decompress(tf.extractfile(m).read())
                with tempfile.NamedTemporaryFile(suffix=".h5ad", delete=False) as tmp:
                    tmp.write(raw)
                    tmp_p = tmp.name
                adata = ad.read_h5ad(tmp_p)
                n_spots = adata.n_obs
                if n_spots < 100:
                    continue
                vnames = [str(g).upper() for g in adata.var_names]
                vmap = {g: j for j, g in enumerate(vnames)}
                X = adata.X
                # Normalize counts to log1p(CP10k)
                row_sums = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
                row_sums = np.maximum(row_sums, 1.0)
                # Extract only needed genes into dense matrix for speed & low RAM
                need_g = sorted((U4_UP | U4_DN | CAF | AP1 | MAC | EPI_STRICT) & set(vmap.keys()))
                n_idx = [vmap[g] for g in need_g]
                sub = X[:, n_idx]
                if hasattr(sub, "toarray"):
                    sub = sub.toarray()
                sub = np.log1p(np.asarray(sub, dtype=np.float64) / row_sums[:, None] * 1e4)
                smap = {g: j for j, g in enumerate(need_g)}

                up_s, n_up = score_set(sub, smap, U4_UP)
                dn_s, n_dn = score_set(sub, smap, U4_DN)
                attr_s = up_s - np.nan_to_num(dn_s, nan=0.0)
                caf_s, _ = score_set(sub, smap, CAF)
                ap1_s, _ = score_set(sub, smap, AP1)
                mac_s, _ = score_set(sub, smap, MAC)
                epi_s, _ = score_set(sub, smap, EPI_STRICT)

                # Extract cell2location abundances if present
                fib_ab = mac_ab = epi_ab = None
                ab_key = "q05_cell_abundance_w_sf" if "q05_cell_abundance_w_sf" in adata.obsm else (
                    "means_cell_abundance_w_sf" if "means_cell_abundance_w_sf" in adata.obsm else None
                )
                if ab_key is not None:
                    ab_df = adata.obsm[ab_key]
                    if isinstance(ab_df, pd.DataFrame):
                        c_fib = [c for c in ab_df.columns if any(k in c.lower() for k in ["fibro", "caf", "strom", "myofib"])]
                        c_mac = [c for c in ab_df.columns if any(k in c.lower() for k in ["macro", "myeloid", "mono"])]
                        c_epi = [c for c in ab_df.columns if any(k in c.lower() for k in ["epi", "malig", "tumor", "cancer", "hepato", "tubul", "duct", "kerat"])]
                        if c_fib: fib_ab = ab_df[c_fib].sum(axis=1).values.astype(np.float64)
                        if c_mac: mac_ab = ab_df[c_mac].sum(axis=1).values.astype(np.float64)
                        if c_epi: epi_ab = ab_df[c_epi].sum(axis=1).values.astype(np.float64)

                # Within high-epithelial spots (top 50% epithelial abundance or EPCAM/epi_strict), correlate epi_strict & attractor with Fibro/Mac
                rec = {
                    "slide": bn, "prefix": pref, "cancer": cancer, "lineage": lineage,
                    "n_spots": int(n_spots), "n_up": n_up, "n_dn": n_dn,
                    "med_up": float(np.nanmedian(up_s)), "med_dn": float(np.nanmedian(dn_s)),
                    "med_attr": float(np.nanmedian(attr_s)), "med_ap1": float(np.nanmedian(ap1_s)),
                    "rho_attr_caf": float(stats.spearmanr(attr_s, caf_s).statistic),
                    "rho_attr_mac": float(stats.spearmanr(attr_s, mac_s).statistic),
                    "rho_attr_ap1": float(stats.spearmanr(attr_s, ap1_s).statistic),
                    "rho_epistrict_caf": float(stats.spearmanr(epi_s, caf_s).statistic),
                    "rho_epistrict_mac": float(stats.spearmanr(epi_s, mac_s).statistic),
                }
                if fib_ab is not None and epi_ab is not None and np.std(fib_ab) > 0 and np.std(epi_ab) > 0:
                    hi_epi = epi_ab >= np.median(epi_ab)
                    rec["rho_c2l_epiSpot_attr_fib"] = float(stats.spearmanr(attr_s[hi_epi], fib_ab[hi_epi]).statistic)
                    rec["rho_c2l_epiSpot_epistrict_fib"] = float(stats.spearmanr(epi_s[hi_epi], fib_ab[hi_epi]).statistic)
                    # Partial Spearman of epi_strict vs Fibro controlling for Epi abundance!
                    r_ef = stats.spearmanr(epi_s, fib_ab).statistic
                    r_ee = stats.spearmanr(epi_s, epi_ab).statistic
                    r_fe = stats.spearmanr(fib_ab, epi_ab).statistic
                    denom = np.sqrt(max((1 - r_ee**2) * (1 - r_fe**2), 1e-12))
                    rec["partial_rho_epistrict_fib_given_epi"] = float((r_ef - r_ee * r_fe) / denom)
                else:
                    rec["rho_c2l_epiSpot_attr_fib"] = np.nan
                    rec["rho_c2l_epiSpot_epistrict_fib"] = np.nan
                    rec["partial_rho_epistrict_fib_given_epi"] = np.nan
                if mac_ab is not None and epi_ab is not None and np.std(mac_ab) > 0:
                    hi_epi = epi_ab >= np.median(epi_ab)
                    rec["rho_c2l_epiSpot_attr_mac"] = float(stats.spearmanr(attr_s[hi_epi], mac_ab[hi_epi]).statistic)
                    rec["rho_c2l_epiSpot_epistrict_mac"] = float(stats.spearmanr(epi_s[hi_epi], mac_ab[hi_epi]).statistic)
                else:
                    rec["rho_c2l_epiSpot_attr_mac"] = np.nan
                    rec["rho_c2l_epiSpot_epistrict_mac"] = np.nan

                rows.append(rec)
                if i % 20 == 0 or i == len(mems):
                    print(f"  [{i}/{len(mems)}] {bn} ({cancer}) | med_attr={rec['med_attr']:+.3f} | rho_attr_mac={rec['rho_attr_mac']:+.3f}", flush=True)
            except Exception as e:
                print(f"  [ERR {bn}] {e}", flush=True)
            finally:
                if tmp_p and os.path.exists(tmp_p):
                    os.remove(tmp_p)
                gc.collect()

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "kang2024_137slides_pancan_spatial_summary.csv"), index=False)
    print(f"\n[DONE] {len(df)} slides analyzed in {(time.time()-t0)/60:.1f} min!", flush=True)
    agg = df.groupby(["cancer", "lineage"]).agg(
        n_slides=("slide", "size"),
        med_attr=("med_attr", "median"),
        med_rho_attr_caf=("rho_attr_caf", "median"),
        med_rho_attr_mac=("rho_attr_mac", "median"),
        med_rho_epiSpot_fib=("rho_c2l_epiSpot_attr_fib", "median"),
        med_rho_epiSpot_mac=("rho_c2l_epiSpot_attr_mac", "median"),
        pct_pos_attr_caf=("rho_attr_caf", lambda s: 100.0 * (s > 0).mean()),
    ).reset_index().sort_values("med_attr", ascending=False)
    print(agg.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
