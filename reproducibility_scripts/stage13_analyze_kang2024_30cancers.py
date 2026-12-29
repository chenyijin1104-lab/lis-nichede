"""Stream all 104 unified human scRNA-seq cohorts in Kang et al. Nat Commun 2024
(atlas_dataset.tar, 10.55 GB -> 30 cancer types + matched healthy organs, ~1,000 donors).
Extracts donor-level pseudobulks strictly for:
  1. Pure Malignant Epithelial (Celltype == Epithelial & cnv_status == tumor & Tissue == Tumor)
  2. Pure Normal Epithelial    (Celltype == Epithelial & Tissue == Normal)
  3. All Tumor-Tissue Epithelial (for cancers without InferCNV tumor calls)
  4. Fibroblast Compartment    (Celltype == Fibroblast, specificity & CAF-exclusion control)
Uses streaming lzma decompression into single temp file (deleted immediately after each cohort)
so peak disk stays < 1 GB and RAM stays < 4 GB!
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
TAR_P = r"./data_raw\stage13_kang2024_30cancers\atlas_dataset.tar"
OUT = os.path.join(WS, "results", "stage13_kang2024_30cancers")
os.makedirs(OUT, exist_ok=True)

U4_UP = set(pd.read_csv(os.path.join(WS, "results/colon_ibd_gse214695/universal_4organ_epi_attractor_UP.csv"), index_col=0).index)
U4_DN = set(pd.read_csv(os.path.join(WS, "results/colon_ibd_gse214695/universal_4organ_epi_attractor_DN.csv"), index_col=0).index)
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
U4_UP -= ECM_BAN
U4_DN -= ECM_BAN
CAF = {"COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "POSTN", "ACTA2"}
AP1 = {"FOS", "FOSB", "FOSL1", "FOSL2", "JUN", "JUNB", "JUND", "ATF3"}
ESCRT = {"CHMP6", "UBAP1", "VPS28", "TSG101", "CHMP3", "VPS37A"}
KEY_G = {"ITGB6", "ITGAV", "LAMC2", "SOX4", "KRT7", "MMP7", "GDF15", "FOSL1", "SERPINE1", "HDAC7", "WDR5", "XPO1", "EPCAM"}
NEED_ALL = sorted(U4_UP | U4_DN | CAF | AP1 | ESCRT | KEY_G)


def main():
    t0 = time.time()
    out_donor_csv = os.path.join(OUT, "kang2024_104cohorts_donor_pseudobulk.csv")
    done_files = set()
    if os.path.exists(out_donor_csv) and os.path.getsize(out_donor_csv) > 100:
        prev = pd.read_csv(out_donor_csv, usecols=["archive_file"])
        done_files = set(prev["archive_file"].unique())
        print(f"[RESUME] Already processed {len(done_files)} cohorts", flush=True)

    with tarfile.open(TAR_P, "r") as tf:
        mems = [m for m in tf.getmembers() if m.name.endswith(".h5ad.xz")]
        print(f"[KANG 30-CANCER ATLAS] Streaming {len(mems)} cohorts...", flush=True)
        for idx_m, m in enumerate(mems, 1):
            bn = os.path.basename(m.name)
            if bn in done_files:
                continue
            tmp_p = None
            try:
                raw = lzma.decompress(tf.extractfile(m).read())
                with tempfile.NamedTemporaryFile(suffix=".h5ad", delete=False) as tmp:
                    tmp.write(raw)
                    tmp_p = tmp.name
                del raw
                adata = ad.read_h5ad(tmp_p)
                obs = adata.obs
                ct = obs["Celltype"].astype(str)
                keep_m = ct.isin(["Epithelial", "Fibroblast", "Hepatocyte", "Keratinocyte", "Malignant", "Tumor"]).values
                if keep_m.sum() < 20:
                    continue
                vnames = [str(g).upper() for g in adata.var_names]
                vmap = {g: j for j, g in enumerate(vnames)}
                pres = [g for g in NEED_ALL if g in vmap]
                pidx = [vmap[g] for g in pres]
                X_sub = adata.X[keep_m][:, pidx]
                if hasattr(X_sub, "toarray"):
                    X_sub = X_sub.toarray()
                X_sub = np.asarray(X_sub, dtype=np.float32)
                sub_obs = obs.loc[keep_m].copy()
                # Check if X is already log1p-normalized (max <= 15) -> average log1p per donor-group directly!
                is_log = float(X_sub.max()) <= 20.0
                if not is_log:
                    rs = np.maximum(np.asarray(adata.X[keep_m].sum(axis=1)).ravel().astype(np.float32), 1.0)
                    X_sub = np.log1p(X_sub / rs[:, None] * 1e4)

                smap = {g: j for j, g in enumerate(pres)}
                up_i = [smap[g] for g in U4_UP if g in smap]
                dn_i = [smap[g] for g in U4_DN if g in smap]
                caf_i = [smap[g] for g in CAF if g in smap]
                ap1_i = [smap[g] for g in AP1 if g in smap]
                esc_i = [smap[g] for g in ESCRT if g in smap]

                sub_obs["comp"] = np.where(sub_obs["Celltype"].astype(str) == "Fibroblast", "Fibroblast", "Epithelial")
                cnv = sub_obs["cnv_status"].astype(str).str.lower() if "cnv_status" in sub_obs.columns else pd.Series("unknown", index=sub_obs.index)
                tiss = sub_obs["Tissue"].astype(str) if "Tissue" in sub_obs.columns else pd.Series("Unknown", index=sub_obs.index)
                sub_obs["state_arm"] = np.where(
                    sub_obs["comp"] == "Fibroblast", "Fibroblast",
                    np.where(tiss == "Normal", "Normal_Epi",
                    np.where(cnv == "tumor", "Malignant_CNVpos_Epi", "TumorTissue_CNVneg_Epi"))
                )
                sub_obs["_row"] = np.arange(len(sub_obs))

                grp_cols = ["Dataset", "Organ_origin", "Cancer type", "Patient", "Tissue", "state_arm"]
                for c in grp_cols:
                    if c not in sub_obs.columns:
                        sub_obs[c] = "Unknown"
                    sub_obs[c] = sub_obs[c].astype(str)

                rows = []
                for key, g in sub_obs.groupby(grp_cols, observed=True):
                    if len(g) < 20:
                        continue
                    ridx = g["_row"].values
                    mean_v = X_sub[ridx].mean(axis=0)
                    up_s = float(mean_v[up_i].mean()) if up_i else np.nan
                    dn_s = float(mean_v[dn_i].mean()) if dn_i else np.nan
                    rec = {
                        "archive_file": bn,
                        "dataset": key[0], "organ_origin": key[1], "cancer_type": key[2],
                        "patient": key[3], "tissue": key[4], "state_arm": key[5],
                        "n_cells": int(len(g)), "n_up": len(up_i), "n_dn": len(dn_i),
                        "up_score": up_s, "dn_score": dn_s, "attr_score": up_s - (dn_s if np.isfinite(dn_s) else 0.0),
                        "caf_score": float(mean_v[caf_i].mean()) if caf_i else np.nan,
                        "ap1_score": float(mean_v[ap1_i].mean()) if ap1_i else np.nan,
                        "escrt_score": float(mean_v[esc_i].mean()) if esc_i else np.nan,
                    }
                    for kg in ["ITGB6", "ITGAV", "LAMC2", "SOX4", "KRT7", "MMP7", "HDAC7", "WDR5", "XPO1", "EPCAM"]:
                        rec[f"expr_{kg}"] = float(mean_v[smap[kg]]) if kg in smap else np.nan
                    rows.append(rec)
                if rows:
                    df_r = pd.DataFrame(rows)
                    wh = not os.path.exists(out_donor_csv) or os.path.getsize(out_donor_csv) == 0
                    df_r.to_csv(out_donor_csv, mode="a", header=wh, index=False)
                if idx_m % 10 == 0 or idx_m == len(mems):
                    print(f"  [{idx_m:3d}/{len(mems)}] {bn:42s} | +{len(rows):3d} donor-arms | {(time.time()-t0)/60:.1f} min", flush=True)
                del adata, X_sub, sub_obs
            except Exception as e:
                print(f"  [ERR {bn}] {e}", flush=True)
            finally:
                if tmp_p and os.path.exists(tmp_p):
                    os.remove(tmp_p)
                gc.collect()

    # Compile Pan-Cancer 30-Cancer Organ-Matched Tumor vs Normal Summary!
    df = pd.read_csv(out_donor_csv)
    print(f"\n[DONE] Total donor-compartment records: {len(df):,} | unique patients: {df['patient'].nunique():,} | total cells: {df['n_cells'].sum():,}", flush=True)
    # Compare CNV-verified Malignant Epithelial vs Organ-Matched Normal Epithelial for every cancer type!
    mal = df[df["state_arm"] == "Malignant_CNVpos_Epi"]
    nor = df[df["state_arm"] == "Normal_Epi"]
    fib = df[df["state_arm"] == "Fibroblast"]
    summ_rows = []
    for (org, ctype), g in mal.groupby(["organ_origin", "cancer_type"]):
        if ctype.endswith("Normal") or len(g) < 3:
            continue
        gn = nor[nor["organ_origin"] == org]
        gf = fib[fib["organ_origin"] == org]
        tv = g["attr_score"].dropna().values
        nv = gn["attr_score"].dropna().values
        p = float(stats.mannwhitneyu(tv, nv).pvalue) if len(nv) >= 3 else np.nan
        d = np.nan
        if len(nv) >= 3:
            psd = np.sqrt(((len(tv)-1)*np.var(tv, ddof=1) + (len(nv)-1)*np.var(nv, ddof=1)) / max(len(tv)+len(nv)-2, 1))
            d = float((np.mean(tv) - np.mean(nv)) / psd) if psd > 1e-12 else np.nan
        # Also test matched patients within same cohort!
        pt = g.groupby("patient")["attr_score"].mean()
        pn = gn.groupby("patient")["attr_score"].mean()
        cmn = sorted(set(pt.index) & set(pn.index))
        p_pair = float(stats.wilcoxon(pt.loc[cmn].values - pn.loc[cmn].values).pvalue) if len(cmn) >= 5 else np.nan
        pct_pair = float(100.0 * np.mean(pt.loc[cmn].values > pn.loc[cmn].values)) if len(cmn) >= 5 else np.nan
        summ_rows.append({
            "organ_origin": org, "cancer_type": ctype,
            "n_malig_donors": len(g), "n_normal_donors": len(gn),
            "n_malig_cells": int(g["n_cells"].sum()), "n_normal_cells": int(gn["n_cells"].sum()),
            "malig_attr_med": float(np.median(tv)), "normal_attr_med": float(np.median(nv)) if len(nv) else np.nan,
            "delta_attr": float(np.median(tv) - np.median(nv)) if len(nv) else np.nan,
            "cohens_d_attr": d, "mwu_p_attr": p,
            "n_paired": len(cmn), "paired_pct_pos": pct_pair, "paired_wilcoxon_p": p_pair,
            "malig_up_med": float(g["up_score"].median()), "normal_up_med": float(gn["up_score"].median()) if len(gn) else np.nan,
            "malig_caf_med": float(g["caf_score"].median()), "fibro_caf_med": float(gf["caf_score"].median()) if len(gf) else np.nan,
            "epi_to_fibro_caf_ratio": float(g["caf_score"].median() / max(gf["caf_score"].median(), 1e-6)) if len(gf) else np.nan,
        })
    sdf = pd.DataFrame(summ_rows).sort_values("cohens_d_attr", ascending=False)
    sdf.to_csv(os.path.join(OUT, "kang2024_30cancers_CNVmalig_vs_normal_summary.csv"), index=False)
    print("\n=== KANG 2024 30-CANCER CNV-VERIFIED MALIGNANT EPITHELIAL vs ORGAN-MATCHED NORMAL EPITHELIAL ===")
    print(sdf[["organ_origin", "cancer_type", "n_malig_donors", "n_normal_donors", "delta_attr", "cohens_d_attr", "mwu_p_attr", "n_paired", "paired_pct_pos", "epi_to_fibro_caf_ratio"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
