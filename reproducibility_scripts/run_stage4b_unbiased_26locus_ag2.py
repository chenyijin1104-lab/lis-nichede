import os
import pathlib
import time
import anndata as ad
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy import stats
from alphagenome.data import genome
from alphagenome.models.v2 import dna_client, gene_counts_condition

BASE = r".\results"
RES_LIV = r"./archive_output"
EXT_LIV = os.path.join(RES_LIV, "gse281574_extracted")
AG2_LIV = os.path.join(RES_LIV, "ag2_states")
AG2_KID = os.path.join(BASE, "ag2_kidney")
OUT_DIR = os.path.join(BASE, "stage4_motif_grammar")
OUT_CSV = os.path.join(OUT_DIR, "ag2_unbiased_26_loci_benchmark.csv")

kid_hpt = ad.read_h5ad(os.path.join(AG2_KID, "Kidney_Healthy_PT.h5ad"))
kid_apt = ad.read_h5ad(os.path.join(AG2_KID, "Kidney_Adaptive_aPT.h5ad"))
liv_norm = ad.read_h5ad(os.path.join(AG2_LIV, "NORMAL_CoreHep.h5ad"))
liv_c6 = ad.read_h5ad(os.path.join(AG2_LIV, "NASH_HepC6.h5ad"))
for a in (kid_hpt, kid_apt, liv_norm, liv_c6):
    a.var_names = [gene_counts_condition.clean_gene_id(str(g)) for g in a.var_names]

load_dotenv(pathlib.Path.home() / ".env")
key = os.environ.get("ALPHAGENOME_API_KEY") or os.environ.get("ALPHA_GENOME_API_KEY")
client = dna_client.create(api_key=key, timeout=60.0)
tss_df = pd.read_csv(os.path.join(EXT_LIV, "hg38_gene_tss.csv")).set_index("gene_name")
sel = pd.read_csv(os.path.join(OUT_DIR, "unbiased_26_new_ag2_loci.csv"), index_col=0)

def predict_with_retry(iv, s_ad, sname):
    global client
    for att in range(5):
        try:
            return client.predict_interval(
                interval=iv,
                requested_outputs=[dna_client.OutputType.SC_ATAC],
                cell_conditioning=s_ad,
                cell_condition_name=sname,
            )
        except Exception as e:
            time.sleep(3 * (att + 1))
            client = dna_client.create(api_key=key, timeout=60.0)
            if att == 4:
                raise e

existing = pd.read_csv(OUT_CSV) if os.path.exists(OUT_CSV) else pd.DataFrame()
done_genes = set(existing["gene"].tolist()) if not existing.empty else set()
rows = existing.to_dict("records") if not existing.empty else []

for g, meta in sel.iterrows():
    if g in done_genes:
        continue
    rt = tss_df.loc[g]
    if isinstance(rt, pd.DataFrame):
        rt = rt.iloc[0]
    chrom, tss = str(rt["chr"]), int(rt["tss"])
    iv = genome.Interval(chromosome=chrom, start=max(0, tss - 1), end=tss + 1).resize(dna_client.SEQUENCE_LENGTH_1MB)
    tracks = {}
    for sname, s_ad in [("Liv_Norm", liv_norm), ("Liv_C6", liv_c6), ("Kid_HPT", kid_hpt), ("Kid_aPT", kid_apt)]:
        out = predict_with_retry(iv, s_ad, sname)
        arr = np.asarray(out.sc_atac.values, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[:, 0]
        tracks[sname] = arr

    res_bp = max(1, int(round(iv.width / len(tracks["Liv_Norm"]))))
    step = max(1, 500 // res_bp)
    c_idx = int((tss - iv.start) // res_bp)
    win = int(100_000 // res_bp)
    prom = int(2_000 // res_bp)
    lo, hi = max(0, c_idx - win), min(len(tracks["Liv_Norm"]), c_idx + win)

    dliv, dkid = [], []
    eps = 1e-4
    for pos in range(lo, hi - step, step):
        mid = pos + step // 2
        if abs(mid - c_idx) <= prom:
            continue
        ln, lc = tracks["Liv_Norm"][pos:pos+step].mean(), tracks["Liv_C6"][pos:pos+step].mean()
        kh, ka = tracks["Kid_HPT"][pos:pos+step].mean(), tracks["Kid_aPT"][pos:pos+step].mean()
        if max(ln, lc, kh, ka) >= 0.05:
            dliv.append(np.log2((lc + eps) / (ln + eps)))
            dkid.append(np.log2((ka + eps) / (kh + eps)))
    dliv, dkid = np.array(dliv), np.array(dkid)
    rho_tile, p_tile = stats.spearmanr(dliv, dkid) if len(dliv) >= 10 else (np.nan, 1.0)
    l_sum = float(np.log2((tracks["Liv_C6"][lo:hi].sum() + 1e-4) / (tracks["Liv_Norm"][lo:hi].sum() + 1e-4)))
    k_sum = float(np.log2((tracks["Kid_aPT"][lo:hi].sum() + 1e-4) / (tracks["Kid_HPT"][lo:hi].sum() + 1e-4)))
    rec = {
        "gene": g, "category": meta["category"], "n_active_500bp_tiles": int(len(dliv)),
        "ag2_Liv_C6_sum_lfc": l_sum, "ag2_Kid_aPT_sum_lfc": k_sum,
        "tile_500bp_spearman_rho": float(rho_tile), "tile_500bp_p": float(p_tile),
        "real_Liv_MASH_Enh": float(meta["Liv_MASH_Enh"]),
        "real_Liv_ALD_Enh": float(meta["Liv_ALD_Enh"]),
        "real_Kid_DN_Enh": float(meta["Kid_DN_Enh"]),
    }
    rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"  [{meta['category']:14s}] {g:11s} | AG2_Liv={l_sum:+5.2f} AG2_Kid={k_sum:+5.2f} | Real_LALD={meta['Liv_ALD_Enh']:+5.2f} Real_KDN={meta['Kid_DN_Enh']:+5.2f} | 500bp_rho={rho_tile:+.3f}", flush=True)

df = pd.DataFrame(rows)
print("\n=== UNBIASED 26-LOCUS ALPHAGENOME 2 BENCHMARK SUMMARY BY CATEGORY ===")
print(df.groupby("category")[["ag2_Liv_C6_sum_lfc", "ag2_Kid_aPT_sum_lfc", "real_Liv_ALD_Enh", "real_Kid_DN_Enh", "tile_500bp_spearman_rho"]].median().round(3).to_string())
r_liv = stats.spearmanr(df["ag2_Liv_C6_sum_lfc"], df["real_Liv_ALD_Enh"])
r_kid = stats.spearmanr(df["ag2_Kid_aPT_sum_lfc"], df["real_Kid_DN_Enh"])
print(f"Unbiased 26-locus AG2_Liv vs Real_Liv_ALD_Enh: rho={r_liv.statistic:+.4f} (p={r_liv.pvalue:.2e})")
print(f"Unbiased 26-locus AG2_Kid vs Real_Kid_DN_Enh : rho={r_kid.statistic:+.4f} (p={r_kid.pvalue:.2e})")
