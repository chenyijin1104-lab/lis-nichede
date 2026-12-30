#!/usr/bin/env python3
"""Streaming full-scale Tahoe-100M DESeq2 (1,026 shards) + Parse-10M cytokine scorer.
Downloads each 91 MB shard to /root/autodl-tmp/work, computes strict Premise-Breaker
attractor + specificity metrics, checkpoints every 20 shards, and deletes each shard
immediately to keep peak disk < 2 GB.
"""
import argparse
import concurrent.futures
import gc
import os
import time
import urllib.request
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

U4_UP = {
    "ABCC1", "ANXA1", "ANXA2", "ANXA3", "ANXA5", "ATF3", "BACE2", "BIRC3", "CDCP1",
    "CLDN1", "CXCL1", "ENAH", "ETS1", "FILIP1L", "FLNA", "FOSL1", "GDF15", "HDAC7",
    "ICAM1", "IL18", "ITGA3", "ITGAV", "ITGB4", "ITGB6", "ITGB8", "ITPR3", "KLF5",
    "KRT7", "LAMC2", "MACC1", "MAP1B", "MFSD6", "MMP7", "MYOF", "PALLD", "PFKP",
    "PGM2L1", "PLK2", "PMEPA1", "RRAD", "SERPINE1", "SLC38A1", "SLCO3A1", "SLFN5",
    "SMYD2", "SOX4", "TES", "TMSB10", "TNFAIP2", "TNFAIP3", "TNFAIP8", "TNFRSF12A",
    "TPM1", "TPM4", "TRIM22", "TUBB6", "TYMP", "ZC2HC1A",
}
U4_DN = {
    "ALDH6A1", "CISH", "DCXR", "EPHX1", "EPHX2", "FBP1", "FMO5", "GADD45G", "IL6R",
    "KIF22", "PEBP1", "SELENBP1", "SELENOP", "SOCS2", "TENT5C", "TST",
}
CC = {"MKI67", "TOP2A", "CDK1", "CCNB1", "PCNA", "BIRC5", "UBE2C", "NUSAP1", "AURKB"}
ISR = {"DDIT3", "ATF4", "CHAC1", "TRIB3", "ASNS", "HSPA5"}
AP1 = {"FOS", "FOSB", "FOSL1", "FOSL2", "JUN", "JUNB", "JUND", "ATF3"}
ESCRT = {"CHMP6", "UBAP1", "VPS28", "TSG101", "CHMP3", "VPS37A"}
PROT = {"PSMD14", "PSMC1", "PSMA4", "PSMB5", "PSMB2", "PSMA3"}
KEY_GENES = ["ITGB6", "ITGAV", "LAMC2", "SOX4", "KRT7", "MMP7", "GDF15", "FOSL1", "SERPINE1", "ANXA2", "XPO1", "WDR5", "SRF", "CHMP6"]


def download_file(rel_path: str, dst: str, token: str, repo: str = "tahoebio/Tahoe-100M") -> bool:
    endpoints = [
        f"https://hf-mirror.com/datasets/{repo}/resolve/main/{rel_path}",
        f"https://huggingface.co/datasets/{repo}/resolve/main/{rel_path}",
    ]
    headers = {"User-Agent": "Mozilla/5.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    tmp = dst + ".part"
    for attempt in range(4):
        url = endpoints[attempt % len(endpoints)]
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=180) as r, open(tmp, "wb") as f:
                while True:
                    chunk = r.read(1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
            if os.path.getsize(tmp) > 1000:
                os.replace(tmp, dst)
                return True
        except Exception as e:
            if attempt == 3:
                print(f"  [FAIL] {rel_path}: {e}", flush=True)
            time.sleep(2 * (attempt + 1))
        finally:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
    return False


def score_shard(shard_idx: int, work_dir: str, token: str) -> tuple[int, list[dict]]:
    rel = f"metadata/pseudobulk_differential_expression/train-{shard_idx:05d}-of-01026.parquet"
    local_p = os.path.join(work_dir, f"tahoe_shard_{shard_idx:05d}.parquet")
    ok = download_file(rel, local_p, token)
    if not ok:
        return shard_idx, []
    rows = []
    try:
        cols = [
            "gene_name", "baseMean", "log2FoldChange", "stat", "pvalue", "padj",
            "plate", "n_cells_trt", "n_cells_ctrl", "Cell_ID_DepMap", "drug",
            "concentration", "Cell_Name_Vevo",
        ]
        df = pq.read_table(local_p, columns=cols).to_pandas()
        # Strict Premise-Breaker filter: baseMean >= 5.0 and n_cells_trt >= 100
        df = df[(df["baseMean"] >= 5.0) & (df["n_cells_trt"] >= 100) & df["log2FoldChange"].notna() & df["stat"].notna()]
        if len(df) == 0:
            return shard_idx, []
        df["g_up"] = df["gene_name"].isin(U4_UP)
        df["g_dn"] = df["gene_name"].isin(U4_DN)
        df["g_cc"] = df["gene_name"].isin(CC)
        df["g_isr"] = df["gene_name"].isin(ISR)
        df["g_ap1"] = df["gene_name"].isin(AP1)
        df["g_escrt"] = df["gene_name"].isin(ESCRT)
        df["g_prot"] = df["gene_name"].isin(PROT)
        grp_cols = ["plate", "Cell_Name_Vevo", "Cell_ID_DepMap", "drug", "concentration"]
        for key, g in df.groupby(grp_cols, observed=True):
            up = g[g["g_up"]]
            if len(up) < 15:
                continue
            dn = g[g["g_dn"]]
            bg = g[(~g["g_up"]) & (~g["g_dn"])]
            p_up = float(stats.mannwhitneyu(up["stat"].values, bg["stat"].values).pvalue) if len(bg) >= 50 else np.nan
            p_dn = float(stats.mannwhitneyu(dn["stat"].values, bg["stat"].values).pvalue) if (len(dn) >= 3 and len(bg) >= 50) else np.nan
            med_up_lfc = float(up["log2FoldChange"].median())
            med_up_stat = float(up["stat"].median())
            med_dn_lfc = float(dn["log2FoldChange"].median()) if len(dn) else np.nan
            med_dn_stat = float(dn["stat"].median()) if len(dn) else np.nan
            rec = {
                "shard": shard_idx,
                "plate": key[0], "cell_name": key[1], "depmap_id": key[2],
                "drug": key[3], "conc": float(key[4]) if pd.notna(key[4]) else np.nan,
                "n_trt": int(g["n_cells_trt"].iloc[0]),
                "n_ctrl": int(g["n_cells_ctrl"].iloc[0]),
                "n_bg": int(len(bg)), "n_up": int(len(up)), "n_dn": int(len(dn)),
                "mean_up_lfc": float(up["log2FoldChange"].mean()),
                "med_up_lfc": med_up_lfc, "med_up_stat": med_up_stat, "p_up": p_up,
                "frac_up_neg": float((up["log2FoldChange"] < 0).mean()),
                "med_dn_lfc": med_dn_lfc, "med_dn_stat": med_dn_stat, "p_dn": p_dn,
                "attr_lfc": med_up_lfc - (med_dn_lfc if pd.notna(med_dn_lfc) else 0.0),
                "attr_stat": med_up_stat - (med_dn_stat if pd.notna(med_dn_stat) else 0.0),
                "bg_lfc": float(bg["log2FoldChange"].median()) if len(bg) else np.nan,
                "cc_lfc": float(g.loc[g["g_cc"], "log2FoldChange"].median()) if g["g_cc"].any() else np.nan,
                "isr_lfc": float(g.loc[g["g_isr"], "log2FoldChange"].median()) if g["g_isr"].any() else np.nan,
                "ap1_lfc": float(g.loc[g["g_ap1"], "log2FoldChange"].median()) if g["g_ap1"].any() else np.nan,
                "escrt_lfc": float(g.loc[g["g_escrt"], "log2FoldChange"].median()) if g["g_escrt"].any() else np.nan,
                "prot_lfc": float(g.loc[g["g_prot"], "log2FoldChange"].median()) if g["g_prot"].any() else np.nan,
            }
            sub_k = g[g["gene_name"].isin(KEY_GENES)].set_index("gene_name")["log2FoldChange"]
            for kg in KEY_GENES:
                rec[f"lfc_{kg}"] = float(sub_k[kg]) if kg in sub_k.index else np.nan
            rows.append(rec)
    except Exception as e:
        print(f"  [ERR] shard {shard_idx}: {e}", flush=True)
    finally:
        if os.path.exists(local_p):
            try:
                os.remove(local_p)
            except OSError:
                pass
    return shard_idx, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--work-dir", default="/root/autodl-tmp/work/tahoe_tmp")
    args = ap.parse_args()
    os.makedirs(args.work_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    token = os.environ.get("HF_TOKEN", "")

    done_shards = set()
    if os.path.exists(args.out_csv) and os.path.getsize(args.out_csv) > 100:
        prev = pd.read_csv(args.out_csv, usecols=["shard"])
        done_shards = set(prev["shard"].unique().tolist())
        print(f"[RESUME] Already completed {len(done_shards)} shards in {args.out_csv}", flush=True)

    todo = [i for i in range(args.start, args.end + 1) if i not in done_shards]
    print(f"[START] Shards {args.start}..{args.end} | todo={len(todo)} | workers={args.workers}", flush=True)
    t0 = time.time()
    buf = []
    done_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(score_shard, i, args.work_dir, token): i for i in todo}
        for fut in concurrent.futures.as_completed(futs):
            sid, rows = fut.result()
            buf.extend(rows)
            done_cnt += 1
            if done_cnt % 15 == 0 or done_cnt == len(todo):
                if buf:
                    df_b = pd.DataFrame(buf)
                    write_hdr = not os.path.exists(args.out_csv) or os.path.getsize(args.out_csv) == 0
                    df_b.to_csv(args.out_csv, mode="a", header=write_hdr, index=False)
                    buf.clear()
                dt = time.time() - t0
                rate = done_cnt / max(dt, 1e-3)
                eta = (len(todo) - done_cnt) / max(rate, 1e-6) / 60.0
                print(f"  [PROG] {done_cnt}/{len(todo)} shards ({100*done_cnt/max(len(todo),1):.1f}%) | {rate*60:.1f} shards/min | ETA {eta:.1f} min", flush=True)
                gc.collect()
    print(f"[DONE] Tahoe shards {args.start}..{args.end} finished in {(time.time()-t0)/60:.1f} min -> {args.out_csv}", flush=True)


if __name__ == "__main__":
    main()
