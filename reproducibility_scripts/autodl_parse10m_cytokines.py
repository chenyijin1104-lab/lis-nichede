#!/usr/bin/env python3
"""Parse-10M Human 90-Cytokine Perturbation Screen (tahoebio/parse-de-rhaister) on AutoDL Node 1."""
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
AP1 = {"FOS", "FOSB", "FOSL1", "FOSL2", "JUN", "JUNB", "JUND", "ATF3"}
ISG = {"ISG15", "MX1", "IFIT1", "IFIT3", "OAS1", "STAT1"}

OUT = "/root/autodl-tmp/results/parse10m_human_90cytokine_attractor.csv"
TMP = "/root/autodl-tmp/work/parse10m_all_celltypes_delta.parquet"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

tok = os.environ.get("HF_TOKEN", "")
headers = {"User-Agent": "Mozilla/5.0"}
if tok:
    headers["Authorization"] = f"Bearer {tok}"

if not os.path.exists(TMP):
    for base in ["https://hf-mirror.com", "https://huggingface.co"]:
        url = f"{base}/datasets/tahoebio/parse-de-rhaister/resolve/main/cell_eval/all_celltypes_delta.parquet"
        try:
            print(f"[DL] {url}", flush=True)
            t0 = time.time()
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=300) as r, open(TMP + ".part", "wb") as f:
                while True:
                    b = r.read(2 * 1024 * 1024)
                    if not b:
                        break
                    f.write(b)
            os.replace(TMP + ".part", TMP)
            print(f"[OK] {os.path.getsize(TMP)/1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)
            break
        except Exception as e:
            print(f"[ERR] {base}: {e}", flush=True)

pf = pq.ParquetFile(TMP)
cols = pf.schema_arrow.names
print("Parse-10M cols:", cols[:20], "total cols:", len(cols), "rows:", pf.metadata.num_rows, flush=True)
df = pq.read_table(TMP).to_pandas()
# Detect long vs wide format
meta_cols = [c for c in df.columns if c.lower() in ("cell_type", "celltype", "cytokine", "target", "perturbation", "donor", "condition", "split", "n_cells", "gene", "feature", "logfoldchange", "lfc", "delta")]
print("Detected meta cols:", meta_cols[:15], flush=True)
print(df.iloc[:3, :10].to_string(), flush=True)

# Wide format (genes as columns, like replogle-nadig-de-rhaister)
gene_cols = [c for c in df.columns if c.upper() in (U4_UP | U4_DN | AP1 | ISG)]
print(f"Wide-format matched gene cols: {len(gene_cols)}", flush=True)
if len(gene_cols) >= 10:
    non_gene_cols = [c for c in df.columns if not (c.isupper() and len(c) >= 2 and c not in ("ID", "CELL_TYPE"))]
    # Keep first 6 metadata columns safely
    id_cols = [c for c in df.columns[:8] if df[c].dtype == object or c.lower() in ("cell_type", "cytokine", "perturbation", "target", "donor", "n_cells")]
    up_c = [c for c in df.columns if c.upper() in U4_UP]
    dn_c = [c for c in df.columns if c.upper() in U4_DN]
    ap_c = [c for c in df.columns if c.upper() in AP1]
    isg_c = [c for c in df.columns if c.upper() in ISG]
    num_all = [c for c in df.columns if c not in id_cols and np.issubdtype(df[c].dtype, np.number)]
    bg_mean = df[num_all].mean(axis=1)
    out = df[id_cols].copy()
    out["n_up"] = len(up_c)
    out["n_dn"] = len(dn_c)
    out["up_delta"] = df[up_c].mean(axis=1) - bg_mean
    out["dn_delta"] = (df[dn_c].mean(axis=1) - bg_mean) if dn_c else np.nan
    out["attr_delta"] = out["up_delta"] - out["dn_delta"].fillna(0.0)
    out["ap1_delta"] = (df[ap_c].mean(axis=1) - bg_mean) if ap_c else np.nan
    out["isg_delta"] = (df[isg_c].mean(axis=1) - bg_mean) if isg_c else np.nan
    out["l2_norm"] = np.sqrt((df[num_all].fillna(0.0) ** 2).sum(axis=1))
    out.to_csv(OUT, index=False)
    print(f"[SAVED] {OUT} shape={out.shape}", flush=True)
    print(out.sort_values("attr_delta", ascending=False).head(15).to_string(index=False), flush=True)
else:
    # Long format fallback
    g_col = [c for c in df.columns if "gene" in c.lower() or "feature" in c.lower()][0]
    v_col = [c for c in df.columns if "delta" in c.lower() or "lfc" in c.lower() or "fold" in c.lower()][0]
    p_cols = [c for c in df.columns if c not in (g_col, v_col) and df[c].dtype == object][:3]
    df["g_up"] = df[g_col].str.upper().isin(U4_UP)
    df["g_dn"] = df[g_col].str.upper().isin(U4_DN)
    df["g_ap1"] = df[g_col].str.upper().isin(AP1)
    df["g_isg"] = df[g_col].str.upper().isin(ISG)
    rows = []
    for key, g in df.groupby(p_cols, observed=True):
        bg = g[(~g["g_up"]) & (~g["g_dn"])][v_col].median()
        up = g[g["g_up"]][v_col]
        dn = g[g["g_dn"]][v_col]
        rec = dict(zip(p_cols, key if isinstance(key, tuple) else (key,)))
        rec.update({
            "n_up": len(up), "n_dn": len(dn),
            "up_delta": float(up.mean() - bg) if len(up) else np.nan,
            "dn_delta": float(dn.mean() - bg) if len(dn) else np.nan,
            "attr_delta": float((up.mean() - bg) - (dn.mean() - bg)) if (len(up) and len(dn)) else np.nan,
            "ap1_delta": float(g[g["g_ap1"]][v_col].mean() - bg) if g["g_ap1"].any() else np.nan,
            "isg_delta": float(g[g["g_isg"]][v_col].mean() - bg) if g["g_isg"].any() else np.nan,
        })
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    print(f"[SAVED LONG] {OUT} shape={out.shape}", flush=True)
    print(out.sort_values("attr_delta", ascending=False).head(15).to_string(index=False), flush=True)

if os.path.exists(TMP):
    os.remove(TMP)
    print("[CLEAN] Deleted temporary parquet", flush=True)
