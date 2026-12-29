import os, json, re, urllib.request
import numpy as np
import pandas as pd
from scipy import stats

OUT = r".\results\stage12_perturbseq_pilot"
os.makedirs(OUT, exist_ok=True)
BASE_RES = r".\results"
u4_up = set(pd.read_csv(os.path.join(BASE_RES, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index)
u4_dn = set(pd.read_csv(os.path.join(BASE_RES, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index)
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
u4_up -= ECM_BAN; u4_dn -= ECM_BAN

# 1. Fetch MSigDB C4 3CA Gavish 2023 41 pan-cancer meta-programs directly from Enrichr / MSigDB JSON API!
print("=== 1. 3CA (GAVISH NATURE 2023) 41 PAN-CANCER META-PROGRAM OVERLAP TEST ===", flush=True)
# Try MSigDB direct JSON/GMT for c4.3ca.v2024.1.Hs.symbols.gmt (or v2023.2)
mp_dict = {}
for ver in ["2024.1.Hs", "2023.2.Hs"]:
    url = f"https://data.broadinstitute.org/gsea-msigdb/msigdb/release/{ver}/c4.3ca.v{ver}.symbols.gmt"
    try:
        raw = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=20).read().decode("utf-8", errors="ignore")
        for line in raw.splitlines():
            parts = line.strip().split("\t")
            if len(parts) >= 3 and "GAVISH_3CA_METAPROGRAM" in parts[0]:
                mp_dict[parts[0]] = set(parts[2:])
        if mp_dict:
            print(f"Loaded {len(mp_dict)} Gavish 3CA meta-programs from MSigDB {ver}!")
            break
    except Exception as e:
        print(f"  MSigDB {ver} miss: {e}")

if mp_dict:
    N_BG = 20000
    rows = []
    for mp, gset in sorted(mp_dict.items()):
        ov_u = sorted(u4_up & gset)
        ov_d = sorted(u4_dn & gset)
        # Fisher exact test for UP overlap
        k, M, n = len(ov_u), len(gset), len(u4_up)
        p_u = stats.hypergeom.sf(k - 1, N_BG, M, n) if k > 0 else 1.0
        jacc = k / max(len(u4_up | gset), 1)
        rows.append({"MP": mp.replace("GAVISH_3CA_METAPROGRAM_", ""), "MP_size": M, "UP_overlap": k, "UP_pct_of_58": 100.0 * k / n,
                     "Jaccard": jacc, "hypergeom_p": p_u, "DN_overlap": len(ov_d), "genes": ",".join(ov_u)})
    df_mp = pd.DataFrame(rows).sort_values("hypergeom_p")
    df_mp.to_csv(os.path.join(OUT, "gavish_3ca_41mp_orthogonality.csv"), index=False)
    print(df_mp.head(15)[["MP", "MP_size", "UP_overlap", "UP_pct_of_58", "Jaccard", "hypergeom_p", "genes"]].to_string(index=False))
    all_mp_union = set().union(*mp_dict.values())
    print(f"  Summary: Total 58-UP genes present in ANY of top 41 3CA MPs = {len(u4_up & all_mp_union)}/58 ({100*len(u4_up & all_mp_union)/58:.1f}%) | Max single-MP Jaccard = {df_mp['Jaccard'].max():.3f}")

# 2. Live streaming probe of Tahoe-100M (first 20 rows + metadata tables on Hugging Face!)
print("\n=== 2. TAHOE-100M LIVE STREAMING & METADATA PROBE ===", flush=True)
try:
    hf_meta = json.loads(urllib.request.urlopen(urllib.request.Request("https://huggingface.co/api/datasets/tahoebio/Tahoe-100M", headers={"User-Agent": "Mozilla/5.0"}), timeout=20).read().decode("utf-8"))
    sibs = [s["rfilename"] for s in hf_meta.get("siblings", [])]
    meta_files = [f for f in sibs if "meta" in f.lower() or "drug" in f.lower() or "cell" in f.lower() or "gene" in f.lower() or f.endswith(".parquet") and "train" not in f.lower()]
    print(f"Tahoe-100M total repo files: {len(sibs)} | Metadata files ({len(meta_files)}):", meta_files[:12])
    # Try streaming 5 samples via datasets!
    from datasets import load_dataset
    ds_cell = load_dataset("tahoebio/Tahoe-100M", "cell_line_metadata", split="train")
    print(f"  Tahoe-100M cell_line_metadata rows={len(ds_cell)}, cols={ds_cell.column_names}")
    print("  Sample cell lines:", list(set(ds_cell["cell_name"]))[:20])
    ds_drug = load_dataset("tahoebio/Tahoe-100M", "drug_metadata", split="train")
    print(f"  Tahoe-100M drug_metadata rows={len(ds_drug)}, cols={ds_drug.column_names}")
except Exception as e:
    print(f"  Tahoe-100M probe note: {e}")
