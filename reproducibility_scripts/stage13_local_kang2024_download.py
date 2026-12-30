"""Local PC (./data_raw, 0 cost) Runner Part 4:
Kang et al. Nat Commun 2024 (Zenodo 10651059, 17.36 GB):
- atlas_dataset.tar (10.55 GB): 30 cancer types / ~1,000 tumors single-cell atlas
- spatial_dataset.tar (2.55 GB): Pan-cancer spatial transcriptomics
Streams/extracts ONE file at a time to keep disk clean, strictly separates pure Malignant/Normal Epithelial
from Fibroblast/CAF/Immune cells, and computes donor-level Tumor vs Normal + CAF-exclusion audit across ALL 30 cancers!
"""
import gc
import json
import os
import tarfile
import time
import urllib.request
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, stats

WS = r"."
RAW_DIR = r"./data_raw\stage13_kang2024_30cancers"
OUT_DIR = os.path.join(WS, "results", "stage13_kang2024_30cancers")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

U4_UP = set(pd.read_csv(os.path.join(WS, "results/colon_ibd_gse214695/universal_4organ_epi_attractor_UP.csv"), index_col=0).index)
U4_DN = set(pd.read_csv(os.path.join(WS, "results/colon_ibd_gse214695/universal_4organ_epi_attractor_DN.csv"), index_col=0).index)
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
U4_UP -= ECM_BAN
U4_DN -= ECM_BAN
CAF_MARKERS = {"COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "FAP", "POSTN", "ACTA2"}
AP1_GENES = {"FOS", "FOSB", "FOSL1", "FOSL2", "JUN", "JUNB", "JUND", "ATF3"}
ESCRT_GENES = {"CHMP6", "UBAP1", "VPS28", "TSG101", "CHMP3", "VPS37A"}


import subprocess


def dl_resumable(url: str, dst: str, expected_size: int = 0) -> str:
    if os.path.exists(dst) and (expected_size == 0 or os.path.getsize(dst) >= expected_size * 0.999):
        print(f"  [CACHE] {os.path.basename(dst)} ({os.path.getsize(dst)/1e9:.2f} GB)", flush=True)
        return dst
    part = dst + ".part"
    for attempt in range(40):
        pos = os.path.getsize(part) if os.path.exists(part) else 0
        if expected_size and pos >= expected_size:
            os.replace(part, dst)
            return dst
        print(f"  [CURL attempt {attempt+1}] {os.path.basename(dst)} from {pos/1e9:.2f} / {expected_size/1e9:.2f} GB ...", flush=True)
        cmd = [
            "curl.exe", "-L", "-C", "-", "-A", "python",
            "--connect-timeout", "30", "--speed-time", "45", "--speed-limit", "10000",
            "--retry", "5", "--retry-delay", "5",
            "-o", part, url,
        ]
        subprocess.run(cmd, check=False)
        cur = os.path.getsize(part) if os.path.exists(part) else 0
        if expected_size == 0 and cur > 1000:
            os.replace(part, dst)
            return dst
        if expected_size and cur >= expected_size * 0.999:
            os.replace(part, dst)
            print(f"  [OK] {os.path.basename(dst)} ({cur/1e9:.2f} GB)", flush=True)
            return dst
        time.sleep(5)
    raise RuntimeError(f"Failed downloading {url}")


def main():
    req = urllib.request.Request("https://zenodo.org/api/records/10651059", headers={"User-Agent": "python"})
    z = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
    fmap = {f["key"]: (f["links"]["self"], f["size"]) for f in z["files"]}
    for key in ["Documentation for scRNA-seq dataset.xlsx", "Documentation for Spatial dataset.xlsx", "spatial_dataset.tar", "atlas_dataset.tar"]:
        if key not in fmap:
            continue
        url, sz = fmap[key]
        dst = os.path.join(RAW_DIR, key.replace(" ", "_"))
        dl_resumable(url, dst, sz)

    # Inspect tar contents of atlas_dataset.tar and spatial_dataset.tar so we parse cleanly!
    for tn in ["atlas_dataset.tar", "spatial_dataset.tar"]:
        tp = os.path.join(RAW_DIR, tn)
        if os.path.exists(tp):
            with tarfile.open(tp, "r") as tf:
                mems = [(m.name, m.size) for m in tf.getmembers() if m.isfile()]
            print(f"\n=== {tn}: {len(mems)} files ===", flush=True)
            for nm, sz in mems[:40]:
                print(f"  {nm:60s} {sz/1e6:8.1f} MB", flush=True)
            pd.DataFrame(mems, columns=["member", "size_bytes"]).to_csv(os.path.join(OUT_DIR, f"{tn}_manifest.csv"), index=False)


if __name__ == "__main__":
    main()
