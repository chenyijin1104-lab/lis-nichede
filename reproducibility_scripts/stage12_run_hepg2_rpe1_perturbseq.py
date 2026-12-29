import os, json, urllib.request
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

OUT_D = r"./data_raw\stage12_nature_upgrade_pilot\replogle_nadig_hf"
os.makedirs(OUT_D, exist_ok=True)
RES_OUT = r".\results\stage12_perturbseq_pilot"
os.makedirs(RES_OUT, exist_ok=True)
BASE_RES = r".\results"

# 1. Inspect exact file sizes in tahoebio/replogle-nadig-de-rhaister
repo = "tahoebio/replogle-nadig-de-rhaister"
for sub in ["", "/pdex", "/cell_eval", "/definition"]:
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main{sub}"
    items = json.loads(urllib.request.urlopen(url, timeout=15).read().decode("utf-8"))
    for it in items:
        if it["type"] == "file":
            print(f"  FILE: {it['path']:40s} {it.get('size',0)/1e6:8.1f} MB", flush=True)

# Download pdex/all_pdex.parquet (or cell_eval/all_delta.parquet) to D:\
target_path = "cell_eval/all_delta.parquet"
# Check size of all_delta vs all_pdex first
ce = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}/tree/main/cell_eval", timeout=15).read().decode("utf-8"))
pdex = json.loads(urllib.request.urlopen(f"https://huggingface.co/api/datasets/{repo}/tree/main/pdex", timeout=15).read().decode("utf-8"))
cands = ce + pdex
cands.sort(key=lambda x: x.get("size", 1e12))
pick = cands[0]
print(f"\nPicking smallest complete DE parquet: {pick['path']} ({pick['size']/1e6:.1f} MB)", flush=True)

local_pq = os.path.join(OUT_D, os.path.basename(pick["path"]))
dl_url = f"https://huggingface.co/datasets/{repo}/resolve/main/{pick['path']}"
if not os.path.exists(local_pq) or os.path.getsize(local_pq) < pick["size"] * 0.99:
    req = urllib.request.Request(dl_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=300) as r, open(local_pq, "wb") as fp:
        done = 0
        while True:
            b = r.read(2 * 1024 * 1024)
            if not b: break
            fp.write(b); done += len(b)
    print(f"Downloaded {done/1e6:.1f} MB -> {local_pq}", flush=True)

pf = pq.ParquetFile(local_pq)
print("Parquet schema:", pf.schema_arrow, "\nNum rows:", pf.metadata.num_rows, "Num row groups:", pf.num_row_groups, flush=True)
df0 = pf.read_row_group(0).to_pandas()
print("Sample rows:\n", df0.head(5).to_string())
