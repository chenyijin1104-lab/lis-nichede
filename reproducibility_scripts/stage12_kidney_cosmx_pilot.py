import os, gzip, shutil, urllib.request
import numpy as np
import pandas as pd
import anndata as ad

OUT = r"./data_raw\stage12_nature_upgrade_pilot\kidney_cosmx"
os.makedirs(OUT, exist_ok=True)
GZ_P = os.path.join(OUT, "GSE211785_slide0_annotated_iPTsubclusters.h5ad.gz")
H5_P = os.path.join(OUT, "GSE211785_slide0_annotated_iPTsubclusters.h5ad")
URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE211nnn/GSE211785/suppl/GSE211785_7_13_23_slide0_annotated_iPTsubclusters.h5ad.gz"

if not os.path.exists(H5_P):
    if not os.path.exists(GZ_P) or os.path.getsize(GZ_P) < 600_000_000:
        print("Downloading GSE211785 Kidney CosMx slide0 (620 MB)...", flush=True)
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as r, open(GZ_P, "wb") as f:
            done = 0
            while True:
                b = r.read(2 * 1024 * 1024)
                if not b: break
                f.write(b); done += len(b)
        print(f"Downloaded {done/1e6:.1f} MB", flush=True)
    print("Decompressing h5ad.gz...", flush=True)
    with gzip.open(GZ_P, "rb") as fin, open(H5_P, "wb") as fout:
        shutil.copyfileobj(fin, fout, length=4 * 1024 * 1024)
    os.remove(GZ_P)

adata = ad.read_h5ad(H5_P, backed="r")
print(f"KIDNEY COSMX SHAPE: {adata.shape}")
print("obs cols:", list(adata.obs.columns))
print("obsm keys:", list(adata.obsm.keys()))
for c in adata.obs.columns:
    if adata.obs[c].nunique() <= 40:
        print(f"  obs[{c}] ({adata.obs[c].nunique()}):", adata.obs[c].value_counts().head(12).to_dict())

BASE_RES = r".\results"
u4_up = set(pd.read_csv(os.path.join(BASE_RES, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index)
u4_dn = set(pd.read_csv(os.path.join(BASE_RES, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index)
vgenes = set(adata.var_names.astype(str))
print(f"CosMx genes={len(vgenes)} | Overlap 58-UP ({len(vgenes & u4_up)}): {sorted(vgenes & u4_up)}")
print(f"Overlap 16-DN ({len(vgenes & u4_dn)}): {sorted(vgenes & u4_dn)}")
