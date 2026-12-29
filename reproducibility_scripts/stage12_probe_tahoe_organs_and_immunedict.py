import os, urllib.request, json
import pandas as pd
import pyarrow.parquet as pq

OUT = r"./data_raw\stage12_nature_upgrade_pilot"
os.makedirs(OUT, exist_ok=True)

# 1. Download Tahoe-100M cell_line_metadata.parquet & drug_metadata.parquet directly to D:\ (zero C:\ cache!)
for fn in ["cell_line_metadata.parquet", "drug_metadata.parquet"]:
    dst = os.path.join(OUT, f"tahoe_{fn}")
    url = f"https://huggingface.co/datasets/tahoebio/Tahoe-100M/resolve/main/metadata/{fn}"
    if not os.path.exists(dst):
        urllib.request.urlretrieve(url, dst)
    df = pq.read_table(dst).to_pandas()
    print(f"\n[TAHOE {fn}] shape={df.shape} | cols={list(df.columns)}")
    if "Organ" in df.columns:
        org_cells = df.drop_duplicates("cell_name").groupby("Organ")["cell_name"].apply(list)
        print("  Unique cell lines by Organ:")
        for org, clist in org_cells.items():
            print(f"    {org:25s} ({len(clist):2d}): {clist}")
    elif "drug" in df.columns:
        print(f"  Total unique drugs={df['drug'].nunique()} | cols sample:")
        if "moa-fine" in df.columns:
            print("  Top 15 MoAs:", df["moa-fine"].value_counts().head(15).to_dict())
        elif "moa-broad" in df.columns:
            print("  Top 15 MoAs:", df["moa-broad"].value_counts().head(15).to_dict())

# 2. Download GSE202186_map-scRNAseq-cytokines-dictionary.xlsx (22 KB) & check Nature 2024 Immune Dictionary PMC XML for supplementary links!
dst_imm = os.path.join(OUT, "GSE202186_map_cytokines.xlsx")
urllib.request.urlretrieve("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE202nnn/GSE202186/suppl/GSE202186_map-scRNAseq-cytokines-dictionary.xlsx", dst_imm)
xl = pd.ExcelFile(dst_imm)
print(f"\n[GSE202186 IMMUNE DICTIONARY MAP] sheets={xl.sheet_names}")
for sh in xl.sheet_names[:3]:
    d = xl.parse(sh)
    print(f"  Sheet '{sh}': shape={d.shape} | cols={list(d.columns)} | sample={d.head(3).values.tolist()}")
