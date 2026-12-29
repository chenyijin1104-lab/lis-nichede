import os, glob, re
import pandas as pd

D = r"./data_raw\stage16_geo_hdac"
for gse in sorted(os.listdir(D)):
    gd = os.path.join(D, gse)
    if not os.path.isdir(gd):
        continue
    print(f"\n================ {gse} ================")
    soft = os.path.join(gd, f"{gse}_soft_quick.txt")
    if os.path.exists(soft):
        txt = open(soft, encoding="utf-8", errors="ignore").read()
        gsms = re.findall(r"\^SAMPLE = (GSM\d+)", txt)
        titles = re.findall(r"!Sample_title = (.*)", txt)
        print(f"  GSMs ({len(gsms)}): {list(zip(gsms[:12], [t.strip() for t in titles[:12]]))}")
    for fp in sorted(os.listdir(gd)):
        if fp.endswith("_soft_quick.txt"):
            continue
        full = os.path.join(gd, fp)
        try:
            if fp.endswith(".xlsx"):
                xl = pd.ExcelFile(full)
                print(f"  FILE {fp} sheets={xl.sheet_names}")
                df = pd.read_excel(full, sheet_name=xl.sheet_names[0], nrows=3)
            elif fp.endswith(".csv") or fp.endswith(".csv.gz"):
                df = pd.read_csv(full, nrows=3)
            else:
                df = pd.read_csv(full, sep="\t", nrows=3)
            print(f"  FILE {fp} cols({len(df.columns)})={list(df.columns[:16])}")
            print("    head0:", df.iloc[0, :6].tolist())
        except Exception as e:
            print(f"  FILE {fp} ERR={e}")
