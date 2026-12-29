import os
import glob
import urllib.request
import pandas as pd

LUNG_DIR = r"./data_raw\gse227136_lung\Aggregated_expression"
OUT_DIR = r".\results\lung_gse227136"
os.makedirs(OUT_DIR, exist_ok=True)

files = sorted(glob.glob(os.path.join(LUNG_DIR, "*.tsv")))
print(f"=== LUNG GSE227136 Aggregated files ({len(files)}) ===")
for f in files:
    print(" ", os.path.basename(f), f"({os.path.getsize(f)/1e6:.1f} MB)")

# Peek header & first 3 rows of AT2 and a mesenchymal file
at2 = pd.read_csv(os.path.join(LUNG_DIR, "epithelial_AT2_agg.tsv"), sep="\t", nrows=3)
print("\nAT2 shape (3 rows) cols:", len(at2.columns), "sample cols[:15]:", at2.columns[:15].tolist())

# Inspect GSE227136 GSM full titles & descriptions to map ALL 127 donor IDs to exact diagnosis!
u = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE227136&targ=gsm&form=text&view=brief"
txt = urllib.request.urlopen(u, timeout=30).read().decode("utf-8", errors="replace")
blocks = txt.split("^SAMPLE = ")[1:]
rows = []
for b in blocks:
    lines = b.splitlines()
    gsm = lines[0].strip()
    title = next((l.split("= ",1)[1].strip() for l in lines if l.startswith("!Sample_title =")), "")
    src = next((l.split("= ",1)[1].strip() for l in lines if l.startswith("!Sample_source_name_ch1 =")), "")
    chars = {}
    for l in lines:
        if l.startswith("!Sample_characteristics_ch1 =") and ":" in l:
            k, v = l.split("= ",1)[1].split(":", 1)
            chars[k.strip().lower()] = v.strip()
    rows.append({"gsm": gsm, "title": title, "source": src, **chars})
meta = pd.DataFrame(rows)
meta.to_csv(os.path.join(OUT_DIR, "gse227136_full_gsm_meta.csv"), index=False)
print("\nGSE227136 GSM meta cols:", meta.columns.tolist())
for c in meta.columns:
    if c not in ("gsm", "title"):
        print(f"  {c}: {meta[c].value_counts().head(10).to_dict()}")
print("\nSample meta rows:")
print(meta.head(8).to_string())
