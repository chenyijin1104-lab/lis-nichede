import os, urllib.request, re

DST = r"./data_raw\stage16_upgrade3_spatial\GSE312698_Liver_MASLD_CosMx"
os.makedirs(DST, exist_ok=True)

# Download series matrix for donor/slide mapping
sm = os.path.join(DST, "GSE312698_series_matrix.txt.gz")
if not os.path.exists(sm):
    urllib.request.urlretrieve("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE312nnn/GSE312698/matrix/GSE312698_series_matrix.txt.gz", sm)

# Fetch exact filenames for GSM9351704..GSM9351707 (skip huge tx_file & polygons & rds; pull exprMat + metadata + fov_positions!)
for gsm in ("GSM9351704", "GSM9351705", "GSM9351706", "GSM9351707"):
    base = f"https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM9351nnn/{gsm}/suppl/"
    html = urllib.request.urlopen(base, timeout=20).read().decode("utf-8", errors="ignore")
    fns = re.findall(r'href="([^"]+\.csv\.gz)"', html)
    for fn in fns:
        if any(k in fn for k in ("exprMat", "metadata", "fov_positions")):
            out = os.path.join(DST, fn)
            if os.path.exists(out) and os.path.getsize(out) > 500:
                print(f"CACHED {fn}")
                continue
            print(f"DOWNLOADING {fn} ...")
            urllib.request.urlretrieve(base + fn, out)
            print(f"SAVED {fn} ({os.path.getsize(out)/1e6:.2f} MB)")
print("GSE312698_LIVER_MASLD_COSMX_DONE")
