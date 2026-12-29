import os, urllib.request, re

DATA_DIR = r"./data_raw\stage16_geo_hdac"
os.makedirs(DATA_DIR, exist_ok=True)

GSES = ["GSE302383", "GSE228549", "GSE251743", "GSE250542", "GSE302329", "GSE84405", "GSE309350", "GSE180248", "GSE286177"]

for gse in GSES:
    gdir = os.path.join(DATA_DIR, gse)
    os.makedirs(gdir, exist_ok=True)
    # Save full SOFT-quick metadata + sample list (GSM -> title & characteristics)
    meta_p = os.path.join(gdir, f"{gse}_soft_quick.txt")
    if not os.path.exists(meta_p):
        url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=gsm&form=text&view=brief"
        txt = urllib.request.urlopen(url, timeout=30).read().decode("utf-8", errors="ignore")
        open(meta_p, "w", encoding="utf-8").write(txt)
    s_url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=self&form=text&view=quick"
    stxt = urllib.request.urlopen(s_url, timeout=30).read().decode("utf-8", errors="ignore")
    supps = [s.strip().replace("ftp://", "https://") for s in re.findall(r"!Series_supplementary_file = (.*)", stxt)]
    for su in supps:
        fn = os.path.basename(su)
        if fn.endswith(".tar"):
            continue
        dst = os.path.join(gdir, fn)
        if os.path.exists(dst) and os.path.getsize(dst) > 1000:
            print(f"CACHED {gse}/{fn} ({os.path.getsize(dst)/1e3:.1f} KB)")
            continue
        print(f"DOWNLOADING {gse}/{fn} ...")
        urllib.request.urlretrieve(su, dst)
        print(f"SAVED {gse}/{fn} ({os.path.getsize(dst)/1e3:.1f} KB)")
print("ALL_GEO_HDAC_DOWNLOADS_DONE")
