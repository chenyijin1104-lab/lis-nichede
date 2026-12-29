import os, time, urllib.request

DST = r"./data_raw\nature_expansion_s7_10\tcga_pancan"
os.makedirs(DST, exist_ok=True)

FILES = [
    ("Survival_SupplementalTable_S1.tsv", "https://pancanatlas.xenahubs.net/download/Survival_SupplementalTable_S1_20171025_xena_sp"),
    ("TCGA_phenotype.tsv.gz", "https://pancanatlas.xenahubs.net/download/TCGA_phenotype_denseDataOnlyDownload.tsv.gz"),
    ("EBPlusPlusAdjustPANCAN_geneExp.xena.gz", "https://pancanatlas.xenahubs.net/download/EB%2B%2BAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz"),
]

for fn, url in FILES:
    out = os.path.join(DST, fn)
    if os.path.exists(out) and os.path.getsize(out) > 10000:
        print(f"CACHED {fn} ({os.path.getsize(out)/1e6:.2f} MB)", flush=True)
        continue
    for att in range(6):
        try:
            t0 = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
            with urllib.request.urlopen(req, timeout=300) as r, open(out + ".tmp", "wb") as f:
                while True:
                    b = r.read(2 * 1024 * 1024)
                    if not b: break
                    f.write(b)
            os.replace(out + ".tmp", out)
            print(f"DONE   {fn}: {os.path.getsize(out)/1e6:.2f} MB in {time.time()-t0:.1f}s", flush=True)
            time.sleep(3)
            break
        except Exception as e:
            wait = 10 * (att + 1)
            print(f"  RETRY {fn} att={att+1} ({e}), sleeping {wait}s...", flush=True)
            time.sleep(wait)
print("TCGA PANCAN ATLAS READY.", flush=True)
