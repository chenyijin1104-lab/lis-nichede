import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

DST_SP = r"./data_raw\stage5_expansion\liver_spatial_visium"
DST_PSC = r"./data_raw\stage5_expansion\liver_psc_snrna"
os.makedirs(DST_SP, exist_ok=True)
os.makedirs(DST_PSC, exist_ok=True)

def get_gsm_urls(gse):
    u = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=gsm&form=text&view=brief"
    txt = urllib.request.urlopen(u, timeout=25).read().decode("utf-8", errors="ignore")
    out, cur = [], {}
    for l in txt.splitlines():
        if l.startswith("^SAMPLE"):
            if cur: out.append(cur)
            cur = {"gsm": l.split(" = ")[1].strip(), "title": "", "urls": []}
        elif l.startswith("!Sample_title"):
            cur["title"] = l.split(" = ", 1)[1].strip()
        elif l.startswith("!Sample_supplementary_file"):
            raw_u = l.split(" = ", 1)[1].strip()
            if raw_u.startswith("ftp://"):
                raw_u = "https://" + raw_u[6:]
            if raw_u != "NONE":
                cur["urls"].append(raw_u)
    if cur: out.append(cur)
    return out

jobs = []
# 1. Liver Spatial Visium: GSE245620 (4 PSC) + GSE240429 (4 Healthy) -> ONLY matrix/barcodes/features/tissue_positions (SKIP huge .tif/.jpg!)
for gse in ["GSE245620", "GSE240429"]:
    for g in get_gsm_urls(gse):
        for u in g["urls"]:
            fn = u.split("/")[-1]
            if any(k in fn.lower() for k in ["barcodes.tsv", "features.tsv", "matrix.mtx", "tissue_positions"]):
                jobs.append((u, os.path.join(DST_SP, f"{gse}_{fn}")))

# 2. Liver PSC/PBC snRNA (GSE247128 SN_3pr ONLY) + Same-Lab Healthy snRNA (GSE185477 TST ONLY + metadata)
for g in get_gsm_urls("GSE247128"):
    if "SN_3pr" in g["title"]:
        for u in g["urls"]:
            jobs.append((u, os.path.join(DST_PSC, u.split("/")[-1])))
for g in get_gsm_urls("GSE185477"):
    if "(TST)" in g["title"]:
        for u in g["urls"]:
            jobs.append((u, os.path.join(DST_PSC, u.split("/")[-1])))
jobs.append(("https://ftp.ncbi.nlm.nih.gov/geo/series/GSE185nnn/GSE185477/suppl/GSE185477_Final_Metadata.txt.gz",
             os.path.join(DST_PSC, "GSE185477_Final_Metadata.txt.gz")))

print(f"Prepared {len(jobs)} lean GEO files (0 TIFF/JPEG bloat)...", flush=True)

def dl_one(url, out_p):
    if os.path.exists(out_p) and os.path.getsize(out_p) > 0:
        return os.path.basename(out_p), os.path.getsize(out_p), True
    for att in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(out_p + ".tmp", "wb") as f:
                while True:
                    b = r.read(1024 * 1024)
                    if not b: break
                    f.write(b)
            os.replace(out_p + ".tmp", out_p)
            return os.path.basename(out_p), os.path.getsize(out_p), False
        except Exception:
            time.sleep(2 * (att + 1))
    raise RuntimeError(f"Failed: {url}")

t0 = time.time()
tot_b = 0
with ThreadPoolExecutor(max_workers=6) as ex:
    futs = [ex.submit(dl_one, u, p) for u, p in jobs]
    for f in as_completed(futs):
        fn, sz, cached = f.result()
        tot_b += sz
        if not cached:
            print(f"  DONE {fn} ({sz/1e6:.1f} MB)", flush=True)
print(f"ALL {len(jobs)} LIVER SPATIAL + PSC/PBC FILES READY: {tot_b/1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)
