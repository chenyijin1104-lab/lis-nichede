import os
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

PROBE_JSON = r".\results\stage1_multi_organ_probe.json"
OUT_DIR = r"./data_raw\gse195460_kidney_multiome"
os.makedirs(OUT_DIR, exist_ok=True)

with open(PROBE_JSON, "r", encoding="utf-8") as fh:
    items = json.load(fh)["GSE195460_h5"]

def dl_one(rec):
    fn, url = rec["file"], rec["url"]
    out = os.path.join(OUT_DIR, fn)
    for att in range(4):
        try:
            hreq = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(hreq, timeout=20) as hr:
                rlen = int(hr.headers.get("Content-Length", "0"))
            ex = os.path.getsize(out) if os.path.exists(out) else 0
            if rlen > 0 and ex == rlen:
                return f"CACHED {fn} ({ex/1e6:.1f} MB)"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            if 0 < ex < rlen:
                req.add_header("Range", f"bytes={ex}-")
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=90) as resp:
                mode = "ab" if (ex > 0 and resp.getcode() == 206) else "wb"
                if mode == "wb":
                    ex = 0
                with open(out, mode) as fh:
                    while True:
                        buf = resp.read(1024 * 1024)
                        if not buf:
                            break
                        fh.write(buf)
            fsz = os.path.getsize(out)
            if rlen > 0 and fsz != rlen:
                raise IOError(f"Size mismatch {fsz}!={rlen}")
            dt = max(time.time() - t0, 1e-3)
            return f"DONE   {fn} ({fsz/1e6:.1f} MB in {dt:.1f}s @ {(fsz-ex)/1e6/dt:.2f} MB/s)"
        except Exception as e:
            time.sleep(2 * (att + 1))
    return f"FAILED {fn}"

t_all = time.time()
print(f"Downloading {len(items)} GSE195460 Kidney snATAC+snRNA .h5 files (6 workers)...", flush=True)
with ThreadPoolExecutor(max_workers=6) as ex:
    futs = [ex.submit(dl_one, it) for it in items]
    for i, f in enumerate(as_completed(futs), 1):
        print(f"[{i:02d}/{len(items)}] {f.result()}", flush=True)
print(f"ALL DONE in {time.time()-t_all:.1f}s", flush=True)
