import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

DST = r"./data_raw\stage5_expansion"
os.makedirs(DST, exist_ok=True)

FILES = [
    ("GSE214695_cell_annotation.csv.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE214nnn/GSE214695/suppl/GSE214695_cell_annotation.csv.gz", 1),
    ("GSE214695_RAW.tar", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE214nnn/GSE214695/suppl/GSE214695_RAW.tar", 6),
    ("GSE211785_EXPORT_ST_umap.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE211nnn/GSE211785/suppl/GSE211785_EXPORT_ST_umap.txt.gz", 1),
    ("GSE211785_EXPORT_ST_counts.rds.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE211nnn/GSE211785/suppl/GSE211785_EXPORT_ST_counts.rds.gz", 4),
]

def download_chunk(url, start, end, part_path):
    for attempt in range(5):
        try:
            existing = os.path.getsize(part_path) if os.path.exists(part_path) else 0
            target_len = end - start + 1
            if existing == target_len:
                return target_len
            cur_start = start + existing
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={cur_start}-{end}"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                mode = "ab" if (existing > 0 and resp.getcode() == 206) else "wb"
                with open(part_path, mode) as fh:
                    while True:
                        buf = resp.read(1024 * 1024)
                        if not buf:
                            break
                        fh.write(buf)
            if os.path.getsize(part_path) == target_len:
                return target_len
        except Exception:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Chunk failed: {part_path}")

def download_parallel(fname, url, n_parts):
    out_path = os.path.join(DST, fname)
    hreq = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(hreq, timeout=30) as hr:
        total = int(hr.headers.get("Content-Length", "0"))
    if os.path.exists(out_path) and os.path.getsize(out_path) == total and total > 0:
        print(f"CACHED {fname} ({total/1e6:.1f} MB)", flush=True)
        return
    t0 = time.time()
    if n_parts == 1 or total < 5_000_000:
        urllib.request.urlretrieve(url, out_path)
        print(f"DONE   {fname}: {os.path.getsize(out_path)/1e6:.2f} MB in {time.time()-t0:.1f}s", flush=True)
        return
    chunk_sz = (total + n_parts - 1) // n_parts
    parts = [(i * chunk_sz, min(total - 1, (i + 1) * chunk_sz - 1), f"{out_path}.part{i}") for i in range(n_parts) if i * chunk_sz < total]
    print(f"START  {fname} ({total/1e6:.1f} MB across {len(parts)} streams)...", flush=True)
    with ThreadPoolExecutor(max_workers=len(parts)) as ex:
        for fut in as_completed([ex.submit(download_chunk, url, s, e, pp) for s, e, pp in parts]):
            fut.result()
    with open(out_path, "wb") as out_fh:
        for _, _, pp in parts:
            with open(pp, "rb") as in_fh:
                while True:
                    b = in_fh.read(4 * 1024 * 1024)
                    if not b:
                        break
                    out_fh.write(b)
            os.remove(pp)
    dt = max(time.time() - t0, 1e-3)
    print(f"DONE   {fname}: {os.path.getsize(out_path)/1e6:.1f} MB in {dt:.1f}s ({os.path.getsize(out_path)/1e6/dt:.2f} MB/s)", flush=True)

if __name__ == "__main__":
    for fname, url, n_parts in FILES:
        download_parallel(fname, url, n_parts)
    print("STAGE 5 CORE FILES READY.", flush=True)
