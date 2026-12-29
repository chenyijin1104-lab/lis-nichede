import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

DST = r"./data_raw"
os.makedirs(DST, exist_ok=True)

FILES = [
    ("GSE227136_Aggregated_expression.tar.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE227nnn/GSE227136/suppl/GSE227136_Aggregated_expression.tar.gz", 4),
    ("GSE183277_sn_metadata.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE183nnn/GSE183277/suppl/GSE183277_Kidney_Healthy-Injury_Cell_Atlas_snCv3_Metadata_03282022.txt.gz", 2),
    ("GSE183277_sn_counts.RDS.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE183nnn/GSE183277/suppl/GSE183277_Kidney_Healthy-Injury_Cell_Atlas_snCv3_Counts_03282022.RDS.gz", 6),
    ("GSE298023_RAW.tar", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE298nnn/GSE298023/suppl/GSE298023_RAW.tar", 6),
]

def download_chunk(url, start, end, part_path):
    for attempt in range(5):
        try:
            existing = os.path.getsize(part_path) if os.path.exists(part_path) else 0
            target_len = end - start + 1
            if existing == target_len:
                return target_len
            cur_start = start + existing
            req = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0",
                "Range": f"bytes={cur_start}-{end}",
            })
            with urllib.request.urlopen(req, timeout=90) as resp:
                code = resp.getcode()
                mode = "ab" if (existing > 0 and code == 206) else "wb"
                if mode == "wb":
                    existing = 0
                with open(part_path, mode) as fh:
                    while True:
                        buf = resp.read(1024 * 1024)
                        if not buf:
                            break
                        fh.write(buf)
            if os.path.getsize(part_path) == target_len:
                return target_len
        except Exception as e:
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
    chunk_sz = (total + n_parts - 1) // n_parts
    parts = []
    for i in range(n_parts):
        s = i * chunk_sz
        e = min(total - 1, s + chunk_sz - 1)
        if s <= e:
            parts.append((s, e, f"{out_path}.part{i}"))
    print(f"START  {fname} ({total/1e6:.1f} MB across {len(parts)} Range streams)...", flush=True)
    with ThreadPoolExecutor(max_workers=len(parts)) as ex:
        futs = [ex.submit(download_chunk, url, s, e, pp) for s, e, pp in parts]
        for fut in as_completed(futs):
            fut.result()
    # Concatenate cleanly and verify exact byte size
    with open(out_path, "wb") as out_fh:
        for _, _, pp in parts:
            with open(pp, "rb") as in_fh:
                while True:
                    b = in_fh.read(4 * 1024 * 1024)
                    if not b:
                        break
                    out_fh.write(b)
            os.remove(pp)
    final_sz = os.path.getsize(out_path)
    assert final_sz == total, f"Size mismatch {final_sz} != {total}"
    dt = max(time.time() - t0, 1e-3)
    print(f"DONE   {fname}: {final_sz/1e6:.1f} MB in {dt:.1f}s ({final_sz/1e6/dt:.2f} MB/s)", flush=True)

if __name__ == "__main__":
    for fname, url, n_parts in FILES:
        download_parallel(fname, url, n_parts)
    print("ALL 4 PAN-ORGAN FILES DOWNLOADED & VERIFIED.", flush=True)
