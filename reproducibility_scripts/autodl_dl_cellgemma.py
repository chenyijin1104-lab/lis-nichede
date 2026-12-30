#!/usr/bin/env python3
"""16-stream parallel HTTP Range downloader for google/cellgemma-e4b with strict Content-Length verification."""
import concurrent.futures
import json
import os
import time
import urllib.request

MODEL_ID = "google/cellgemma-e4b"
LOCAL_DIR = "/root/autodl-tmp/cellgemma_local"
os.makedirs(LOCAL_DIR, exist_ok=True)
TOK = os.environ.get("HF_TOKEN", "")
HDR = {"User-Agent": "python"}
if TOK:
    HDR["Authorization"] = f"Bearer {TOK}"

# Use hf-mirror API with siblings + lfs size metadata
meta_url = f"https://hf-mirror.com/api/models/{MODEL_ID}?blobs=true"
with urllib.request.urlopen(urllib.request.Request(meta_url, headers=HDR), timeout=30) as r:
    meta = json.loads(r.read().decode("utf-8"))

targets = []
for s in meta.get("siblings", []):
    fn = s["rfilename"]
    if fn == ".gitattributes":
        continue
    if fn.startswith("decoders/") and not any(fn.startswith(f"decoders/{d}/") for d in ("hepg2", "rpe1", "k562", "tahoe")):
        continue
    expected = int((s.get("lfs") or {}).get("size") or s.get("size") or 0)
    targets.append((fn, expected))

print(f"[CELLGEMMA 16x DL] Checking {len(targets)} files -> {LOCAL_DIR}", flush=True)


def fetch_chunk(url: str, start: int, end: int, part_path: str) -> int:
    for attempt in range(6):
        try:
            h = dict(HDR)
            h["Range"] = f"bytes={start}-{end}"
            req = urllib.request.Request(url, headers=h)
            with urllib.request.urlopen(req, timeout=180) as r, open(part_path, "wb") as f:
                got = 0
                while True:
                    b = r.read(1024 * 1024)
                    if not b:
                        break
                    f.write(b)
                    got += len(b)
            want = end - start + 1
            if got == want:
                return got
            raise IOError(f"Short chunk {got} != {want}")
        except Exception as e:
            if attempt == 5:
                raise RuntimeError(f"Chunk {start}-{end} failed: {e}")
            time.sleep(2 * (attempt + 1))
    return 0


def download_verified(fn: str, expected: int):
    dst = os.path.join(LOCAL_DIR, fn)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst):
        cur = os.path.getsize(dst)
        if expected > 0 and cur == expected:
            print(f"  [VERIFIED CACHE] {fn:45s} {cur/1e6:8.1f} MB", flush=True)
            return
        elif expected == 0 and cur > 10:
            print(f"  [CACHE] {fn:45s} {cur/1e6:8.1f} MB", flush=True)
            return
        else:
            print(f"  [FIX CORRUPT] {fn}: local={cur:,} != expected={expected:,}, re-downloading!", flush=True)
            os.remove(dst)

    url = f"https://hf-mirror.com/{MODEL_ID}/resolve/main/{fn}"
    t0 = time.time()
    # Large files (>= 50 MB): 16-stream parallel Range download!
    if expected >= 50 * 1024 * 1024:
        n_chunks = 16
        chunk_sz = (expected + n_chunks - 1) // n_chunks
        ranges = []
        for idx in range(n_chunks):
            s = idx * chunk_sz
            e = min(expected - 1, (idx + 1) * chunk_sz - 1)
            if s <= e:
                ranges.append((idx, s, e, f"{dst}.c{idx:02d}"))
        print(f"  [16x RANGE] {fn} ({expected/1e9:.2f} GB) across {len(ranges)} streams...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
            futs = [ex.submit(fetch_chunk, url, s, e, p) for _, s, e, p in ranges]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
        tmp = dst + ".assembled"
        with open(tmp, "wb") as out_f:
            for _, _, _, p in ranges:
                with open(p, "rb") as in_f:
                    while True:
                        b = in_f.read(4 * 1024 * 1024)
                        if not b:
                            break
                        out_f.write(b)
                os.remove(p)
        assert os.path.getsize(tmp) == expected, f"Size mismatch {os.path.getsize(tmp)} != {expected}"
        os.replace(tmp, dst)
        dt = time.time() - t0
        print(f"  [OK 16x] {fn:45s} {expected/1e6:8.1f} MB in {dt:.1f}s ({expected/1e6/max(dt,1):.1f} MB/s)", flush=True)
    else:
        tmp = dst + ".part"
        for attempt in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=HDR), timeout=180) as r, open(tmp, "wb") as f:
                    while True:
                        b = r.read(1024 * 1024)
                        if not b:
                            break
                        f.write(b)
                if expected == 0 or os.path.getsize(tmp) == expected:
                    os.replace(tmp, dst)
                    print(f"  [OK] {fn:45s} {os.path.getsize(dst)/1e6:8.1f} MB", flush=True)
                    return
                raise IOError(f"Short file {os.path.getsize(tmp)} != {expected}")
            except Exception as e:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))


t_all = time.time()
for fn, exp in targets:
    download_verified(fn, exp)
print(f"[ALL CELLGEMMA FILES VERIFIED READY] in {(time.time()-t_all)/60:.1f} min!", flush=True)
