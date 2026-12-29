import os
import gzip
import time
import urllib.request
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests

DST = r"./data_raw\stage7_encode_chip"
os.makedirs(DST, exist_ok=True)
BED_GZ = os.path.join(DST, "encRegTfbsClusteredWithCells.hg38.bed.gz")
URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/encRegTfbsClustered/encRegTfbsClusteredWithCells.hg38.bed.gz"

BASE = r".\results"
SEQ_PARQ = os.path.join(BASE, "stage4_motif_grammar", "dual_organ_enhancer_seqs_500bp_hg38.parquet")
OUT_DIR = os.path.join(BASE, "stage7_encode_chip")
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Download official UCSC/ENCODE GRCh38 Clustered TF ChIP-seq BED (with biosample cell-type provenance)
if not os.path.exists(BED_GZ) or os.path.getsize(BED_GZ) < 100_000_000:
    t0 = time.time()
    print(f"Downloading official UCSC/ENCODE GRCh38 ChIP-seq clusters ({URL})...", flush=True)
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=180) as r, open(BED_GZ + ".tmp", "wb") as f:
        while True:
            b = r.read(2 * 1024 * 1024)
            if not b:
                break
            f.write(b)
    os.replace(BED_GZ + ".tmp", BED_GZ)
    print(f"DONE: {os.path.getsize(BED_GZ)/1e6:.1f} MB in {time.time()-t0:.1f}s", flush=True)
else:
    print(f"CACHED: {BED_GZ} ({os.path.getsize(BED_GZ)/1e6:.1f} MB)", flush=True)

# 2. Load the 968 equal-width (500-bp) dual-organ pure-epithelial hg38 enhancers + GC quintiles
sel = pd.read_parquet(SEQ_PARQ)
sel["gc_bin"] = pd.qcut(sel["gc"], 5, labels=False)
n_enh = len(sel)
enh_by_chr = defaultdict(list)
for i, (pid, r) in enumerate(sel.iterrows()):
    enh_by_chr[str(r["chr"])].append((int(r["win_start"]), int(r["win_end"]), i))
chr_idx = {}
for c, lst in enh_by_chr.items():
    lst.sort(key=lambda x: x[0])
    chr_idx[c] = (np.array([x[0] for x in lst], np.int64),
                  np.array([x[1] for x in lst], np.int64),
                  np.array([x[2] for x in lst], np.int64))

# 3. Stream ALL ENCODE hg38 TF ChIP-seq peaks (unbiased genome-wide across ALL TFs!)
# Track BOTH: (A) Pan-ENCODE physical ChIP-seq binding AND (B) Strictly Epithelial-Cell ChIP-seq (HepG2/A549/HCT116/Caco-2/liver/kidney/MCF-7/PC-3/HEK293)
EPI_CELLS = {"HepG2", "A549", "HCT116", "Caco-2", "HEK293", "HEK293T", "MCF-7", "PC-3", "liver", "kidney", "hepatocyte", "LoVo", "T47D", "ECC-1", "Ishikawa"}
hits_all = defaultdict(lambda: np.zeros(n_enh, dtype=bool))
hits_epi = defaultdict(lambda: np.zeros(n_enh, dtype=bool))
hits_hepg2 = defaultdict(lambda: np.zeros(n_enh, dtype=bool))
hits_a549 = defaultdict(lambda: np.zeros(n_enh, dtype=bool))

t1 = time.time()
n_lines = 0
with gzip.open(BED_GZ, "rt", errors="ignore") as f:
    for line in f:
        n_lines += 1
        p = line.rstrip("\n").split("\t")
        if len(p) < 6:
            continue
        chrom = p[0]
        ci = chr_idx.get(chrom)
        if ci is None:
            continue
        s, e, tf = int(p[1]), int(p[2]), p[3]
        ls, le, lx = ci
        k = int(np.searchsorted(ls, e, side="right")) - 1
        matched = []
        while k >= 0 and ls[k] >= s - 5000:
            if le[k] >= s and ls[k] <= e:
                matched.append(int(lx[k]))
            k -= 1
        if not matched:
            continue
        cells = set(p[5].split(","))
        is_epi = bool(cells & EPI_CELLS)
        is_hep = "HepG2" in cells or "liver" in cells
        is_a549 = "A549" in cells
        ha = hits_all[tf]
        for idx in matched:
            ha[idx] = True
        if is_epi:
            he = hits_epi[tf]
            for idx in matched:
                he[idx] = True
        if is_hep:
            hh = hits_hepg2[tf]
            for idx in matched:
                hh[idx] = True
        if is_a549:
            hl = hits_a549[tf]
            for idx in matched:
                hl[idx] = True

print(f"Scanned {n_lines:,} ENCODE GRCh38 TF ChIP-seq clusters in {time.time()-t1:.1f}s | TFs hitting enhancers: ALL={len(hits_all)}, EPI={len(hits_epi)}", flush=True)

is_up = (sel["group"] == "TRIPLE_UP").values
is_dn = (sel["group"] == "TRIPLE_DN").values
is_bg = (sel["group"] == "STATIC_BG").values
gc_bins = sel["gc_bin"].values

def cmh_test(hit_vec, m1, m2):
    tables = []
    for b in range(5):
        mb1 = m1 & (gc_bins == b)
        mb2 = m2 & (gc_bins == b)
        if mb1.sum() == 0 or mb2.sum() == 0:
            continue
        a = int(hit_vec[mb1].sum()); b_ = int(mb1.sum() - a)
        c = int(hit_vec[mb2].sum()); d = int(mb2.sum() - c)
        tables.append(np.array([[a, b_], [c, d]], dtype=np.float64))
    st = StratifiedTable(tables)
    return float(st.oddsratio_pooled), float(st.test_null_odds().pvalue)

def run_table(hit_dict, label, out_csv):
    rows = []
    for tf, vec in hit_dict.items():
        if vec.sum() < 15:
            continue
        or_bg, p_bg = cmh_test(vec, is_up, is_bg)
        or_dn, p_dn = cmh_test(vec, is_up, is_dn)
        rows.append({
            "tf": tf, "total_hits": int(vec.sum()),
            "up_pct": round(100.0 * vec[is_up].mean(), 1),
            "bg_pct": round(100.0 * vec[is_bg].mean(), 1),
            "dn_pct": round(100.0 * vec[is_dn].mean(), 1),
            "CMH_OR_UPvBG": round(or_bg, 2), "p_UPvBG": p_bg,
            "CMH_OR_UPvDN": round(or_dn, 2), "p_UPvDN": p_dn,
        })
    df = pd.DataFrame(rows)
    df["q_UPvBG"] = multipletests(df["p_UPvBG"], method="fdr_bh")[1]
    df["q_UPvDN"] = multipletests(df["p_UPvDN"], method="fdr_bh")[1]
    df = df.sort_values(["p_UPvDN", "CMH_OR_UPvDN"], ascending=[True, False])
    df.to_csv(out_csv, index=False)
    print(f"\n=== {label} (Tested {len(df)} TFs, Unbiased Full ENCODE GRCh38 ChIP-seq, GC-Stratified CMH + BH-FDR) ===")
    top_up = df[df["CMH_OR_UPvDN"] > 1].head(18)
    print("  TOP ENRICHED IN TRIPLE_UP (Physical ChIP-seq Occupancy):")
    print(top_up[["tf", "up_pct", "bg_pct", "dn_pct", "CMH_OR_UPvBG", "q_UPvBG", "CMH_OR_UPvDN", "q_UPvDN"]].to_string(index=False))
    top_dn = df[df["CMH_OR_UPvDN"] < 1].sort_values("p_UPvDN").head(12)
    print("  TOP DEPLETED IN TRIPLE_UP / ENRICHED IN TRIPLE_DN (Physical ChIP-seq Occupancy):")
    print(top_dn[["tf", "up_pct", "bg_pct", "dn_pct", "CMH_OR_UPvBG", "q_UPvBG", "CMH_OR_UPvDN", "q_UPvDN"]].to_string(index=False))
    return df

run_table(hits_all, "STAGE 7A-1: PAN-ENCODE ALL-BIOSAMPLE PHYSICAL ChIP-seq", os.path.join(OUT_DIR, "encode_chip_all_biosamples_gc_cmh.csv"))
run_table(hits_epi, "STAGE 7A-2: STRICT EPITHELIAL-ONLY PHYSICAL ChIP-seq (HepG2/A549/HCT116/Caco-2/etc)", os.path.join(OUT_DIR, "encode_chip_epithelial_only_gc_cmh.csv"))
run_table(hits_hepg2, "STAGE 7A-3: HEPATIC (HepG2/Liver) PHYSICAL ChIP-seq", os.path.join(OUT_DIR, "encode_chip_hepg2_liver_gc_cmh.csv"))
run_table(hits_a549, "STAGE 7A-4: LUNG EPITHELIAL (A549) PHYSICAL ChIP-seq", os.path.join(OUT_DIR, "encode_chip_a549_lung_gc_cmh.csv"))
