import os
import json
import time
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

BASE = r".\results"
KID_AT = os.path.join(BASE, "kidney_gse195460_snatac")
OUT_DIR = os.path.join(BASE, "stage4_motif_grammar")
os.makedirs(OUT_DIR, exist_ok=True)

# 1. Load STRICT dual-organ epithelial-dominant hg38 distal enhancers (N=12,303)
p_epi = pd.read_csv(os.path.join(KID_AT, "clean_dual_organ_pure_epi_enhancers_hg38.csv"), index_col=0)
p_epi["mid"] = (p_epi["start"] + p_epi["end"]) // 2
p_epi["win_start"] = np.maximum(0, p_epi["mid"] - 250)
p_epi["win_end"] = p_epi["win_start"] + 500
p_epi["mean_acc"] = 0.5 * (p_epi["mean_log2cpm_Liv"] + p_epi["mean_log2cpm_Kid"])

tri_up = p_epi[(p_epi["lfc_Liv_MASH"] > 0.30) & (p_epi["lfc_Liv_ALD_AC"] > 0.30) & (p_epi["lfc_Kid_DN_PT"] > 0.20)].copy()
tri_dn_pool = p_epi[(p_epi["lfc_Liv_MASH"] < -0.25) & (p_epi["lfc_Liv_ALD_AC"] < -0.25) & (p_epi["lfc_Kid_DN_PT"] < -0.20)].copy()
bg_pool = p_epi[(p_epi["lfc_Liv_MASH"].abs() < 0.20) & (p_epi["lfc_Liv_ALD_AC"].abs() < 0.25) & (p_epi["lfc_Kid_DN_PT"].abs() < 0.20)].copy()

# Deterministic 1:1 / 2:1 accessibility-matched selection (exact nearest mean_acc without replacement!)
def match_by_acc(target_df, pool_df, ratio=1):
    chosen = []
    avail = pool_df[["mean_acc"]].copy()
    for acc_val in target_df["mean_acc"].values:
        for _ in range(ratio):
            if avail.empty:
                break
            idx = (avail["mean_acc"] - acc_val).abs().idxmin()
            chosen.append(idx)
            avail = avail.drop(index=idx)
    return pool_df.loc[chosen].copy()

tri_dn = match_by_acc(tri_up, tri_dn_pool, ratio=1)
stat_bg = match_by_acc(tri_up, bg_pool, ratio=2)
tri_up["group"] = "TRIPLE_UP"
tri_dn["group"] = "TRIPLE_DN"
stat_bg["group"] = "STATIC_BG"
sel = pd.concat([tri_up, tri_dn, stat_bg], axis=0)
sel = sel[~sel.index.duplicated(keep="first")]
print(f"Selected standardized 500-bp hg38 enhancers: TRIPLE_UP={len(tri_up)}, TRIPLE_DN={len(tri_dn)}, STATIC_BG={len(stat_bg)} (total={len(sel)})", flush=True)
print(f"  Mean accessibility check: UP={tri_up['mean_acc'].mean():.2f}, DN={tri_dn['mean_acc'].mean():.2f}, BG={stat_bg['mean_acc'].mean():.2f}", flush=True)

# 2. Fetch authentic hg38 DNA sequences from UCSC REST API (cached on disk!)
seq_path = os.path.join(OUT_DIR, "dual_organ_enhancer_seqs_500bp_hg38.parquet")
if os.path.exists(seq_path):
    seq_df = pd.read_parquet(seq_path)
    seqs = dict(zip(seq_df.index, seq_df["dna"]))
else:
    seqs = {}

missing = [pid for pid in sel.index if pid not in seqs or len(seqs[pid]) != 500]
print(f"Fetching {len(missing)} authentic 500-bp hg38 sequences from UCSC API...", flush=True)

def fetch_ucsc(pid, chrom, start, end):
    url = f"https://api.genome.ucsc.edu/getData/sequence?genome=hg38;chrom={chrom};start={int(start)};end={int(end)}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=20) as r:
                d = json.loads(r.read().decode("utf-8"))
            s = d["dna"].upper()
            if len(s) == 500:
                return pid, s
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return pid, None

if missing:
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(fetch_ucsc, pid, sel.loc[pid, "chr"], sel.loc[pid, "win_start"], sel.loc[pid, "win_end"]) for pid in missing]
        done = 0
        for f in as_completed(futs):
            pid, s = f.result()
            if s is not None:
                seqs[pid] = s
            done += 1
            if done % 200 == 0:
                print(f"  Fetched {done}/{len(missing)}...", flush=True)
    sel["dna"] = [seqs.get(pid, "") for pid in sel.index]
    sel = sel[sel["dna"].str.len() == 500].copy()
    sel["gc"] = sel["dna"].apply(lambda s: (s.count("G") + s.count("C")) / 500.0)
    sel.to_parquet(seq_path)
else:
    sel = seq_df.loc[sel.index.intersection(seq_df.index)].copy()
print(f"Saved {len(sel)} verified 500-bp hg38 sequences | GC mean: UP={sel[sel['group']=='TRIPLE_UP']['gc'].mean():.3f}, DN={sel[sel['group']=='TRIPLE_DN']['gc'].mean():.3f}, BG={sel[sel['group']=='STATIC_BG']['gc'].mean():.3f}", flush=True)

# 3. Fetch authentic JASPAR 2024 CORE Vertebrate PFMs via official REST API
JASPAR_PANEL = [
    ("MA0099.3", "FOS::JUN_AP1"), ("MA1128.1", "FOSL1::JUN_AP1"), ("MA0605.2", "ATF3"),
    ("MA0018.4", "CREB1"), ("MA0090.3", "TEAD1"), ("MA0809.2", "TEAD4"),
    ("MA0867.2", "SOX4"), ("MA0077.1", "SOX9"), ("MA0599.1", "KLF5"),
    ("MA0039.4", "KLF4"), ("MA0640.2", "ELF3"), ("MA0598.3", "EHF"),
    ("MA0107.1", "RELA_NFKB"), ("MA0105.4", "NFKB1"), ("MA0513.1", "SMAD2::SMAD3"),
    ("MA0144.2", "STAT3"), ("MA0466.3", "CEBPB"), ("MA1105.2", "GRHL2"),
    ("MA0525.2", "TP63"), ("MA0139.1", "CTCF"), ("MA0079.5", "SP1"),
    ("MA0114.4", "HNF4A"), ("MA0153.2", "HNF1B"), ("MA0046.2", "HNF1A"),
    ("MA1148.1", "PPARA::RXRA"), ("MA0102.4", "CEBPA"), ("MA0148.4", "FOXA1"),
    ("MA0047.3", "FOXA2"), ("MA0679.2", "ONECUT1"), ("MA1111.1", "NR2F2"),
]

pfm_cache = os.path.join(OUT_DIR, "jaspar2024_pfms.json")
if os.path.exists(pfm_cache):
    pfms = json.load(open(pfm_cache))
else:
    pfms = {}
for mid, label in JASPAR_PANEL:
    if mid in pfms:
        continue
    url = f"https://jaspar.elixir.no/api/v1/matrix/{mid}/?format=json"
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            d = json.loads(r.read().decode("utf-8"))
        pfms[mid] = {"label": label, "name": d["name"], "pfm": d["pfm"]}
    except Exception as e:
        print(f"  WARN JASPAR fetch failed for {mid} ({label}): {e}", flush=True)
json.dump(pfms, open(pfm_cache, "w"), indent=2)
print(f"Loaded {len(pfms)}/{len(JASPAR_PANEL)} authentic JASPAR CORE Vertebrate PFMs.", flush=True)

# 4. Vectorized PWM scanning (log-odds vs genome-neutral 0.25, relative score >= 0.82) + Vita 2026 Composition-Matched Conditional Permutation Null!
BASE_MAP = np.full(128, 4, dtype=np.int8)
BASE_MAP[ord("A")] = 0; BASE_MAP[ord("C")] = 1; BASE_MAP[ord("G")] = 2; BASE_MAP[ord("T")] = 3

def encode_seqs(dna_list):
    arr = np.empty((len(dna_list), 500), dtype=np.int8)
    for i, s in enumerate(dna_list):
        arr[i] = BASE_MAP[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
    return arr

def build_pwm(pfm_dict):
    # Rows A, C, G, T + N=0 column
    mat = np.array([pfm_dict["A"], pfm_dict["C"], pfm_dict["G"], pfm_dict["T"]], dtype=np.float64)
    col_sum = mat.sum(axis=0, keepdims=True)
    probs = (mat + 0.5) / (col_sum + 2.0)  # Haldane pseudocount
    pwm = np.log2(probs / 0.25)
    pwm_ext = np.vstack([pwm, np.full((1, pwm.shape[1]), -10.0)])
    # Reverse complement PWM: swap A<->T (0<->3), C<->G (1<->2), reverse columns
    rc = pwm[[3, 2, 1, 0], ::-1]
    rc_ext = np.vstack([rc, np.full((1, rc.shape[1]), -10.0)])
    min_s = pwm.min(axis=0).sum()
    max_s = pwm.max(axis=0).sum()
    thr = min_s + 0.83 * (max_s - min_s)
    return pwm_ext, rc_ext, thr, pwm.shape[1]

def scan_hits(arr, pwm_ext, rc_ext, thr, L):
    # arr: (N, 500) int8 -> returns (N,) binary hit indicator AND total hit counts
    N, S = arr.shape
    M = S - L + 1
    sf = np.zeros((N, M), dtype=np.float32)
    sr = np.zeros((N, M), dtype=np.float32)
    for j in range(L):
        col = arr[:, j:j + M]
        sf += pwm_ext[col, j]
        sr += rc_ext[col, j]
    hits = (sf >= thr) | (sr >= thr)
    return hits.any(axis=1), hits.sum(axis=1)

up_arr = encode_seqs(sel[sel["group"] == "TRIPLE_UP"]["dna"].tolist())
dn_arr = encode_seqs(sel[sel["group"] == "TRIPLE_DN"]["dna"].tolist())
bg_arr = encode_seqs(sel[sel["group"] == "STATIC_BG"]["dna"].tolist())

# Build 200 sequence-specific mononucleotide-preserving conditional permutations of TRIPLE_UP (exact Vita 2026 null!)
N_PERM = 200
rng = np.random.default_rng(20261226)
perm_up = np.empty((N_PERM, up_arr.shape[0], 500), dtype=np.int8)
for b in range(N_PERM):
    for i in range(up_arr.shape[0]):
        perm_up[b, i] = rng.permutation(up_arr[i])
perm_dn = np.empty((N_PERM, dn_arr.shape[0], 500), dtype=np.int8)
for b in range(N_PERM):
    for i in range(dn_arr.shape[0]):
        perm_dn[b, i] = rng.permutation(dn_arr[i])

rows = []
for mid, label in JASPAR_PANEL:
    if mid not in pfms:
        continue
    pwm_e, rc_e, thr, L = build_pwm(pfms[mid]["pfm"])
    u_any, u_cnt = scan_hits(up_arr, pwm_e, rc_e, thr, L)
    d_any, d_cnt = scan_hits(dn_arr, pwm_e, rc_e, thr, L)
    b_any, b_cnt = scan_hits(bg_arr, pwm_e, rc_e, thr, L)

    # Vita 2026: exact sequence-specific mononucleotide-composition-matched permutation null (count of peaks with hit)
    pu_null = np.array([scan_hits(perm_up[b], pwm_e, rc_e, thr, L)[0].sum() for b in range(N_PERM)], dtype=np.float64)
    pd_null = np.array([scan_hits(perm_dn[b], pwm_e, rc_e, thr, L)[0].sum() for b in range(N_PERM)], dtype=np.float64)

    obs_u, exp_u = float(u_any.sum()), float(pu_null.mean())
    obs_d, exp_d = float(d_any.sum()), float(pd_null.mean())
    log2_up_vita = math.log2((obs_u + 0.5) / (exp_u + 0.5))
    log2_dn_vita = math.log2((obs_d + 0.5) / (exp_d + 0.5))
    p_vita_up = (1.0 + float((pu_null >= obs_u).sum())) / (N_PERM + 1.0)
    p_vita_dn = (1.0 + float((pd_null >= obs_d).sum())) / (N_PERM + 1.0)

    # Direct empirical accessibility-matched Fisher tests: UP vs STATIC_BG, UP vs DN, DN vs STATIC_BG
    nu, nd, nb = len(up_arr), len(dn_arr), len(bg_arr)
    or_ub, p_ub = stats.fisher_exact([[u_any.sum(), nu - u_any.sum()], [b_any.sum(), nb - b_any.sum()]])
    or_ud, p_ud = stats.fisher_exact([[u_any.sum(), nu - u_any.sum()], [d_any.sum(), nd - d_any.sum()]])
    or_db, p_db = stats.fisher_exact([[d_any.sum(), nd - d_any.sum()], [b_any.sum(), nb - b_any.sum()]])
    log2_up_vs_bg = math.log2(((u_any.sum() + 0.5) / (nu + 1.0)) / ((b_any.sum() + 0.5) / (nb + 1.0)))
    log2_up_vs_dn = math.log2(((u_any.sum() + 0.5) / (nu + 1.0)) / ((d_any.sum() + 0.5) / (nd + 1.0)))

    rows.append({
        "jaspar_id": mid, "tf": label, "up_pct": round(100 * u_any.mean(), 1),
        "bg_pct": round(100 * b_any.mean(), 1), "dn_pct": round(100 * d_any.mean(), 1),
        "log2_UP_vs_VitaNull": round(log2_up_vita, 3), "p_Vita_UP": round(p_vita_up, 4),
        "log2_UP_vs_BG": round(log2_up_vs_bg, 3), "OR_UP_vs_BG": round(or_ub, 2), "p_UP_vs_BG": p_ub,
        "log2_UP_vs_DN": round(log2_up_vs_dn, 3), "OR_UP_vs_DN": round(or_ud, 2), "p_UP_vs_DN": p_ud,
        "log2_DN_vs_VitaNull": round(log2_dn_vita, 3), "OR_DN_vs_BG": round(or_db, 2), "p_DN_vs_BG": p_db,
    })

res = pd.DataFrame(rows)
res["q_UP_vs_BG"] = multipletests(res["p_UP_vs_BG"], method="fdr_bh")[1]
res["q_UP_vs_DN"] = multipletests(res["p_UP_vs_DN"], method="fdr_bh")[1]
res["q_DN_vs_BG"] = multipletests(res["p_DN_vs_BG"], method="fdr_bh")[1]
res = res.sort_values("log2_UP_vs_DN", ascending=False)
res.to_csv(os.path.join(OUT_DIR, "dual_organ_enhancer_tf_motif_grammar_vita2026.csv"), index=False)

print("\n=== STAGE 4A: DUAL-ORGAN REAL snATAC SHARED ENHANCER TF MOTIF GRAMMAR (VITA 2026 + ACCESSIBILITY-MATCHED) ===")
cols_show = ["tf", "up_pct", "bg_pct", "dn_pct", "log2_UP_vs_VitaNull", "p_Vita_UP", "OR_UP_vs_BG", "q_UP_vs_BG", "OR_UP_vs_DN", "q_UP_vs_DN"]
print(res[cols_show].to_string(index=False))
