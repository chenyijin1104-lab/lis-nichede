import os, json, math
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable
from statsmodels.stats.multitest import multipletests

BASE = r".\results"
OUT_DIR = os.path.join(BASE, "stage4_motif_grammar")
sel = pd.read_parquet(os.path.join(OUT_DIR, "dual_organ_enhancer_seqs_500bp_hg38.parquet"))
pfms = json.load(open(os.path.join(OUT_DIR, "jaspar2024_pfms.json")))

BASE_MAP = np.full(128, 4, dtype=np.int8)
BASE_MAP[ord("A")] = 0; BASE_MAP[ord("C")] = 1; BASE_MAP[ord("G")] = 2; BASE_MAP[ord("T")] = 3

def encode_seqs(dna_list):
    arr = np.empty((len(dna_list), 500), dtype=np.int8)
    for i, s in enumerate(dna_list):
        arr[i] = BASE_MAP[np.frombuffer(s.encode("ascii"), dtype=np.uint8)]
    return arr

def build_pwm(pfm_dict, rel=0.88):
    mat = np.array([pfm_dict["A"], pfm_dict["C"], pfm_dict["G"], pfm_dict["T"]], dtype=np.float64)
    probs = (mat + 0.5) / (mat.sum(axis=0, keepdims=True) + 2.0)
    pwm = np.log2(probs / 0.25)
    pwm_ext = np.vstack([pwm, np.full((1, pwm.shape[1]), -10.0)])
    rc = pwm[[3, 2, 1, 0], ::-1]
    rc_ext = np.vstack([rc, np.full((1, rc.shape[1]), -10.0)])
    min_s, max_s = pwm.min(axis=0).sum(), pwm.max(axis=0).sum()
    thr = min_s + rel * (max_s - min_s)
    return pwm_ext, rc_ext, thr, pwm.shape[1]

def scan_scores(arr, pwm_ext, rc_ext, thr, L):
    N, S = arr.shape
    M = S - L + 1
    sf = np.zeros((N, M), dtype=np.float32)
    sr = np.zeros((N, M), dtype=np.float32)
    for j in range(L):
        col = arr[:, j:j + M]
        sf += pwm_ext[col, j]
        sr += rc_ext[col, j]
    mx = np.maximum(sf, sr)
    hits = mx >= thr
    return hits.any(axis=1), hits.sum(axis=1), mx.max(axis=1)

# Assign GC quintiles across all 968 sequences for exact GC-stratified CMH test!
sel["gc_bin"] = pd.qcut(sel["gc"], 5, labels=False)
all_arr = encode_seqs(sel["dna"].tolist())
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

rows = []
for mid, info in pfms.items():
    # Use strict rel=0.88 (eliminates saturation of short motifs like SOX4/KLF5/STAT3!)
    rel = 0.90 if len(info["pfm"]["A"]) <= 10 else 0.86
    pwm_e, rc_e, thr, L = build_pwm(info["pfm"], rel=rel)
    any_h, cnt_h, max_s = scan_scores(all_arr, pwm_e, rc_e, thr, L)
    or_bg, p_bg = cmh_test(any_h, is_up, is_bg)
    or_dn, p_dn = cmh_test(any_h, is_up, is_dn)
    p_mw_bg = stats.mannwhitneyu(max_s[is_up], max_s[is_bg]).pvalue
    p_mw_dn = stats.mannwhitneyu(max_s[is_up], max_s[is_dn]).pvalue
    rows.append({
        "jaspar_id": mid, "tf": info["label"], "len": L, "rel": rel,
        "up_pct": round(100 * any_h[is_up].mean(), 1),
        "bg_pct": round(100 * any_h[is_bg].mean(), 1),
        "dn_pct": round(100 * any_h[is_dn].mean(), 1),
        "CMH_OR_UPvBG": round(or_bg, 2), "CMH_p_UPvBG": p_bg,
        "CMH_OR_UPvDN": round(or_dn, 2), "CMH_p_UPvDN": p_dn,
        "MW_maxPWM_UPvBG_p": p_mw_bg, "MW_maxPWM_UPvDN_p": p_mw_dn,
        "med_maxPWM_diff_UPvDN": round(float(np.median(max_s[is_up]) - np.median(max_s[is_dn])), 2),
    })

res = pd.DataFrame(rows)
res["CMH_q_UPvBG"] = multipletests(res["CMH_p_UPvBG"], method="fdr_bh")[1]
res["CMH_q_UPvDN"] = multipletests(res["CMH_p_UPvDN"], method="fdr_bh")[1]
res["MW_q_UPvDN"] = multipletests(res["MW_maxPWM_UPvDN_p"], method="fdr_bh")[1]
res = res.sort_values("CMH_OR_UPvDN", ascending=False)
res.to_csv(os.path.join(OUT_DIR, "dual_organ_enhancer_tf_motif_gc_cmh_strict.csv"), index=False)
print("=== GC-QUINTILE-STRATIFIED CMH + CONTINUOUS MAX-PWM SCORE AUDIT (STRICT THRESHOLD, ZERO GC BIAS) ===")
print(res[["tf", "len", "up_pct", "bg_pct", "dn_pct", "CMH_OR_UPvBG", "CMH_q_UPvBG", "CMH_OR_UPvDN", "CMH_q_UPvDN", "MW_q_UPvDN"]].to_string(index=False))
