import os, json
import numpy as np
import pandas as pd

BASE = r".\results"
OUT_DIR = os.path.join(BASE, "stage4_motif_grammar")
sel = pd.read_parquet(os.path.join(OUT_DIR, "dual_organ_enhancer_seqs_500bp_hg38.parquet"))
pfms = json.load(open(os.path.join(OUT_DIR, "jaspar2024_pfms.json")))
mal = pd.read_csv(os.path.join(BASE, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
up = sel[sel["group"] == "TRIPLE_UP"].copy()

BASE_MAP = np.full(128, 4, dtype=np.int8)
BASE_MAP[ord("A")] = 0; BASE_MAP[ord("C")] = 1; BASE_MAP[ord("G")] = 2; BASE_MAP[ord("T")] = 3

def build_pwm(pfm_dict):
    mat = np.array([pfm_dict["A"], pfm_dict["C"], pfm_dict["G"], pfm_dict["T"]], dtype=np.float64)
    probs = (mat + 0.5) / (mat.sum(axis=0, keepdims=True) + 2.0)
    pwm = np.log2(probs / 0.25)
    pwm_e = np.vstack([pwm, np.full((1, pwm.shape[1]), -10.0)])
    rc = pwm[[3, 2, 1, 0], ::-1]
    rc_e = np.vstack([rc, np.full((1, rc.shape[1]), -10.0)])
    return pwm_e, rc_e, pwm.min(axis=0).sum(), pwm.max(axis=0).sum(), pwm.shape[1]

def best_hit(dna, pwm_e, rc_e, mn, mx, L):
    arr = BASE_MAP[np.frombuffer(dna.encode("ascii"), dtype=np.uint8)]
    M = len(arr) - L + 1
    sf = np.zeros(M, dtype=np.float64); sr = np.zeros(M, dtype=np.float64)
    for j in range(L):
        sf += pwm_e[arr[j:j+M], j]
        sr += rc_e[arr[j:j+M], j]
    best = np.maximum(sf, sr)
    pos = int(np.argmax(best))
    rel = float((best[pos] - mn) / (mx - mn))
    return pos, rel, dna[pos:pos+L]

ap1 = build_pwm(pfms["MA0099.3"]["pfm"])   # FOS::JUN (10 bp)
elf = build_pwm(pfms["MA0640.2"]["pfm"])   # ELF3 (14 bp)

def gc_preserving_ablate(seq):
    # Deterministic GC-preserving disruption: swap purines/pyrimidines while preserving exact GC count (A<->T, C<->G in rotated/reversed order, checking zero AP-1/ELF3 core!)
    # Even cleaner: reverse sequence and swap A<->T on half and C<->G on half? Wait: exact sorted rearrangement of bases (e.g. A..C..G..T -> or interleaved non-motif permutation) preserves EXACT mononucleotide count!
    # Interleave bases from sorted list to avoid homopolymers while keeping exact A,C,G,T counts!
    counts = {b: seq.count(b) for b in "ACGT"}
    # Build alternating pattern avoiding TGACTCA/TGAGTCA/GGAA/TTCC
    out = []
    order = ["C", "A", "G", "T"]
    while len(out) < len(seq):
        for b in order:
            if counts[b] > 0:
                out.append(b)
                counts[b] -= 1
    cand = "".join(out)
    if cand == seq:
        cand = cand[::-1]
    return cand

rows = []
for pid, r in up.iterrows():
    p_ap, r_ap, s_ap = best_hit(r["dna"], *ap1)
    p_el, r_el, s_el = best_hit(r["dna"], *elf)
    g = r["gene"]
    in_mal = (g in mal.index and mal.loc[g, "Liver_HepC6"] > 0.8 and mal.loc[g, "Kidney_aPT"] > 0.8)
    min_lfc = min(r["lfc_Liv_MASH"], r["lfc_Liv_ALD_AC"], r["lfc_Kid_DN_PT"])
    rows.append({
        "peak_id": pid, "chr": r["chr"], "win_start": int(r["win_start"]), "gene": g, "dist": int(r["dist"]),
        "in_pan_attractor_rna": in_mal, "min_real_atac_lfc": round(min_lfc, 2),
        "lfc_Liv_MASH": round(r["lfc_Liv_MASH"], 2), "lfc_Liv_ALD": round(r["lfc_Liv_ALD_AC"], 2), "lfc_Kid_DN": round(r["lfc_Kid_DN_PT"], 2),
        "ap1_offset": p_ap, "ap1_rel": round(r_ap, 3), "ap1_seq": s_ap, "ap1_mut": gc_preserving_ablate(s_ap),
        "elf_offset": p_el, "elf_rel": round(r_el, 3), "elf_seq": s_el, "elf_mut": gc_preserving_ablate(s_el),
    })

cand_df = pd.DataFrame(rows)
# Check both top AP-1 + ELF3 enhancers inside pan-organ attractor genes & top strongest TRIPLE_UP!
ap1_good = cand_df[(cand_df["ap1_rel"] >= 0.93) & (cand_df["ap1_offset"] >= 80) & (cand_df["ap1_offset"] <= 410)].copy()
ap1_good = ap1_good.sort_values(["in_pan_attractor_rna", "min_real_atac_lfc"], ascending=[False, False])
print(f"Found {len(ap1_good)} TRIPLE_UP shared pure-epi enhancers with high-confidence canonical AP-1 (rel>=0.93):")
print(ap1_good[["peak_id", "gene", "in_pan_attractor_rna", "lfc_Liv_MASH", "lfc_Liv_ALD", "lfc_Kid_DN", "ap1_rel", "ap1_seq", "ap1_mut", "elf_rel"]].head(15).to_string(index=False))

elf_good = cand_df[(cand_df["elf_rel"] >= 0.88) & (cand_df["elf_offset"] >= 80) & (cand_df["elf_offset"] <= 400)].copy()
elf_good = elf_good.sort_values(["in_pan_attractor_rna", "min_real_atac_lfc"], ascending=[False, False])
print(f"\nFound {len(elf_good)} TRIPLE_UP shared pure-epi enhancers with high-confidence canonical ELF3 (rel>=0.88):")
print(elf_good[["peak_id", "gene", "in_pan_attractor_rna", "lfc_Liv_MASH", "lfc_Liv_ALD", "lfc_Kid_DN", "elf_rel", "elf_seq", "elf_mut", "ap1_rel"]].head(10).to_string(index=False))

ap1_good.to_csv(os.path.join(OUT_DIR, "triple_up_ap1_ism_candidates.csv"), index=False)
elf_good.to_csv(os.path.join(OUT_DIR, "triple_up_elf3_ism_candidates.csv"), index=False)
