import os
import pathlib
import time
import anndata as ad
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from scipy import stats
from alphagenome.data import genome
from alphagenome.models.v2 import dna_client, gene_counts_condition

BASE = r".\results"
RES_LIV = r"./archive_output"
AG2_LIV = os.path.join(RES_LIV, "ag2_states")
AG2_KID = os.path.join(BASE, "ag2_kidney")
OUT_DIR = os.path.join(BASE, "stage4_motif_grammar")
OUT_CSV = os.path.join(OUT_DIR, "ag2_counterfactual_motif_ablation_ism.csv")

kid_hpt = ad.read_h5ad(os.path.join(AG2_KID, "Kidney_Healthy_PT.h5ad"))
kid_apt = ad.read_h5ad(os.path.join(AG2_KID, "Kidney_Adaptive_aPT.h5ad"))
liv_norm = ad.read_h5ad(os.path.join(AG2_LIV, "NORMAL_CoreHep.h5ad"))
liv_c6 = ad.read_h5ad(os.path.join(AG2_LIV, "NASH_HepC6.h5ad"))
for a in (kid_hpt, kid_apt, liv_norm, liv_c6):
    a.var_names = [gene_counts_condition.clean_gene_id(str(g)) for g in a.var_names]

load_dotenv(pathlib.Path.home() / ".env")
key = os.environ.get("ALPHAGENOME_API_KEY") or os.environ.get("ALPHA_GENOME_API_KEY")
client = dna_client.create(api_key=key, timeout=60.0)

sel_seq = pd.read_parquet(os.path.join(OUT_DIR, "dual_organ_enhancer_seqs_500bp_hg38.parquet"))
ap1_cand = pd.read_csv(os.path.join(OUT_DIR, "triple_up_ap1_ism_candidates.csv"))
elf_cand = pd.read_csv(os.path.join(OUT_DIR, "triple_up_elf3_ism_candidates.csv"))

def gc_ablate(seq):
    counts = {b: seq.count(b) for b in "ACGT"}
    out = []
    for _ in range(len(seq)):
        for b in ("C", "A", "G", "T"):
            if counts[b] > 0:
                out.append(b)
                counts[b] -= 1
                if len(out) == len(seq):
                    break
        if len(out) == len(seq):
            break
    c = "".join(out)
    return c[::-1] if c == seq else c

# Build 10 AP-1 ablation targets + 6 ELF3 ablation targets (including composite ME3 & ETS2!)
targets = []
ap1_picks = ["ITGAV", "ITGB6", "ME3", "DAPK2", "SLC37A1", "TNFRSF11B", "CSGALNACT1", "SULF2", "CDKN1C", "NRF1"]
for g in ap1_picks:
    sub = ap1_cand[ap1_cand["gene"] == g]
    if sub.empty: continue
    r = sub.iloc[0]
    dna = sel_seq.loc[r["peak_id"], "dna"]
    off = int(r["ap1_offset"])
    flank_off = off + 65 if off + 65 + 10 < 480 else off - 65
    flank_ref = dna[flank_off:flank_off + 10]
    targets.append({
        "motif_family": "AP1_FOS_JUN", "peak_id": r["peak_id"], "gene": g, "chr": r["chr"],
        "win_start": int(r["win_start"]), "offset": off, "ref": r["ap1_seq"], "alt": r["ap1_mut"],
        "flank_offset": flank_off, "flank_ref": flank_ref, "flank_alt": gc_ablate(flank_ref),
    })

elf_picks = ["ME3", "ETS2", "STK32A", "IGFBPL1", "TNFSF15", "CDH1"]
for g in elf_picks:
    sub = elf_cand[elf_cand["gene"] == g]
    if sub.empty:
        sub = ap1_cand[ap1_cand["gene"] == g]
    if sub.empty: continue
    r = sub.iloc[0]
    dna = sel_seq.loc[r["peak_id"], "dna"]
    off = int(r["elf_offset"])
    L = len(r["elf_seq"])
    flank_off = off + 65 if off + 65 + L < 480 else off - 65
    flank_ref = dna[flank_off:flank_off + L]
    targets.append({
        "motif_family": "ELF3_ETS", "peak_id": r["peak_id"], "gene": g, "chr": r["chr"],
        "win_start": int(r["win_start"]), "offset": off, "ref": r["elf_seq"], "alt": r["elf_mut"],
        "flank_offset": flank_off, "flank_ref": flank_ref, "flank_alt": gc_ablate(flank_ref),
    })

def run_variant_delta(chrom, pos_1based, ref_s, alt_s, peak_center, s_ad, sname):
    global client
    iv = genome.Interval(chromosome=chrom, start=max(0, peak_center - 1), end=peak_center + 1).resize(dna_client.SEQUENCE_LENGTH_100KB)
    var = genome.Variant(chromosome=chrom, position=int(pos_1based), reference_bases=ref_s, alternate_bases=alt_s)
    for att in range(5):
        try:
            out = client.predict_variant(
                interval=iv, variant=var,
                requested_outputs=[dna_client.OutputType.SC_ATAC],
                cell_conditioning=s_ad, cell_condition_name=sname,
            )
            r_arr = np.asarray(out.reference.sc_atac.values, dtype=np.float64)
            a_arr = np.asarray(out.alternate.sc_atac.values, dtype=np.float64)
            if r_arr.ndim == 2: r_arr = r_arr[:, 0]
            if a_arr.ndim == 2: a_arr = a_arr[:, 0]
            res_bp = max(1, int(round(iv.width / len(r_arr))))
            c_idx = int((peak_center - iv.start) // res_bp)
            hw = max(1, int(250 // res_bp))
            ref_m = float(r_arr[c_idx - hw : c_idx + hw].mean())
            alt_m = float(a_arr[c_idx - hw : c_idx + hw].mean())
            return ref_m, alt_m, float(np.log2((alt_m + 1e-4) / (ref_m + 1e-4)))
        except Exception as e:
            time.sleep(3 * (att + 1))
            client = dna_client.create(api_key=key, timeout=60.0)
            if att == 4:
                raise e

existing = pd.read_csv(OUT_CSV) if os.path.exists(OUT_CSV) else pd.DataFrame()
done_keys = set(zip(existing["motif_family"], existing["peak_id"])) if not existing.empty else set()
rows = existing.to_dict("records") if not existing.empty else []

for t in targets:
    if (t["motif_family"], t["peak_id"]) in done_keys:
        continue
    center = t["win_start"] + 250
    pos_m = t["win_start"] + t["offset"] + 1
    pos_f = t["win_start"] + t["flank_offset"] + 1
    rec = dict(t)
    for sname, s_ad in [("Liv_C6", liv_c6), ("Kid_aPT", kid_apt), ("Liv_Norm", liv_norm), ("Kid_HPT", kid_hpt)]:
        rm, am, dm = run_variant_delta(t["chr"], pos_m, t["ref"], t["alt"], center, s_ad, sname)
        rf, af, df_ = run_variant_delta(t["chr"], pos_f, t["flank_ref"], t["flank_alt"], center, s_ad, sname)
        rec[f"{sname}_ref_atac"] = round(rm, 4)
        rec[f"{sname}_motif_lfc"] = round(dm, 4)
        rec[f"{sname}_flank_lfc"] = round(df_, 4)
    rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"  [{t['motif_family']:11s}] {t['gene']:10s} | LivC6: motif={rec['Liv_C6_motif_lfc']:+.3f} vs flank={rec['Liv_C6_flank_lfc']:+.3f} | Kid_aPT: motif={rec['Kid_aPT_motif_lfc']:+.3f} vs flank={rec['Kid_aPT_flank_lfc']:+.3f} | LivNorm={rec['Liv_Norm_motif_lfc']:+.3f} KidHPT={rec['Kid_HPT_motif_lfc']:+.3f}", flush=True)

res = pd.DataFrame(rows)
print("\n=== STAGE 4C COUNTERFACTUAL MOTIF ABLATION SUMMARY ===")
for fam, sub in res.groupby("motif_family"):
    p_liv = stats.wilcoxon(sub["Liv_C6_motif_lfc"], sub["Liv_C6_flank_lfc"], alternative="less").pvalue if len(sub) >= 5 else np.nan
    p_kid = stats.wilcoxon(sub["Kid_aPT_motif_lfc"], sub["Kid_aPT_flank_lfc"], alternative="less").pvalue if len(sub) >= 5 else np.nan
    print(f"  {fam:12s} (n={len(sub):2d}) | Liv_C6 med motif={sub['Liv_C6_motif_lfc'].median():+.3f} vs flank={sub['Liv_C6_flank_lfc'].median():+.3f} (Wilcox p={p_liv:.4f}) | Kid_aPT med motif={sub['Kid_aPT_motif_lfc'].median():+.3f} vs flank={sub['Kid_aPT_flank_lfc'].median():+.3f} (Wilcox p={p_kid:.4f})")
