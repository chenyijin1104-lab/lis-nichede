"""Stage 14 Deep-Dive Part 1:
1. HDAC1-11, WDR5, ESCRT, XPO1, SRF, Proteasome across 6 human fibrosis organs + non-visceral controls
2. HDAC7 cis-regulatory architecture in real 3-organ human epithelial ATAC + ENCODE hg38 TF ChIP-seq
3. Wet-lab SWI/SNF CRISPR KO (GSE301318), Stiffness RNA/ATAC (GSE243763/243753), and A549 perturbations
4. Human clinical biopsy cohorts (Liver GSE135251 F0-F4, Lung GSE32537 IPF, Kidney GSE137570 CKD)
"""
import gzip
import os
import tarfile
import io
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
RES = os.path.join(WS, "results")
OUT = os.path.join(RES, "stage14_hdac7_wdr5_escrt_deepdive")
os.makedirs(OUT, exist_ok=True)

GENES_INTEREST = [
    # Full HDAC family (Class I, IIa, IIb, IV)
    "HDAC1", "HDAC2", "HDAC3", "HDAC8",
    "HDAC4", "HDAC5", "HDAC7", "HDAC9",
    "HDAC6", "HDAC10", "HDAC11",
    # Newly discovered genetic brakes & suppressors
    "WDR5", "CHMP6", "UBAP1", "VPS28", "TSG101", "CHMP3",
    "CCT2", "CCT6A", "CCT7", "ELOB", "YTHDC1", "PHB", "PHB2",
    "XPO1", "SRF", "SRP68", "PSMD14", "PSMC1", "PSMA4", "PSMB5",
    # Canonical hubs
    "FOSL1", "JUN", "ITGB6", "ITGAV", "LAMC2", "SOX4", "SMARCA4",
]

print("=== 1. HDAC1-11 & BRAKE/SUPPRESSOR EXPRESSION ACROSS 6 HUMAN FIBROSIS ORGANS ===", flush=True)
mal = pd.read_csv(os.path.join(RES, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
col = pd.read_csv(os.path.join(RES, "colon_ibd_gse214695", "colon_ibd_state_lfcs.csv"), index_col=0)
psc = pd.read_csv(os.path.join(RES, "liver_psc_pbc_gse247128", "liver_psc_pbc_lfcs.csv"), index_col=0)
gas = pd.read_csv(os.path.join(RES, "stage9c_gastric_and_swisnf", "gastric_gse134520_epi_lfcs.csv"), index_col=0)
skn = pd.read_csv(os.path.join(RES, "organ5_skin_gse325137", "skin_keloid_lfcs.csv"), index_col=0)
for df_tmp in [mal, col, psc, gas, skn]:
    df_tmp.index = df_tmp.index.astype(str).str.upper()
mal = mal[~mal.index.duplicated(keep="first")]
col = col[~col.index.duplicated(keep="first")]
psc = psc[~psc.index.duplicated(keep="first")]
gas = gas[~gas.index.duplicated(keep="first")]
skn = skn[~skn.index.duplicated(keep="first")]

comb = pd.DataFrame(index=GENES_INTEREST)
for c in ["Liver_HepC6", "Liver_ALD_AC", "Kidney_aPT", "Lung_TransAT2", "Lung_KRT17pos", "Heart_FailCM"]:
    if c in mal.columns:
        comb[c] = mal[c].reindex(GENES_INTEREST)
for c in col.columns:
    if any(k in c.lower() for k in ["inflam", "laminin", "lfc"]):
        comb[f"Colon_{c}"[:22]] = col[c].reindex(GENES_INTEREST)
for c in psc.columns:
    if "psc" in c.lower() or "pbc" in c.lower() or "lfc" in c.lower():
        comb[f"PSC_{c}"[:22]] = psc[c].reindex(GENES_INTEREST)
for c in gas.columns[:2]:
    comb[f"Gastric_{c}"[:22]] = gas[c].reindex(GENES_INTEREST)
for c in skn.columns[:2]:
    comb[f"Skin_{c}"[:22]] = skn[c].reindex(GENES_INTEREST)

comb.to_csv(os.path.join(OUT, "layer1_hdac_family_and_switches_6organs_lfc.csv"))
show_cols = [c for c in comb.columns if any(k in c for k in ["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos", "Colon_Inflam", "Colon_Laminin", "Heart_FailCM", "Gastric", "Skin"])][:9]
print("\nHDAC1-11 family across organs:")
print(comb.loc[["HDAC1", "HDAC2", "HDAC3", "HDAC8", "HDAC4", "HDAC5", "HDAC7", "HDAC9", "HDAC6", "HDAC10", "HDAC11"], show_cols].round(3).to_string())
print("\nBrakes & Suppressors across organs:")
print(comb.loc[["WDR5", "CHMP6", "UBAP1", "VPS28", "TSG101", "CCT2", "XPO1", "SRF", "PSMD14", "PSMB5"], show_cols].round(3).to_string())

print("\n=== 2. HDAC7 CIS-REGULATORY ARCHITECTURE IN 3-ORGAN HUMAN EPITHELIAL ATAC + ENCODE ChIP-seq ===", flush=True)
# Check three_organ_real_epi_atac_12k_hg38.csv and dual_organ_real_snatac_gene_enhancers.csv
for fn in [
    os.path.join(RES, "stage7c_organ3_colon_atac", "three_organ_real_epi_atac_12k_hg38.csv"),
    os.path.join(RES, "kidney_gse195460_snatac", "dual_organ_real_snatac_gene_enhancers.csv"),
    os.path.join(RES, "kidney_gse195460_snatac", "clean_dual_organ_pure_epi_enhancers_hg38.csv"),
]:
    if not os.path.exists(fn):
        continue
    df_a = pd.read_csv(fn)
    gcol = [c for c in df_a.columns if "gene" in c.lower()][0]
    sub = df_a[df_a[gcol].astype(str).str.upper().isin(["HDAC7", "HDAC1", "HDAC2", "HDAC3", "WDR5", "CHMP6", "XPO1"])]
    print(f"  [{os.path.basename(fn)}] total={len(df_a):,}, matched={len(sub)} | cols={list(df_a.columns)[:10]}")
    if len(sub):
        print(sub.head(15).to_string(index=False))

# Direct ENCODE 3 hg38 TF ChIP-seq peak scan across HDAC7 gene body & +/-50kb enhancer window (chr12:47,730,000-47,870,000, hg38; HDAC7 canonical TSS ~47,827,000-47,830,000 minus strand)
# Verify exact HDAC7 coordinates from three_organ_real_epi_atac_12k_hg38.csv first!
atac3 = pd.read_csv(os.path.join(RES, "stage7c_organ3_colon_atac", "three_organ_real_epi_atac_12k_hg38.csv"))
gcol = [c for c in atac3.columns if "gene" in c.lower()][0]
h7_rows = atac3[atac3[gcol].astype(str).str.upper() == "HDAC7"]
chip_bed = r"./data_raw\stage7_encode_chip\encRegTfbsClusteredWithCells.hg38.bed.gz"
if len(h7_rows) and os.path.exists(chip_bed):
    chr_c = [c for c in h7_rows.columns if "chr" in c.lower()][0]
    st_c = [c for c in h7_rows.columns if "start" in c.lower()][0]
    en_c = [c for c in h7_rows.columns if "end" in c.lower()][0]
    h7_chr = str(h7_rows[chr_c].iloc[0])
    h7_intervals = [(int(r[st_c]), int(r[en_c])) for _, r in h7_rows.iterrows()]
    min_s = min(a for a, _ in h7_intervals) - 500
    max_e = max(b for _, b in h7_intervals) + 500
    print(f"\n  Scanning ENCODE hg38 ChIP-seq on {h7_chr}:{min_s:,}-{max_e:,} across {len(h7_intervals)} HDAC7 real epithelial ATAC peaks...", flush=True)
    hits = []
    with gzip.open(chip_bed, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.startswith(h7_chr + "\t"):
                continue
            parts = line.rstrip("\n").split("\t")
            s, e = int(parts[1]), int(parts[2])
            if e < min_s or s > max_e:
                continue
            tf = parts[3]
            score = int(parts[4])
            cells = parts[5] if len(parts) > 5 else ""
            # Check overlap with any HDAC7 real epithelial ATAC peak
            ov_peaks = [k for k, (a, b) in enumerate(h7_intervals) if s < b and e > a]
            if ov_peaks:
                epi_cells = [c for c in cells.split(",") if any(k in c for k in ["A549", "HepG2", "Caco", "HCT116", "MCF-7", "PANC-1", "RWPE", "epithel", "colon", "lung", "liver", "kidney"])]
                hits.append({
                    "chr": h7_chr, "start": s, "end": e, "tf": tf, "score": score,
                    "n_ov_peaks": len(ov_peaks), "n_cells_total": len(cells.split(",")),
                    "n_epi_cells": len(epi_cells), "epi_cells": ",".join(epi_cells[:8]),
                })
    hdf = pd.DataFrame(hits)
    hdf.to_csv(os.path.join(OUT, "layer2_hdac7_open_enhancer_encode_chip_tfs.csv"), index=False)
    key_tfs = ["FOSL1", "FOSL2", "FOS", "JUN", "JUNB", "JUND", "ATF3", "TEAD4", "TEAD1", "YAP1", "SMARCA4", "EP300", "KLF5", "ELF3", "WDR5", "SRF", "RELA", "NR3C1", "HDAC1", "HDAC2", "HDAC6"]
    sub_tf = hdf[hdf["tf"].isin(key_tfs)].sort_values(["n_epi_cells", "score"], ascending=False)
    print(f"  Total ENCODE ChIP TF peak overlaps at HDAC7 open epithelial enhancers: {len(hdf)} ({hdf['tf'].nunique()} unique TFs)")
    print("  Key mechanistic TFs physically bound to HDAC7 open epithelial enhancers:")
    print(sub_tf[["tf", "start", "end", "score", "n_epi_cells", "epi_cells"]].drop_duplicates("tf").to_string(index=False))

print("\n=== 3. WET-LAB SWI/SNF KO (GSE301318) & STIFFNESS (GSE243763) ON HDAC1-11 & SWITCHES ===", flush=True)
swi_dir = r"./data_raw\nature_expansion_s7_10\crown_jewels"
swi_rows = []
for fn in ["GSE301318_SMARCA4_KO.csv.gz", "GSE301318_ARID1A_KO.csv.gz", "GSE301318_ARID2_SMARCD2_KO.csv.gz"]:
    fp = os.path.join(swi_dir, fn)
    if not os.path.exists(fp):
        continue
    d = pd.read_csv(fp)
    gcol = [c for c in d.columns if "gene" in c.lower() or "symbol" in c.lower() or "unnamed" in c.lower()][0]
    lfc_c = [c for c in d.columns if "log2" in c.lower() or "lfc" in c.lower()][0]
    padj_c = [c for c in d.columns if "padj" in c.lower() or "fdr" in c.lower() or "p_adj" in c.lower()][0]
    sub = d[d[gcol].astype(str).str.upper().isin(["HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC7", "HDAC9", "WDR5", "CHMP6", "UBAP1", "XPO1", "SRF", "FOSL1", "ITGB6", "ITGAV", "LAMC2"])]
    for _, r in sub.iterrows():
        swi_rows.append({"knockout": fn.replace("GSE301318_", "").replace(".csv.gz", ""), "gene": str(r[gcol]).upper(), "log2FC": float(r[lfc_c]), "padj": float(r[padj_c]) if pd.notna(r[padj_c]) else np.nan})
if swi_rows:
    sdf = pd.DataFrame(swi_rows)
    sdf.to_csv(os.path.join(OUT, "layer3_swisnf_ko_hdac_switches.csv"), index=False)
    print(sdf.pivot(index="gene", columns="knockout", values=["log2FC", "padj"]).round(4).to_string())

# Mechanical Stiffness RNA-seq (GSE243763_SuppTable2_RNA.csv.gz)
stiff_p = r"./data_raw\nature_expansion_s7_10\perturb\GSE243763_SuppTable2_RNA.csv.gz"
if os.path.exists(stiff_p):
    st = pd.read_csv(stiff_p)
    print("\n  [STIFFNESS RNA GSE243763] cols:", list(st.columns)[:12])
    gcol = [c for c in st.columns if "gene" in c.lower() or "symbol" in c.lower() or "name" in c.lower() or "unnamed" in c.lower()][0]
    sub_st = st[st[gcol].astype(str).str.upper().isin(["HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC7", "HDAC9", "WDR5", "CHMP6", "XPO1", "SRF", "FOSL1", "ITGB6", "ITGAV", "LAMC2"])]
    if len(sub_st):
        sub_st.to_csv(os.path.join(OUT, "layer3_stiffness_rna_hdac_switches.csv"), index=False)
        print(sub_st.iloc[:, :8].to_string(index=False))

print("\n=== 4. CLINICAL HUMAN FIBROSIS BIOPSY COHORTS: HDAC7 vs HDAC1/2/3 ===", flush=True)
# Check Liver GSE135251 (N=216 MASLD F0-F4 raw counts tar) & Lung GSE32537 (N=217 IPF vs Ctrl) & Kidney GSE137570 (N=41 CKD)
# First read Liver GSE135251 clinical metadata from stage6_clinical scores CSV!
liv_s = pd.read_csv(os.path.join(RES, "stage6_clinical", "liver_gse135251_n216_scores.csv"))
print("  Liver GSE135251 scores cols:", list(liv_s.columns)[:12])
kid_xl = r"./data_raw\stage6_clinical\GSE137570_counts.xlsx"
if os.path.exists(kid_xl):
    kc = pd.read_excel(kid_xl)
    gcol = kc.columns[0]
    k_meta = pd.read_csv(os.path.join(RES, "stage6_clinical", "kidney_gse137570_c1_n24_scores.csv"))
    print("  Kidney GSE137570 c1 cols:", list(k_meta.columns)[:10], "| counts cols:", list(kc.columns)[:6])
    # Compute library-normalized log1p(CPM) for HDAC1-11 in Kidney GSE137570
    num_cols = [c for c in kc.columns[1:] if np.issubdtype(kc[c].dtype, np.number)]
    libs = kc[num_cols].sum(axis=0).replace(0, np.nan)
    sub_k = kc[kc[gcol].astype(str).str.upper().isin(["HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC7", "HDAC9", "WDR5", "CHMP6", "XPO1", "SRF"])].copy()
    sub_k[gcol] = sub_k[gcol].astype(str).str.upper()
    sub_k = sub_k.set_index(gcol)[num_cols]
    sub_k_log = np.log1p(sub_k.div(libs, axis=1) * 1e6).T
    # Match against both c1 and c2 clinical fibrosis/eGFR metadata
    k_all = pd.concat([
        pd.read_csv(os.path.join(RES, "stage6_clinical", "kidney_gse137570_c1_n24_scores.csv")),
        pd.read_csv(os.path.join(RES, "stage6_clinical", "kidney_gse137570_c2_n17_scores.csv")),
    ], ignore_index=True)
    id_c = [c for c in k_all.columns if "sample" in c.lower() or "id" in c.lower() or "gsm" in c.lower() or "title" in c.lower()][0]
    fib_c = [c for c in k_all.columns if "fib" in c.lower() or "ifta" in c.lower() or "stage" in c.lower() or "egfr" in c.lower()]
    print(f"  Kidney metadata id_col={id_c}, clinical cols={fib_c}")
    # Try matching index
    matched = [s for s in sub_k_log.index if s in set(k_all[id_c].astype(str))]
    if not matched:
        for cc in k_all.columns:
            m2 = [s for s in sub_k_log.index if s in set(k_all[cc].astype(str))]
            if len(m2) >= 15:
                id_c = cc
                matched = m2
                break
    if len(matched) >= 15 and fib_c:
        km = k_all.set_index(id_c).loc[matched].join(sub_k_log.loc[matched])
        print(f"  Matched {len(km)} Kidney CKD biopsies! Correlating HDAC1-11 with {fib_c[0]}:")
        k_rows = []
        for g in ["HDAC7", "HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC9", "WDR5", "CHMP6", "XPO1", "SRF"]:
            if g in km.columns:
                ok = km[[g, fib_c[0]]].dropna()
                r, p = stats.spearmanr(ok[g], ok[fib_c[0]])
                k_rows.append({"cohort": "Kidney_GSE137570_CKD", "endpoint": fib_c[0], "gene": g, "n": len(ok), "spearman_rho": r, "p": p})
        kdf = pd.DataFrame(k_rows)
        kdf.to_csv(os.path.join(OUT, "layer4_kidney_ckd_hdac_clinical.csv"), index=False)
        print(kdf.to_string(index=False))

print("\nPart 1 complete!", flush=True)
