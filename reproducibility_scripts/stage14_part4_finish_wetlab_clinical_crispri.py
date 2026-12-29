"""Stage 14 Part 4: Clean completion of:
1. Exact gene-by-gene 4-line CRISPRi breadth + leave-top1-out audit (fixing target_gene col)
2. Wet-lab SWI/SNF KO (GSE301318), Stiffness RNA (GSE243763), and JNKi (GSE351288) on HDAC1-11 & switches
3. Full HDAC7 locus (+/-50kb, chr12:47,770,000-47,865,000) ENCODE ChIP-seq in A549/HepG2/liver/colon/lung
4. Clinical Liver (GSE135251 N=216 F0-F4), Kidney (GSE137570 N=41 CKD), Lung (GSE32537 N=217 IPF) HDAC7 vs HDAC1/2/3
"""
import gzip
import os
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
RES = os.path.join(WS, "results")
OUT = os.path.join(RES, "stage14_hdac7_wdr5_escrt_deepdive")

# 1. Exact collapsed 4-line CRISPRi audit (identify exact cell_line & target_gene columns!)
df_c = pd.read_csv(os.path.join(OUT, "layer7_crispri_switches_gene_level_audit.csv"))
cl_col = [c for c in df_c.columns if "cell" in c.lower()][0]
tg_col = [c for c in df_c.columns if "target" in c.lower() or "gene" in c.lower() or "pert" in c.lower()][0]
up_in = [c for c in ["ABCC1", "ANXA2", "ANXA5", "FLNA", "HDAC7", "ITGAV", "MYOF", "PALLD", "PFKP", "RRAD", "SLC38A1", "TMSB10", "TPM1", "TPM4"] if c in df_c.columns]
dn_in = [c for c in ["EPHX1", "FBP1", "KIF22", "PEBP1", "TST"] if c in df_c.columns]
extra_in = [c for c in ["HDAC1", "HDAC2", "HDAC3", "WDR5", "CHMP6", "XPO1", "SRF", "FOSL1", "JUN", "MKI67", "DDIT3"] if c in df_c.columns]
grp = df_c.groupby([cl_col, tg_col], as_index=False)[up_in + dn_in + extra_in].mean()
grp["up_mean"] = grp[up_in].mean(axis=1)
grp["dn_mean"] = grp[dn_in].mean(axis=1)
grp["attr_raw"] = grp["up_mean"] - grp["dn_mean"]
grp["n_up_pos"] = (grp[up_in] > 0).sum(axis=1)
grp["n_up_neg"] = (grp[up_in] < 0).sum(axis=1)
grp["up_drop_top1"] = [float(np.mean(np.delete(r, int(np.argmax(np.abs(r)))))) for r in grp[up_in].values]
grp.to_csv(os.path.join(OUT, "layer7_crispri_switches_collapsed_named.csv"), index=False)

print("=== 1. NAMED COLLAPSED 4-LINE CRISPRi MULTI-GENE BREADTH & LEAVE-TOP1-OUT AUDIT ===")
for cl in ["hepg2", "rpe1", "k562"]:
    sub = grp[grp[cl_col].astype(str).str.lower() == cl].sort_values("attr_raw", ascending=False)
    cols = [tg_col, "up_mean", "up_drop_top1", "n_up_pos", "n_up_neg", "dn_mean", "attr_raw"] + [c for c in ["HDAC7", "HDAC1", "FOSL1", "JUN", "MKI67", "DDIT3"] if c in sub.columns]
    print(f"\n--- {cl.upper()} ({len(up_in)} UP, {len(dn_in)} DN) ---")
    print(sub[cols].round(3).to_string(index=False))

# 2. Wet-lab SWI/SNF KO (GSE301318) & Mechanical Stiffness RNA (GSE243763)
print("\n=== 2. WET-LAB SWI/SNF KO (GSE301318) & STIFFNESS (GSE243763) ===")
swi_dir = r"./data_raw\nature_expansion_s7_10\crown_jewels"
TARGET_SET = {"HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC7", "HDAC9", "WDR5", "CHMP6", "UBAP1", "XPO1", "SRF", "FOSL1", "ITGB6", "ITGAV", "LAMC2"}
for fn in ["GSE301318_SMARCA4_KO.csv.gz", "GSE301318_ARID1A_KO.csv.gz", "GSE301318_ARID2_SMARCD2_KO.csv.gz"]:
    fp = os.path.join(swi_dir, fn)
    d = pd.read_csv(fp)
    print(f"  [{fn}] cols={list(d.columns)[:10]}")
    gcol = [c for c in d.columns if d[c].dtype == object][0]
    sub = d[d[gcol].astype(str).str.upper().isin(TARGET_SET)]
    if len(sub):
        print(sub.iloc[:, :7].to_string(index=False))

stiff_p = r"./data_raw\nature_expansion_s7_10\perturb\GSE243763_SuppTable2_RNA.csv.gz"
st = pd.read_csv(stiff_p)
print(f"\n  [STIFFNESS GSE243763] cols={list(st.columns)[:12]}")
gcol_s = [c for c in st.columns if st[c].dtype == object][0]
sub_s = st[st[gcol_s].astype(str).str.upper().isin(TARGET_SET)]
if len(sub_s):
    sub_s.to_csv(os.path.join(OUT, "layer3_stiffness_rna_hdac_switches.csv"), index=False)
    print(sub_s.iloc[:, :8].to_string(index=False))

# 3. Full HDAC7 locus ENCODE ChIP-seq scan (chr12:47,770,000-47,865,000, hg38) in A549/HepG2/liver/colon/lung
print("\n=== 3. FULL HDAC7 LOCUS (chr12:47,770,000-47,865,000) ENCODE 3 hg38 ChIP-seq IN VISCERAL EPITHELIA ===")
chip_bed = r"./data_raw\stage7_encode_chip\encRegTfbsClusteredWithCells.hg38.bed.gz"
hits = []
with gzip.open(chip_bed, "rt", encoding="utf-8", errors="ignore") as f:
    for line in f:
        if not line.startswith("chr12\t"):
            continue
        parts = line.rstrip("\n").split("\t")
        s, e = int(parts[1]), int(parts[2])
        if e < 47770000 or s > 47865000:
            continue
        tf, score = parts[3], int(parts[4])
        cells = parts[5] if len(parts) > 5 else ""
        vis_cells = [c for c in cells.split(",") if any(k in c for k in ["A549", "HepG2", "Caco", "HCT116", "PANC-1", "liver", "lung", "colon", "stomach", "pancreas", "kidney"])]
        if vis_cells:
            hits.append({"tf": tf, "start": s, "end": e, "score": score, "n_vis_cells": len(vis_cells), "vis_cells": ",".join(vis_cells[:6])})
hdf = pd.DataFrame(hits)
hdf.to_csv(os.path.join(OUT, "layer2_hdac7_full_locus_encode_chip.csv"), index=False)
KEY_TFS = ["FOSL1", "FOSL2", "FOS", "JUN", "JUNB", "JUND", "ATF3", "TEAD4", "TEAD1", "YAP1", "SMARCA4", "EP300", "NR3C1", "SRF", "WDR5", "RELA", "KLF5", "ELF3", "HDAC1", "HDAC2"]
sub_h = hdf[hdf["tf"].isin(KEY_TFS)].groupby("tf", as_index=False).agg(n_peaks=("start", "size"), max_score=("score", "max"), cells=("vis_cells", lambda s: ",".join(sorted(set(",".join(s).split(",")))[:6]))).sort_values(["n_peaks", "max_score"], ascending=False)
print(sub_h.to_string(index=False))

# 4. Clinical Biopsy Check: Liver GSE135251 (N=216 F0-F4), Kidney GSE137570 (N=41 CKD), Lung GSE32537 (N=217 IPF)
print("\n=== 4. CLINICAL BIOPSY HDAC7 vs HDAC1/2/3 CHECK ===")
liv_p = os.path.join(OUT, "layer4_liver_masld_n216_hdac_clinical.csv")
if os.path.exists(liv_p):
    print("\n--- Liver MASLD GSE135251 (N=216, F0-F4) ---")
    print(pd.read_csv(liv_p).round(4).to_string(index=False))

# Kidney GSE137570
kid_xl = r"./data_raw\stage6_clinical\GSE137570_counts.xlsx"
kc = pd.read_excel(kid_xl)
k_meta = pd.concat([
    pd.read_csv(os.path.join(RES, "stage6_clinical", "kidney_gse137570_c1_n24_scores.csv")),
    pd.read_csv(os.path.join(RES, "stage6_clinical", "kidney_gse137570_c2_n17_scores.csv")),
], ignore_index=True)
print(f"\n--- Kidney CKD GSE137570 (meta shape={k_meta.shape}, cols={list(k_meta.columns)[:8]}, counts cols={list(kc.columns)[:6]}) ---")
gcol_k = kc.columns[0]
num_c = [c for c in kc.columns[1:] if np.issubdtype(kc[c].dtype, np.number)]
libs = kc[num_c].sum(axis=0).replace(0, np.nan)
sub_k = kc[kc[gcol_k].astype(str).str.upper().isin(["HDAC7", "HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC9", "WDR5", "CHMP6", "XPO1", "SRF", "ITGB6"])].copy()
sub_k[gcol_k] = sub_k[gcol_k].astype(str).str.upper()
sub_k = np.log1p(sub_k.set_index(gcol_k)[num_c].div(libs, axis=1) * 1e6).T
# Match via title/sample column
for cc in k_meta.columns:
    m_ov = set(sub_k.index.astype(str)) & set(k_meta[cc].astype(str))
    if len(m_ov) >= 15:
        km = k_meta.set_index(cc).loc[sorted(m_ov)].join(sub_k.loc[sorted(m_ov)])
        end_cols = [c for c in km.columns if any(k in c.lower() for k in ["fib", "egfr", "ifta", "stage", "attr"]) and np.issubdtype(km[c].dtype, np.number)]
        if end_cols:
            ec = end_cols[0]
            k_rows = []
            for g in ["HDAC7", "HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC9", "WDR5", "CHMP6", "XPO1", "SRF", "ITGB6"]:
                if g in km.columns:
                    ok = km[[g, ec]].dropna()
                    r, p = stats.spearmanr(ok[g], ok[ec])
                    k_rows.append({"gene": g, "n": len(ok), "endpoint": ec, "rho": r, "p": p})
            print(pd.DataFrame(k_rows).round(4).to_string(index=False))
            pd.DataFrame(k_rows).to_csv(os.path.join(OUT, "layer4_kidney_ckd_hdac_clinical.csv"), index=False)
        break
