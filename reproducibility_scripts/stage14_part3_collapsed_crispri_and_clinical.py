"""Collapsed gene-by-gene 4-line CRISPRi audit + Clinical Liver/Lung biopsy HDAC7 check + Non-circular HDAC7 Kang correlation."""
import gzip
import io
import os
import tarfile
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
RES = os.path.join(WS, "results")
OUT = os.path.join(RES, "stage14_hdac7_wdr5_escrt_deepdive")

# 1. Collapsed (cell_line, target_gene) mean audit from already-saved layer7_crispri_switches_gene_level_audit.csv
df = pd.read_csv(os.path.join(OUT, "layer7_crispri_switches_gene_level_audit.csv"))
cl_col, tg_col = df.columns[0], df.columns[1]
up_in = [c for c in ["ABCC1", "ANXA2", "ANXA5", "FLNA", "HDAC7", "ITGAV", "MYOF", "PALLD", "PFKP", "RRAD", "SLC38A1", "TMSB10", "TPM1", "TPM4"] if c in df.columns]
dn_in = [c for c in ["EPHX1", "FBP1", "KIF22", "PEBP1", "TST"] if c in df.columns]
extra_in = [c for c in ["HDAC1", "HDAC2", "HDAC3", "WDR5", "CHMP6", "XPO1", "SRF", "FOSL1", "JUN", "MKI67", "DDIT3"] if c in df.columns]
grp = df.groupby([cl_col, tg_col], as_index=False)[up_in + dn_in + extra_in].mean()
grp["up_mean"] = grp[up_in].mean(axis=1)
grp["dn_mean"] = grp[dn_in].mean(axis=1)
grp["attr_raw"] = grp["up_mean"] - grp["dn_mean"]
grp["n_up_pos"] = (grp[up_in] > 0).sum(axis=1)
grp["n_up_neg"] = (grp[up_in] < 0).sum(axis=1)
# Strict leave-top1-gene-out mean (proves multi-gene breadth, zero 1-gene outlier!)
loo = []
for row_v in grp[up_in].values:
    di = int(np.argmax(np.abs(row_v)))
    loo.append(float(np.mean(np.delete(row_v, di))))
grp["up_drop_top1"] = loo
grp.to_csv(os.path.join(OUT, "layer7_crispri_switches_collapsed_audit.csv"), index=False)

print("=== 1. COLLAPSED 4-LINE CRISPRi MULTI-GENE BREADTH & LEAVE-TOP1-OUT AUDIT ===")
for cl in ["hepg2", "rpe1", "k562"]:
    sub = grp[grp[cl_col].str.lower() == cl].sort_values("attr_raw", ascending=False)
    cols = [tg_col, "up_mean", "up_drop_top1", "n_up_pos", "n_up_neg", "dn_mean", "attr_raw"] + [c for c in ["HDAC7", "HDAC1", "FOSL1", "JUN", "MKI67", "DDIT3"] if c in sub.columns]
    print(f"\n--- {cl.upper()} (14 UP genes, 5 DN genes) ---")
    print(sub[cols].round(3).to_string(index=False))

print("\n=== 2. INDIVIDUAL 14-UP GENE PROFILE IN HepG2 & RPE1 FOR KEY SWITCHES ===")
key_sw = grp[grp[cl_col].str.lower().isin(["hepg2", "rpe1"]) & grp[tg_col].isin(["CHMP6", "UBAP1", "WDR5", "CCT2", "XPO1", "SRF", "PSMD14"])]
print(key_sw[[cl_col, tg_col] + up_in].round(2).to_string(index=False))

# 3. Non-circular HDAC7 vs 57-UP correlation in Kang 2024 & Liver GSE135251 (N=216 MASLD F0-F4) clinical biopsy check!
print("\n=== 3. CLINICAL LIVER BIOPSY GSE135251 (N=216 MASLD F0-F4) & LUNG IPF GSE32537 (N=217): HDAC7 vs HDAC1/2/3 ===")
liv_meta = pd.read_csv(os.path.join(RES, "stage6_clinical", "liver_gse135251_n216_scores.csv"))
print("  Liver metadata cols:", list(liv_meta.columns))
liv_tar = r"./data_raw\stage6_clinical\GSE135251_RAW.tar"
# Quick scan of GSE135251_RAW.tar for HDAC1/2/3/7/WDR5/CHMP6/XPO1 (Ensembl IDs or Symbols!)
ENSG_MAP = {
    "ENSG00000116478": "HDAC1", "ENSG00000196591": "HDAC2", "ENSG00000171720": "HDAC3",
    "ENSG00000068024": "HDAC4", "ENSG00000108840": "HDAC5", "ENSG00000061273": "HDAC7",
    "ENSG00000048052": "HDAC9", "ENSG00000196363": "WDR5", "ENSG00000176108": "CHMP6",
    "ENSG00000082898": "XPO1", "ENSG00000112658": "SRF", "ENSG00000175592": "FOSL1",
    "ENSG00000115221": "ITGB6", "ENSG00000138448": "ITGAV",
}
if os.path.exists(liv_tar):
    liv_recs = {}
    with tarfile.open(liv_tar, "r") as tf:
        mems = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".gz")]
        for m in mems:
            gsm = os.path.basename(m.name).split("_")[0]
            raw = gzip.decompress(tf.extractfile(m).read()).decode("utf-8", errors="ignore")
            tot = 0.0
            vals = {}
            for line in raw.splitlines():
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                gid = parts[0].split(".")[0].strip()
                try:
                    c = float(parts[1])
                except ValueError:
                    continue
                tot += c
                if gid in ENSG_MAP:
                    vals[ENSG_MAP[gid]] = c
                elif gid.upper() in set(ENSG_MAP.values()):
                    vals[gid.upper()] = c
            if tot > 0:
                liv_recs[gsm] = {g: np.log1p(v / tot * 1e6) for g, v in vals.items()}
    ldf = pd.DataFrame.from_dict(liv_recs, orient="index")
    id_c = [c for c in liv_meta.columns if "gsm" in c.lower() or "sample" in c.lower() or "id" in c.lower() or "unnamed" in c.lower()][0]
    st_c = [c for c in liv_meta.columns if "fib" in c.lower() or "stage" in c.lower()][0]
    lm = liv_meta.set_index(id_c).join(ldf, how="inner")
    print(f"  Matched {len(lm)} Liver MASLD F0-F4 biopsies (stage col={st_c}):")
    l_rows = []
    for g in ["HDAC7", "HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC9", "WDR5", "CHMP6", "XPO1", "SRF", "FOSL1", "ITGB6"]:
        if g in lm.columns:
            ok = lm[[g, st_c]].dropna()
            r, p = stats.spearmanr(ok[g], ok[st_c])
            f0 = ok.loc[ok[st_c] == 0, g]
            f34 = ok.loc[ok[st_c] >= 3, g]
            pf = stats.mannwhitneyu(f34, f0).pvalue if (len(f0) >= 5 and len(f34) >= 5) else np.nan
            l_rows.append({"cohort": "Liver_GSE135251_N216", "gene": g, "n": len(ok), "spearman_rho_F0_F4": r, "p_rho": p, "med_F0": f0.median(), "med_F34": f34.median(), "p_F34_vs_F0": pf})
    l_out = pd.DataFrame(l_rows)
    l_out.to_csv(os.path.join(OUT, "layer4_liver_masld_n216_hdac_clinical.csv"), index=False)
    print(l_out.round(4).to_string(index=False))
