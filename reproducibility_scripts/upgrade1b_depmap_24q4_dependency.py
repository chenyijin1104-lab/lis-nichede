import os, json, urllib.request
import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = r"./data_raw\stage16_depmap_24q4"
WS = r"."
OUT_DIR = os.path.join(WS, "results", "stage16_upgrades", "depmap_24q4")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

ARTICLE_ID = "27993248"  # DepMap 24Q4 Public (DOI: 10.25452/figshare.plus.27993248)
TARGETS = {
    "Model.csv",
    "CRISPRGeneEffect.csv",
    "OmicsExpressionProteinCodingGenesTPMLogp1.csv",
}

req = urllib.request.Request(f"https://api.figshare.com/v2/articles/{ARTICLE_ID}", headers={"User-Agent": "Mozilla/5.0"})
meta = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
files = {f["name"]: (f["download_url"], f["size"]) for f in meta.get("files", []) if f["name"] in TARGETS}
print("FOUND_FIGSHARE_FILES:", {k: round(v[1]/1e6, 1) for k, v in files.items()})

for fname, (url, sz) in files.items():
    dst = os.path.join(DATA_DIR, fname)
    if os.path.exists(dst) and os.path.getsize(dst) >= sz * 0.99:
        print(f"CACHED {fname} ({os.path.getsize(dst)/1e6:.1f} MB)")
        continue
    print(f"DOWNLOADING {fname} ({sz/1e6:.1f} MB)...")
    tmp = dst + ".part"
    req_f = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req_f, timeout=300) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    os.replace(tmp, dst)
    print(f"SAVED {fname} ({os.path.getsize(dst)/1e6:.1f} MB)")

# Load exact 58 UP and 16 DN attractor genes from authentic v3 Source Data / results
attr_df = pd.read_excel(os.path.join(WS, "manuscript", "Source_Data_Nature_v3.xlsx"), sheet_name="01_Attractor_74Genes")
gcol = [c for c in attr_df.columns if "gene" in c.lower()][0]
dcol = [c for c in attr_df.columns if "dir" in c.lower() or "arm" in c.lower() or "set" in c.lower()][0]
UP58 = attr_df[attr_df[dcol].astype(str).str.upper().str.contains("UP")][gcol].astype(str).str.strip().tolist()
DN16 = attr_df[attr_df[dcol].astype(str).str.upper().str.contains("DN|DOWN")][gcol].astype(str).str.strip().tolist()
print(f"LOADED ATTRACTOR: UP={len(UP58)}, DN={len(DN16)}")

model = pd.read_csv(os.path.join(DATA_DIR, "Model.csv"))
expr = pd.read_csv(os.path.join(DATA_DIR, "OmicsExpressionProteinCodingGenesTPMLogp1.csv"), index_col=0)
crispr = pd.read_csv(os.path.join(DATA_DIR, "CRISPRGeneEffect.csv"), index_col=0)

expr.columns = [c.split(" (")[0].strip() for c in expr.columns]
crispr.columns = [c.split(" (")[0].strip() for c in crispr.columns]
expr = expr.loc[:, ~expr.columns.duplicated()]
crispr = crispr.loc[:, ~crispr.columns.duplicated()]

common = sorted(set(expr.index) & set(crispr.index) & set(model["ModelID"]))
m = model.set_index("ModelID").loc[common].copy()
E = expr.loc[common]
C = crispr.loc[common]

# Strictly classify Visceral Simple-Epithelial Carcinomas (excluding SCLC, squamous, non-epithelial!)
VISC_LINEAGES = {"Bowel", "Pancreas", "Liver", "Biliary Tract", "Kidney", "Esophagus/Stomach", "Lung", "Ovary/Fallopian Tube"}
def classify_visceral(row):
    lin = str(row.get("OncotreeLineage", ""))
    sub = str(row.get("OncotreeSubtype", "")) + " " + str(row.get("OncotreePrimaryDisease", ""))
    if lin not in VISC_LINEAGES:
        return "NonVisceral"
    if any(bad in sub.lower() for bad in ["small cell", "squamous", "neuroendocrine", "melanoma", "sarcoma", "mesothelioma", "hepatoblastoma", "wilms", "rhabdoid", "germ cell", "granulosa", "carcinoid"]):
        return "Excluded_Subhist"
    return "Visceral_SimpleEpi"

m["visc_group"] = m.apply(classify_visceral, axis=1)
print("DEPMAP_24Q4_COUNTS:\n", m["visc_group"].value_counts().to_string())

up_in = [g for g in UP58 if g in E.columns]
dn_in = [g for g in DN16 if g in E.columns]
print(f"GENES_IN_CCLE: UP={len(up_in)}/58, DN={len(dn_in)}/16")

# Z-score genes across all common lines, compute UP58, DN16, Attr4 = UP58 - DN16
Ez = (E[up_in + dn_in] - E[up_in + dn_in].mean(axis=0)) / E[up_in + dn_in].std(axis=0).replace(0, np.nan)
m["UP58_score"] = Ez[up_in].mean(axis=1)
m["DN16_score"] = Ez[dn_in].mean(axis=1)
m["Attr4_score"] = m["UP58_score"] - m["DN16_score"]

# Lineage-residualized scores within Visceral_SimpleEpi (removes organ-of-origin confounding!)
vis_idx = m[m["visc_group"] == "Visceral_SimpleEpi"].index
non_idx = m[m["visc_group"] == "NonVisceral"].index
vis_lin = m.loc[vis_idx, "OncotreeLineage"]
vis_up_resid = m.loc[vis_idx, "UP58_score"] - m.loc[vis_idx].groupby("OncotreeLineage")["UP58_score"].transform("mean")
vis_attr_resid = m.loc[vis_idx, "Attr4_score"] - m.loc[vis_idx].groupby("OncotreeLineage")["Attr4_score"].transform("mean")

# 1. Targeted mechanistic panel (switches, brakes, chromatin TFs, BAF)
PANEL = [
    "XPO1", "PSMD14", "SRP68", "HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC6", "HDAC7", "HDAC8", "HDAC9", "HDAC10", "HDAC11",
    "WDR5", "CHMP6", "UBAP1", "ELOB", "YTHDC1", "CCT2", "CCT6A",
    "JUN", "JUND", "FOS", "FOSL1", "FOSL2", "ATF3", "BCL3", "SMARCE1", "DPF2", "MTA1", "SMARCA4", "EP300", "ITGAV", "ITGB6", "ITGA3", "LAMC2"
]
panel_rows = []
for g in PANEL:
    if g not in C.columns:
        continue
    cv = C.loc[vis_idx, g].dropna()
    cn = C.loc[non_idx, g].dropna()
    # Residualize Chronos score by OncotreeLineage too for strict partial Spearman
    c_lin = C.loc[cv.index, g] - C.loc[cv.index, g].groupby(vis_lin.loc[cv.index]).transform("mean")
    r_up_raw, p_up_raw = stats.spearmanr(m.loc[cv.index, "UP58_score"], cv)
    r_up_par, p_up_par = stats.spearmanr(vis_up_resid.loc[cv.index], c_lin)
    r_at_par, p_at_par = stats.spearmanr(vis_attr_resid.loc[cv.index], c_lin)
    r_non, p_non = stats.spearmanr(m.loc[cn.index, "UP58_score"], cn)
    # Also test high-UP58 vs low-UP58 top/bottom quartile Chronos difference in visceral lines
    q75, q25 = m.loc[cv.index, "UP58_score"].quantile(0.75), m.loc[cv.index, "UP58_score"].quantile(0.25)
    hi_v = cv[m.loc[cv.index, "UP58_score"] >= q75]
    lo_v = cv[m.loc[cv.index, "UP58_score"] <= q25]
    _, p_mw = stats.mannwhitneyu(hi_v, lo_v, alternative="two-sided")
    panel_rows.append({
        "gene": g, "n_visc": len(cv), "med_chronos_visc": float(cv.median()),
        "visc_raw_rho_UP58": float(r_up_raw), "visc_raw_p": float(p_up_raw),
        "visc_linadj_rho_UP58": float(r_up_par), "visc_linadj_p": float(p_up_par),
        "visc_linadj_rho_Attr4": float(r_at_par), "visc_linadj_p_Attr4": float(p_at_par),
        "delta_Q4_minus_Q1_chronos": float(hi_v.median() - lo_v.median()), "p_Q4_vs_Q1": float(p_mw),
        "nonvisc_rho_UP58": float(r_non), "nonvisc_p": float(p_non),
    })

pdf = pd.DataFrame(panel_rows)
pdf["fdr_linadj_UP58"] = stats.false_discovery_control(pdf["visc_linadj_p"].values, method="bh")
pdf = pdf.sort_values("visc_linadj_rho_UP58")
pdf.to_csv(os.path.join(OUT_DIR, "depmap24q4_targeted_panel_dependency.csv"), index=False)

# 2. Unbiased genome-wide scan across ALL ~18,000 CRISPR genes (lineage-residualized in Visceral_SimpleEpi!)
gw_rows = []
Cv = C.loc[vis_idx]
Cv_res = Cv - Cv.groupby(vis_lin).transform("mean")
up_arr = vis_up_resid.values
for g in Cv_res.columns:
    vals = Cv_res[g].values
    ok = ~np.isnan(vals)
    if ok.sum() < 100:
        continue
    r, p = stats.spearmanr(up_arr[ok], vals[ok])
    gw_rows.append((g, int(ok.sum()), float(Cv[g].median()), float(r), float(p)))
gw = pd.DataFrame(gw_rows, columns=["gene", "n_visc", "med_chronos", "linadj_rho_UP58", "p"])
gw["q_bh"] = stats.false_discovery_control(gw["p"].values, method="bh")
gw = gw.sort_values("linadj_rho_UP58")
gw.to_csv(os.path.join(OUT_DIR, "depmap24q4_genomewide_visceral_linadj_dependency.csv"), index=False)
m.to_csv(os.path.join(OUT_DIR, "depmap24q4_cell_line_scores.csv"))

print("\n=== TARGETED PANEL: VISCERAL SIMPLE-EPITHELIAL LINEAGE-ADJUSTED CRISPR DEPENDENCY (Negative rho = MORE lethal in high-UP58 lines) ===")
print(pdf[["gene", "n_visc", "med_chronos_visc", "visc_raw_rho_UP58", "visc_linadj_rho_UP58", "visc_linadj_p", "fdr_linadj_UP58", "nonvisc_rho_UP58"]].round(4).to_string(index=False))
print("\n=== GENOME-WIDE TOP 20 SYNTHETIC-LETHAL DEPENDENCIES IN HIGH-UP58 VISCERAL EPITHELIUM ===")
print(gw.head(20).round(5).to_string(index=False))
print("\n=== GENOME-WIDE TOP 15 RESISTANCE / BRAKE DEPENDENCIES (Positive rho) ===")
print(gw.tail(15).iloc[::-1].round(5).to_string(index=False))
