import os, json, re
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
DM_DIR = os.path.join(WS, "results", "stage16_upgrades", "depmap_opentargets")
OUT = os.path.join(WS, "results", "stage17_v42_verified_repairs")
os.makedirs(OUT, exist_ok=True)

attr_df = pd.read_csv(os.path.join(WS, "results", "stage15_v31_repairs", "universal_4organ_epi_attractor_74genes.csv"))
UP58 = attr_df[attr_df["direction"] == "UP_58"].iloc[:, 0].astype(str).str.strip().tolist()
DN16 = attr_df[attr_df["direction"] == "DN_16"].iloc[:, 0].astype(str).str.strip().tolist()

PANEL = [
    "XPO1", "PSMD14", "SRP68", "HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC6", "HDAC7", "HDAC8", "HDAC9", "HDAC10", "HDAC11",
    "WDR5", "CHMP6", "UBAP1", "ELOB", "YTHDC1", "CCT2", "CCT6A",
    "JUN", "JUND", "FOS", "FOSL1", "FOSL2", "ATF3", "BCL3", "SMARCE1", "DPF2", "MTA1", "SMARCA4", "EP300",
    "ITGAV", "ITGB6", "ITGA3", "LAMC2", "SERPINE1", "KRT7", "MMP7", "SOX4", "GDF15"
]

all_targets = []
for fn in sorted(os.listdir(DM_DIR)):
    if fn.startswith("ot_depmap_batch_") and fn.endswith(".json"):
        d = json.load(open(os.path.join(DM_DIR, fn), encoding="utf-8"))
        all_targets.extend(d.get("targets") or d.get("data", {}).get("targets", []))

expr_dict, eff_dict, meta_dict, ess_flags = {}, {}, {}, {}
for t in all_targets:
    sym = t.get("approvedSymbol")
    ess_flags[sym] = t.get("isEssential")
    for tis in (t.get("depMapEssentiality") or []):
        tname = tis.get("tissueName", "")
        for sc in (tis.get("screens") or []):
            cid = sc.get("depmapId")
            if not cid: continue
            if cid not in meta_dict:
                meta_dict[cid] = {"depmapId": cid, "cellLineName": sc.get("cellLineName", ""), "tissueName": tname, "diseaseFromSource": sc.get("diseaseFromSource", "")}
            if sc.get("expression") is not None: expr_dict.setdefault(cid, {})[sym] = float(sc["expression"])
            if sc.get("geneEffect") is not None: eff_dict.setdefault(cid, {})[sym] = float(sc["geneEffect"])

meta = pd.DataFrame.from_dict(meta_dict, orient="index")
E, C = pd.DataFrame.from_dict(expr_dict, orient="index"), pd.DataFrame.from_dict(eff_dict, orient="index")
common = sorted(set(E.index) & set(C.index) & set(meta.index))
meta, E, C = meta.loc[common], E.loc[common], C.loc[common]

# FIXED strict visceral simple-epithelial classifier (fixes NSCLC, Gastric, Adrenal substring bugs!)
def grp_visc_fixed(r):
    t = str(r["tissueName"]).lower().strip()
    d = str(r["diseaseFromSource"]).lower().strip()
    if "adrenal" in t or "adrenal" in d:
        return "NonVisceral"
    vis_kw = ("bowel", "colon", "intestin", "pancrea", "liver", "biliary", "bile duct", "kidney", "stomach", "digestive tract", "lung", "ovar", "internal female genitalia")
    if not (any(k in t for k in vis_kw) or re.search(r"\brenal\b", t)):
        return "NonVisceral"
    # Exclude true small-cell (NOT non-small cell!), squamous, neuroendocrine, non-epithelial, esophageal squamous
    if re.search(r"(?<!non-)\bsmall cell\b", d):
        return "Excluded_Subhist"
    if any(b in d for b in ("squamous", "neuroendocrine", "melanoma", "sarcoma", "mesothelioma", "hepatoblastoma",
                            "wilms", "rhabdoid", "germ cell", "carcinoid", "granulosa", "lymphoma", "leukemia",
                            "cervical", "vulva", "vagina", "endometri", "uterin")):
        return "Excluded_Subhist"
    if "esophag" in d and "gastric" not in d and "stomach" not in d and "adenocarcinoma" not in d:
        return "Excluded_Subhist"
    return "Visceral_SimpleEpi"

meta["visc_group"] = meta.apply(grp_visc_fixed, axis=1)
print("FIXED GROUP COUNTS:\n", meta["visc_group"].value_counts().to_string())
print("\nVISCERAL TISSUE BREAKDOWN:\n", meta[meta["visc_group"]=="Visceral_SimpleEpi"]["tissueName"].value_counts().to_string())

up_in = [g for g in UP58 if g in E.columns]
dn_in = [g for g in DN16 if g in E.columns]
Ez = (E[up_in + dn_in] - E[up_in + dn_in].mean(axis=0)) / E[up_in + dn_in].std(axis=0).replace(0, np.nan)
meta["UP58_score"] = Ez[up_in].mean(axis=1)
meta["Attr4_score"] = Ez[up_in].mean(axis=1) - Ez[dn_in].mean(axis=1)

vis_idx = meta[meta["visc_group"] == "Visceral_SimpleEpi"].index
non_idx = meta[meta["visc_group"] == "NonVisceral"].index
vis_tis, non_tis = meta.loc[vis_idx, "tissueName"], meta.loc[non_idx, "tissueName"]
vis_up_res = meta.loc[vis_idx, "UP58_score"] - meta.loc[vis_idx].groupby("tissueName")["UP58_score"].transform("mean")
non_up_res = meta.loc[non_idx, "UP58_score"] - meta.loc[non_idx].groupby("tissueName")["UP58_score"].transform("mean")

rows = []
for g in PANEL:
    if g not in C.columns: continue
    cv, cn = C.loc[vis_idx, g].dropna(), C.loc[non_idx, g].dropna()
    cv_res = cv - cv.groupby(vis_tis.loc[cv.index]).transform("mean")
    cn_res = cn - cn.groupby(non_tis.loc[cn.index]).transform("mean")
    r_v, p_v = stats.spearmanr(vis_up_res.loc[cv.index], cv_res)
    r_n, p_n = stats.spearmanr(non_up_res.loc[cn.index], cn_res)
    # Fisher-z visceral vs non-visceral lineage-adjusted interaction test
    zv, zn = np.arctanh(np.clip(r_v, -0.999, 0.999)), np.arctanh(np.clip(r_n, -0.999, 0.999))
    se = np.sqrt(1.0 / max(len(cv) - 3, 1) + 1.0 / max(len(cn) - 3, 1))
    p_int = float(2.0 * stats.norm.sf(abs(zv - zn) / se))
    rows.append({
        "gene": g, "n_visc": len(cv), "n_nonvisc": len(cn),
        "med_chronos_visc": round(float(cv.median()), 4), "pct_lethal_lt_m05": round(float((cv < -0.5).mean() * 100), 1),
        "visc_linadj_rho": round(float(r_v), 4), "visc_linadj_p": float(p_v),
        "nonvisc_linadj_rho": round(float(r_n), 4), "nonvisc_linadj_p": float(p_n),
        "fisher_z_interaction_p": round(p_int, 4),
    })

res = pd.DataFrame(rows)
res["visc_linadj_q_bh42"] = stats.false_discovery_control(res["visc_linadj_p"].values, method="bh")
res = res.sort_values("visc_linadj_rho")
res.to_csv(os.path.join(OUT, "depmap_visceral_v42_fixed_nsclc.csv"), index=False)
print("\n=== FIXED DEPMAP (NSCLC + Gastric restored, Adrenal excluded, 42-gene BH-FDR + Fisher-z interaction) ===")
print(res[["gene", "n_visc", "med_chronos_visc", "pct_lethal_lt_m05", "visc_linadj_rho", "visc_linadj_p", "visc_linadj_q_bh42", "nonvisc_linadj_rho", "fisher_z_interaction_p"]].head(12).to_string(index=False))
print("Top positive:")
print(res[["gene", "n_visc", "med_chronos_visc", "pct_lethal_lt_m05", "visc_linadj_rho", "visc_linadj_p", "visc_linadj_q_bh42", "nonvisc_linadj_rho", "fisher_z_interaction_p"]].tail(5).to_string(index=False))
print("HDAC6/HDAC7/HDAC3/XPO1/PSMD14:")
print(res[res["gene"].isin(["HDAC6","HDAC7","HDAC3","XPO1","PSMD14","FOSL1","EP300","WDR5"])][["gene","med_chronos_visc","pct_lethal_lt_m05","visc_linadj_rho","visc_linadj_p","visc_linadj_q_bh42","fisher_z_interaction_p"]].to_string(index=False))
