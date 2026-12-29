import os, json, re, glob
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
S16 = os.path.join(WS, "results", "stage16_upgrades")
OUT = os.path.join(WS, "results", "stage18_v43_surgical_fixes")
os.makedirs(OUT, exist_ok=True)

# =============================================================================
# 1. CLEAN DEDUPLICATED BIOCHEMICAL-ONLY CHEMBL (Remove potential_duplicate=1, validity errors, cell-based BAO_0000219)
# =============================================================================
CH_DIR = os.path.join(S16, "chembl_hdac")
HDAC_TID_MAP = {}
for g in [f"HDAC{i}" for i in range(1, 12)]:
    d = json.load(open(os.path.join(CH_DIR, f"tgt_{g}.json"), encoding="utf-8"))
    tgts = d.get("targets", [])
    if tgts:
        HDAC_TID_MAP[tgts[0]["target_chembl_id"]] = g

DRUGS7 = ["Panobinostat", "Belinostat", "Vorinostat", "Tucidinostat", "Entinostat", "Ricolinostat", "Tubastatin A"]
ch_rows = []
drop_counts = {"dup": 0, "val_err": 0, "cell_bao": 0, "no_val": 0}
for dr in DRUGS7:
    for st in ("Ki", "IC50"):
        fp = os.path.join(CH_DIR, f"act_{dr.replace(' ', '_')}_{st}.json")
        if not os.path.exists(fp):
            continue
        acts = json.load(open(fp, encoding="utf-8")).get("activities", [])
        for a in acts:
            val = a.get("normalized_value_nM")
            if val is None:
                drop_counts["no_val"] += 1; continue
            if a.get("potential_duplicate"):
                drop_counts["dup"] += 1; continue
            if a.get("data_validity_comment"):
                drop_counts["val_err"] += 1; continue
            if str(a.get("bao_format", "")) == "BAO_0000219":
                drop_counts["cell_bao"] += 1; continue
            ch_rows.append({
                "drug": dr, "hdac": HDAC_TID_MAP.get(a.get("target_chembl_id"), a.get("target_chembl_id")),
                "type": st, "relation": str(a.get("standard_relation", "=")).strip(),
                "value_nM": float(val), "bao": a.get("bao_format", ""), "assay_id": a.get("assay_chembl_id", "")
            })

ch_raw = pd.DataFrame(ch_rows)
print(f"[1 ChEMBL CLEAN] Kept={len(ch_raw)} biochemical non-dup rows | Dropped={drop_counts}")
ch_sum = []
for (dr, hd, st), grp in ch_raw.groupby(["drug", "hdac", "type"]):
    n_tot = len(grp)
    n_gt = int(grp["relation"].isin([">", ">="]).sum())
    n_lt = int(grp["relation"].isin(["<", "<="]).sum())
    n_eq = int(grp["relation"].isin(["=", "~"]).sum())
    med = float(grp["value_nM"].median())
    is_gt = (n_gt >= n_tot / 2.0)
    is_lt = (n_lt >= n_tot / 2.0)
    disp = (f">{int(round(med))}" if is_gt else (f"<{med:.1f}" if is_lt else (f"{med:.1f}" if med < 10 else f"{int(round(med))}")))
    ch_sum.append({"drug": dr, "hdac": hd, "type": st, "n_total": n_tot, "n_exact": n_eq, "n_gt": n_gt, "n_lt": n_lt,
                   "median_all_nM": round(med, 2), "is_gt_censored": is_gt, "is_lt_censored": is_lt, "display_nM": disp})
ch_sdf = pd.DataFrame(ch_sum)
ch_sdf.to_csv(os.path.join(OUT, "chembl_v43_biochem_dedup_clean.csv"), index=False)
for dr in ["Panobinostat", "Belinostat", "Tucidinostat", "Entinostat", "Ricolinostat", "Tubastatin A"]:
    sub = ch_sdf[(ch_sdf["drug"] == dr) & (ch_sdf["hdac"].isin(["HDAC1", "HDAC2", "HDAC3", "HDAC6", "HDAC7", "HDAC8", "HDAC9", "HDAC10", "HDAC11"]))]
    s = ", ".join([f"{r.hdac}({r.type},n={r.n_total})={r.display_nM}" for _, r in sub.iterrows()])
    print(f"  {dr:13s}: {s}")

# =============================================================================
# 2. CLEAN DEPMAP (Exclude 32 Urothelial Bladder + 4 SMARCA4-UT/SCCOHT + Audit FOSL1 & Attr4!)
# =============================================================================
DM_DIR = os.path.join(S16, "depmap_opentargets")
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

expr_d, eff_d, meta_d = {}, {}, {}
for t in all_targets:
    sym = t.get("approvedSymbol")
    for tis in (t.get("depMapEssentiality") or []):
        tname = tis.get("tissueName", "")
        for sc in (tis.get("screens") or []):
            cid = sc.get("depmapId")
            if not cid: continue
            if cid not in meta_d:
                meta_d[cid] = {"depmapId": cid, "cellLineName": sc.get("cellLineName", ""), "tissueName": tname, "diseaseFromSource": sc.get("diseaseFromSource", "")}
            if sc.get("expression") is not None: expr_d.setdefault(cid, {})[sym] = float(sc["expression"])
            if sc.get("geneEffect") is not None: eff_d.setdefault(cid, {})[sym] = float(sc["geneEffect"])

meta = pd.DataFrame.from_dict(meta_d, orient="index")
E, C = pd.DataFrame.from_dict(expr_d, orient="index"), pd.DataFrame.from_dict(eff_d, orient="index")
common = sorted(set(E.index) & set(C.index) & set(meta.index))
meta, E, C = meta.loc[common], E.loc[common], C.loc[common]

def grp_visc_v43(r):
    t = str(r["tissueName"]).lower().strip()
    d = str(r["diseaseFromSource"]).lower().strip()
    cl = str(r["cellLineName"]).upper().strip()
    # Explicitly classify bladder/urothelial/urethra/ureter/adrenal as NonVisceral (transitional/non-simple-epithelial!)
    if any(k in t for k in ("adrenal", "bladder", "urinary", "urethra", "ureter")) or any(k in d for k in ("adrenal", "bladder", "urothel", "transitional cell", "urethra", "ureter")):
        return "NonVisceral"
    vis_kw = ("bowel", "colon", "intestin", "pancrea", "liver", "biliary", "bile duct", "kidney", "stomach", "digestive tract", "lung", "ovar", "internal female genitalia")
    if not (any(k in t for k in vis_kw) or ("renal" in t and "bladder" not in d and "urothel" not in d)):
        return "NonVisceral"
    if re.search(r"(?<!non-)\bsmall cell\b", d) or cl in ("COV434", "SCCOHT-1", "SCCOHT1", "BIN-67"):
        return "Excluded_Subhist"
    if any(b in d for b in ("squamous", "neuroendocrine", "melanoma", "sarcoma", "mesothelioma", "hepatoblastoma",
                            "wilms", "rhabdoid", "germ cell", "carcinoid", "granulosa", "lymphoma", "leukemia",
                            "cervical", "vulva", "vagina", "endometri", "uterin", "sccoht", "smarca4")):
        return "Excluded_Subhist"
    if "esophag" in d and "gastric" not in d and "stomach" not in d and "adenocarcinoma" not in d:
        return "Excluded_Subhist"
    return "Visceral_SimpleEpi"

meta["visc_group"] = meta.apply(grp_visc_v43, axis=1)
print("\n[2 DepMap v4.3 GROUP COUNTS]\n", meta["visc_group"].value_counts().to_string())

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
vis_a4_res = meta.loc[vis_idx, "Attr4_score"] - meta.loc[vis_idx].groupby("tissueName")["Attr4_score"].transform("mean")
non_a4_res = meta.loc[non_idx, "Attr4_score"] - meta.loc[non_idx].groupby("tissueName")["Attr4_score"].transform("mean")

dm_rows = []
for g in PANEL:
    if g not in C.columns: continue
    cv, cn = C.loc[vis_idx, g].dropna(), C.loc[non_idx, g].dropna()
    cv_res = cv - cv.groupby(vis_tis.loc[cv.index]).transform("mean")
    cn_res = cn - cn.groupby(non_tis.loc[cn.index]).transform("mean")
    r_v, p_v = stats.spearmanr(vis_up_res.loc[cv.index], cv_res)
    r_n, p_n = stats.spearmanr(non_up_res.loc[cn.index], cn_res)
    ra_v, pa_v = stats.spearmanr(vis_a4_res.loc[cv.index], cv_res)
    ra_n, pa_n = stats.spearmanr(non_a4_res.loc[cn.index], cn_res)
    zv, zn = np.arctanh(np.clip(r_v, -0.999, 0.999)), np.arctanh(np.clip(r_n, -0.999, 0.999))
    p_int = float(2.0 * stats.norm.sf(abs(zv - zn) / np.sqrt(1.0/max(len(cv)-3,1) + 1.0/max(len(cn)-3,1))))
    dm_rows.append({"gene": g, "n_visc": len(cv), "n_nonvisc": len(cn), "med_chronos_visc": round(float(cv.median()), 4),
                    "pct_lethal_lt_m05": round(float((cv < -0.5).mean()*100), 1),
                    "visc_linadj_rho": round(float(r_v), 4), "visc_linadj_p": float(p_v),
                    "nonvisc_linadj_rho": round(float(r_n), 4), "fisher_z_interaction_p": round(p_int, 4),
                    "visc_attr4_rho": round(float(ra_v), 4), "visc_attr4_p": float(pa_v)})
dm_res = pd.DataFrame(dm_rows)
dm_res["visc_linadj_q_bh42"] = stats.false_discovery_control(dm_res["visc_linadj_p"].values, method="bh")
dm_res["visc_attr4_q_bh42"] = stats.false_discovery_control(dm_res["visc_attr4_p"].values, method="bh")
dm_res = dm_res.sort_values("visc_linadj_rho")
dm_res.to_csv(os.path.join(OUT, "depmap_v43_strict_simple_epi.csv"), index=False)
print(dm_res[dm_res["gene"].isin(["FOSL1","ITGA3","EP300","XPO1","WDR5","HDAC3","HDAC6","HDAC7","PSMD14"])][["gene","n_visc","pct_lethal_lt_m05","visc_linadj_rho","visc_linadj_q_bh42","fisher_z_interaction_p","visc_attr4_rho","visc_attr4_q_bh42"]].to_string(index=False))

# Check FOSL1 own-mRNA-adjusted partial correlation
f_idx = C.loc[vis_idx, "FOSL1"].dropna().index.intersection(E.loc[vis_idx, "FOSL1"].dropna().index)
up57_no_fosl1 = Ez.loc[f_idx, [g for g in up_in if g != "FOSL1"]].mean(axis=1)
# Residualize both up57_no_fosl1 and Chronos_FOSL1 on lineage + own FOSL1 expression
X_cov = pd.get_dummies(vis_tis.loc[f_idx], drop_first=True).astype(float)
X_cov["own_FOSL1"] = E.loc[f_idx, "FOSL1"].values
X_cov["const"] = 1.0
Xm = X_cov.values
y_sc = up57_no_fosl1.values - Xm @ np.linalg.lstsq(Xm, up57_no_fosl1.values, rcond=None)[0]
y_ch = C.loc[f_idx, "FOSL1"].values - Xm @ np.linalg.lstsq(Xm, C.loc[f_idx, "FOSL1"].values, rcond=None)[0]
rf_own, pf_own = stats.spearmanr(y_sc, y_ch)
print(f"[2B FOSL1 self-mRNA-adjusted (57-UP excl FOSL1)] n={len(f_idx)} partial_rho={rf_own:+.4f}, p={pf_own:.4f}")

# =============================================================================
# 3. CLINICAL & CANCER AUDITS: GSE16879 N=43 BASELINE, GSE47460 COUNTS, HEDGES g FOR n<=3
# =============================================================================
ibd = pd.read_csv(os.path.join(WS, "results", "stage10_clinical_expansion", "ibd_gse16879_colon_infliximab.csv"))
print("\n[3A GSE16879] cols:", list(ibd.columns), "rows:", len(ibd))
base_m = ibd["timepoint"].astype(str).str.contains("before|ctrl|control|baseline|pre", case=False, na=False) if "timepoint" in ibd.columns else pd.Series([True]*len(ibd))
if "timepoint" in ibd.columns:
    print(ibd["timepoint"].value_counts().to_dict())
    b_sub = ibd[ibd["timepoint"].astype(str).str.lower().isin(["before", "before first infliximab treatment", "pre", "baseline"])]
    if len(b_sub) == 0:
        b_sub = ibd[ibd["timepoint"].astype(str).str.contains("before", case=False, na=False)]
    sw_b = stats.shapiro(b_sub["Attr4"].dropna()) if "Attr4" in b_sub.columns else (np.nan, np.nan)
    print(f"  Baseline before-treatment n={len(b_sub)}, Shapiro W={sw_b[0]:.4f}, p={sw_b[1]:.4f}")

# Exact Hedges g for n<=3 GEO cancer cohorts (PAAD GSE155698 16 vs 3, KIRC GSE159115 3 vs 5)
g6 = pd.read_csv(os.path.join(WS, "results", "stage14_6geo_pancancer", "geo6_pancancer_patient_summary.csv")) if os.path.exists(os.path.join(WS, "results", "stage14_6geo_pancancer", "geo6_pancancer_patient_summary.csv")) else None
if g6 is not None:
    for _, r in g6.iterrows():
        n1, n2, d_v = int(r["n_tumor_donors"]), int(r["n_normal_donors"]), float(r["d_attr_score"])
        J = 1.0 - 3.0 / (4.0 * (n1 + n2 - 2) - 1.0)
        print(f"[3B GEO6] {r['cancer']} {r['gse']}: nT={n1}, nN={n2}, d={d_v:+.3f}, Hedges_g={d_v*J:+.3f}, p={r['p_attr_score']:.3e}")
