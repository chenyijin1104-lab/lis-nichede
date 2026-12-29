import os, json, subprocess, time
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
OUT = os.path.join(WS, "results", "stage16_upgrades", "depmap_opentargets")
os.makedirs(OUT, exist_ok=True)
OT = r"./archive_output"
GTEX = r"./archive_output"

# Load exact 58 UP and 16 DN attractor genes
attr_df = pd.read_excel(os.path.join(WS, "manuscript", "Source_Data_Nature_v3.xlsx"), sheet_name="Fig1_Attractor_74Genes")
gcol = attr_df.columns[0]
dcol = "direction"
UP58 = attr_df[attr_df[dcol].astype(str).str.upper().str.contains("UP")][gcol].astype(str).str.strip().tolist()
DN16 = attr_df[attr_df[dcol].astype(str).str.upper().str.contains("DN|DOWN")][gcol].astype(str).str.strip().tolist()

PANEL = [
    "XPO1", "PSMD14", "SRP68", "HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC6", "HDAC7", "HDAC8", "HDAC9", "HDAC10", "HDAC11",
    "WDR5", "CHMP6", "UBAP1", "ELOB", "YTHDC1", "CCT2", "CCT6A",
    "JUN", "JUND", "FOS", "FOSL1", "FOSL2", "ATF3", "BCL3", "SMARCE1", "DPF2", "MTA1", "SMARCA4", "EP300",
    "ITGAV", "ITGB6", "ITGA3", "LAMC2", "SERPINE1", "KRT7", "MMP7", "SOX4", "GDF15"
]
ALL_GENES = list(dict.fromkeys(UP58 + DN16 + PANEL))
print(f"RESOLVING {len(ALL_GENES)} GENES TO ENSEMBL IDs VIA GTEx CLI...")

# Step 1: Batch resolve gene symbols -> Ensembl IDs in 1 fast call via GTEx CLI
gid_json = os.path.join(OUT, "gencode_ids.json")
if not os.path.exists(gid_json):
    subprocess.run(["uv", "run", GTEX, "resolve-gencode-id", ",".join(ALL_GENES), "--output", gid_json], check=True)
gid_data = json.load(open(gid_json, encoding="utf-8"))
sym_to_ens = {}
for rec in (gid_data if isinstance(gid_data, list) else [gid_data]):
    sym = rec.get("gene_symbol") or rec.get("geneSymbol") or rec.get("input")
    gid = rec.get("gencode_id") or rec.get("gencodeId")
    if sym and gid:
        sym_to_ens[sym] = gid.split(".")[0]
print(f"RESOLVED {len(sym_to_ens)}/{len(ALL_GENES)} ENSEMBL IDs.")

# Step 2: Batch GraphQL query (20 targets per request via targets(ensemblIds: [...])!) to Open Targets
Q_BATCH = """
query batchDepMap($ids: [String!]!) {
  targets(ensemblIds: $ids) {
    id
    approvedSymbol
    isEssential
    depMapEssentiality {
      tissueName
      screens {
        depmapId
        cellLineName
        diseaseFromSource
        geneEffect
        expression
      }
    }
  }
}
"""
ens_list = list(sym_to_ens.values())
all_targets = []
for b_i in range(0, len(ens_list), 15):
    batch = ens_list[b_i:b_i+15]
    fp = os.path.join(OUT, f"ot_depmap_batch_{b_i}.json")
    if not os.path.exists(fp):
        subprocess.run([
            "uv", "run", OT, "--output", fp, "--limit", "5000", "custom-query",
            Q_BATCH, "--variables", json.dumps({"ids": batch})
        ], check=True)
    d = json.load(open(fp, encoding="utf-8"))
    ts = d.get("targets") or d.get("data", {}).get("targets", []) if isinstance(d, dict) else []
    all_targets.extend(ts)
    print(f"  Batch {b_i}: got {len(ts)} targets")

# Step 3: Build full cell-line x gene Expression and CRISPR Chronos matrices
expr_dict, eff_dict, meta_dict = {}, {}, {}
ess_flags = {}
for t in all_targets:
    sym = t.get("approvedSymbol")
    ess_flags[sym] = t.get("isEssential")
    for tis in (t.get("depMapEssentiality") or []):
        tname = tis.get("tissueName", "")
        for sc in (tis.get("screens") or []):
            cid = sc.get("depmapId")
            if not cid:
                continue
            if cid not in meta_dict:
                meta_dict[cid] = {
                    "depmapId": cid,
                    "cellLineName": sc.get("cellLineName", ""),
                    "tissueName": tname,
                    "diseaseFromSource": sc.get("diseaseFromSource", ""),
                }
            if sc.get("expression") is not None:
                expr_dict.setdefault(cid, {})[sym] = float(sc["expression"])
            if sc.get("geneEffect") is not None:
                eff_dict.setdefault(cid, {})[sym] = float(sc["geneEffect"])

meta = pd.DataFrame.from_dict(meta_dict, orient="index")
E = pd.DataFrame.from_dict(expr_dict, orient="index")
C = pd.DataFrame.from_dict(eff_dict, orient="index")
common = sorted(set(E.index) & set(C.index) & set(meta.index))
meta, E, C = meta.loc[common], E.loc[common], C.loc[common]
print(f"BUILT AUTHENTIC DEPMAP MATRIX: {len(common)} cell lines x {E.shape[1]} expr genes x {C.shape[1]} CRISPR genes")
print("TISSUE_COUNTS:\n", meta["tissueName"].value_counts().head(20).to_string())

# Strictly classify Visceral Simple Epithelial carcinomas (excluding SCLC, squamous, neuroendocrine, non-epithelial)
VISC_TISSUES = {"bowel", "pancreas", "liver", "biliary_tract", "kidney", "esophagus_stomach", "lung", "ovary_fallopian_tube",
                "large intestine", "colon", "stomach", "biliary tract", "ovary", "esophagus/stomach", "ovary/fallopian tube"}
def grp_visc(r):
    t = str(r["tissueName"]).lower().strip()
    d = str(r["diseaseFromSource"]).lower()
    vis_kw = ("bowel", "colon", "intestin", "pancrea", "liver", "biliary", "bile duct", "kidney", "renal",
              "stomach", "digestive tract", "lung", "ovar", "internal female genitalia")
    if not any(k in t for k in vis_kw):
        return "NonVisceral"
    # Exclude esophagus squamous / cervical / endometrial / non-visceral sub-histologies
    if any(b in d for b in ("small cell", "squamous", "neuroendocrine", "melanoma", "sarcoma", "mesothelioma",
                            "hepatoblastoma", "wilms", "rhabdoid", "germ cell", "carcinoid", "granulosa",
                            "lymphoma", "leukemia", "cervical", "vulva", "vagina", "endometri", "uterin", "esophag")):
        return "Excluded_Subhist"
    return "Visceral_SimpleEpi"

meta["visc_group"] = meta.apply(grp_visc, axis=1)
print("\nGROUP_COUNTS:\n", meta["visc_group"].value_counts().to_string())

up_in = [g for g in UP58 if g in E.columns]
dn_in = [g for g in DN16 if g in E.columns]
print(f"ATTRACTOR_GENES_CAPTURED: UP={len(up_in)}/58, DN={len(dn_in)}/16")

Ez = (E[up_in + dn_in] - E[up_in + dn_in].mean(axis=0)) / E[up_in + dn_in].std(axis=0).replace(0, np.nan)
meta["UP58_score"] = Ez[up_in].mean(axis=1)
meta["DN16_score"] = Ez[dn_in].mean(axis=1)
meta["Attr4_score"] = meta["UP58_score"] - meta["DN16_score"]

vis_idx = meta[meta["visc_group"] == "Visceral_SimpleEpi"].index
non_idx = meta[meta["visc_group"] == "NonVisceral"].index
vis_tis = meta.loc[vis_idx, "tissueName"]
vis_up_res = meta.loc[vis_idx, "UP58_score"] - meta.loc[vis_idx].groupby("tissueName")["UP58_score"].transform("mean")
vis_at_res = meta.loc[vis_idx, "Attr4_score"] - meta.loc[vis_idx].groupby("tissueName")["Attr4_score"].transform("mean")

rows = []
for g in PANEL:
    if g not in C.columns:
        continue
    cv = C.loc[vis_idx, g].dropna()
    cn = C.loc[non_idx, g].dropna()
    c_res = cv - cv.groupby(vis_tis.loc[cv.index]).transform("mean")
    r_raw, p_raw = stats.spearmanr(meta.loc[cv.index, "UP58_score"], cv)
    r_par, p_par = stats.spearmanr(vis_up_res.loc[cv.index], c_res)
    r_at, p_at = stats.spearmanr(vis_at_res.loc[cv.index], c_res)
    r_non, p_non = stats.spearmanr(meta.loc[cn.index, "UP58_score"], cn)
    q75, q25 = meta.loc[cv.index, "UP58_score"].quantile(0.75), meta.loc[cv.index, "UP58_score"].quantile(0.25)
    hi_v, lo_v = cv[meta.loc[cv.index, "UP58_score"] >= q75], cv[meta.loc[cv.index, "UP58_score"] <= q25]
    _, p_mw = stats.mannwhitneyu(hi_v, lo_v, alternative="two-sided")
    rows.append({
        "gene": g, "isEssential_OT": ess_flags.get(g), "n_visc": len(cv), "med_chronos_visc": float(cv.median()),
        "pct_dep_lt_m05": float((cv < -0.5).mean() * 100),
        "visc_raw_rho_UP58": float(r_raw), "visc_raw_p": float(p_raw),
        "visc_linadj_rho_UP58": float(r_par), "visc_linadj_p": float(p_par),
        "visc_linadj_rho_Attr4": float(r_at), "visc_linadj_p_Attr4": float(p_at),
        "delta_Q4_m_Q1": float(hi_v.median() - lo_v.median()), "p_Q4_vs_Q1": float(p_mw),
        "nonvisc_rho_UP58": float(r_non), "nonvisc_p": float(p_non),
    })

res = pd.DataFrame(rows)
res["q_bh_linadj_UP58"] = stats.false_discovery_control(res["visc_linadj_p"].values, method="bh")
res = res.sort_values("visc_linadj_rho_UP58")
res.to_csv(os.path.join(OUT, "depmap_ot_panel_visceral_dependency.csv"), index=False)
meta.to_csv(os.path.join(OUT, "depmap_ot_cell_line_scores.csv"))
print("\n=== AUTHENTIC DEPMAP (VIA OPENTARGETS) LINEAGE-ADJUSTED DEPENDENCY IN VISCERAL SIMPLE EPITHELIUM ===")
print(res[["gene", "n_visc", "med_chronos_visc", "pct_dep_lt_m05", "visc_raw_rho_UP58", "visc_linadj_rho_UP58", "visc_linadj_p", "q_bh_linadj_UP58", "nonvisc_rho_UP58"]].round(4).to_string(index=False))
