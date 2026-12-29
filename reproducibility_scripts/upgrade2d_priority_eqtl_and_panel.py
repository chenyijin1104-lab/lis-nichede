import os, json, subprocess
import numpy as np
import pandas as pd

WS = r"."
OUT = os.path.join(WS, "results", "stage16_upgrades", "opentargets_gwas")
OT = r"./archive_output"

enh = pd.read_csv(os.path.join(WS, "results", "kidney_gse195460_snatac", "clean_dual_organ_pure_epi_enhancers_hg38.csv"))
up_e = pd.read_csv(os.path.join(WS, "results", "kidney_gse195460_snatac", "verified_triple_UP_clinical_hg38.csv"))
id_col = enh.columns[0]
up_enh = enh[enh[id_col].astype(str).isin(set(up_e[up_e.columns[0]].astype(str)))].copy()
cs_df = pd.read_csv(os.path.join(OUT, "opentargets_19traits_credible_sets_with_ipf.csv"))
eh_df = pd.read_csv(os.path.join(OUT, "finemapped_visceral_snps_in_triple_up_enhancers.csv"))

# 1. Extract all 11 Visceral_Cancer +/-50kb TRIPLE_UP lead loci AND all 58-UP L2G visceral fibrosis loci
vc = cs_df[cs_df["group"] == "Visceral_Cancer"].copy()
vc_hits = []
for _, r in vc.iterrows():
    sub = up_enh[(up_enh["chr"] == r["chr"]) & (up_enh["start"] - 50_000 <= r["pos"]) & (up_enh["end"] + 50_000 >= r["pos"])]
    for _, er in sub.iterrows():
        vc_hits.append({
            "source_cat": "Visceral_Cancer_50kb_TRIPLE_UP",
            "trait": r["trait"], "variant_id": r["variant_id"], "rsid": r["rsid"],
            "chr": r["chr"], "pos": int(r["pos"]), "ref": r["ref"], "alt": r["alt"],
            "l2g_gene": r["l2g_gene"], "l2g_score": r["l2g_score"],
            "enhancer_id": er[id_col], "enh_gene": er["gene"],
            "dist_bp": int(min(abs(r["pos"] - er["start"]), abs(r["pos"] - er["end"])) if not (er["start"] <= r["pos"] <= er["end"]) else 0),
        })
vc_df = pd.DataFrame(vc_hits).drop_duplicates(subset=["trait", "variant_id"]).sort_values("dist_bp")
vc_df.to_csv(os.path.join(OUT, "visceral_cancer_50kb_triple_up_loci.csv"), index=False)
print(f"=== VISCERAL CANCER +/-50kb TRIPLE_UP LOCI ({len(vc_df)} trait-variant pairs) ===")
print(vc_df[["trait", "variant_id", "rsid", "l2g_gene", "l2g_score", "enh_gene", "dist_bp"]].to_string(index=False))

# 2. Build deduplicated priority variant panel for OpenTargets eQTL/sc-eQTL + live AlphaGenome 2 scoring
# Combine all 9 exact/500bp TRIPLE_UP fine-mapped variants + top visceral cancer 50kb lead variants (single-nt SNPs only for clean AG2 scoring)
cand_rows = []
for _, r in eh_df.drop_duplicates(subset=["variant_id"]).iterrows():
    cand_rows.append({
        "panel": "FineMapped_In_TRIPLE_UP", "trait": r["trait"], "group": r["group"],
        "variant_id": r["variant_id"], "rsid": r["rsid"], "chr": r["chr"], "pos": int(r["pos"]),
        "ref": str(r["ref"]), "alt": str(r["alt"]), "pip": float(r["pip"]),
        "enhancer_id": r["enhancer_id"], "enh_gene": r["enh_gene"], "l2g_gene": r["l2g_gene"], "l2g_score": r["l2g_score"],
    })
seen_v = {x["variant_id"] for x in cand_rows}
for _, r in vc_df.iterrows():
    if r["variant_id"] not in seen_v:
        seen_v.add(r["variant_id"])
        cand_rows.append({
            "panel": "Visceral_Cancer_50kb_Lead", "trait": r["trait"], "group": "Visceral_Cancer",
            "variant_id": r["variant_id"], "rsid": r["rsid"], "chr": r["chr"], "pos": int(r["pos"]),
            "ref": str(r["ref"]), "alt": str(r["alt"]), "pip": np.nan,
            "enhancer_id": r["enhancer_id"], "enh_gene": r["enh_gene"], "l2g_gene": r["l2g_gene"], "l2g_score": r["l2g_score"],
        })

# Also add top Visceral_Fibrosis L2G lead SNPs for our 8 attractor 58-UP genes (ITGAV, ITGB8, SOX4, TPM1, etc.)
attr_df = pd.read_excel(os.path.join(WS, "manuscript", "Source_Data_Nature_v3.xlsx"), sheet_name="Fig1_Attractor_74Genes")
UP58 = set(attr_df[attr_df["direction"] == "UP_58"][attr_df.columns[0]].astype(str).str.strip())
vf_l2g = cs_df[(cs_df["group"] == "Visceral_Fibrosis") & (cs_df["l2g_gene"].isin(UP58)) & (cs_df["l2g_score"].fillna(0) >= 0.3)].sort_values("l2g_score", ascending=False).drop_duplicates(subset=["l2g_gene"])
for _, r in vf_l2g.iterrows():
    if r["variant_id"] not in seen_v:
        seen_v.add(r["variant_id"])
        cand_rows.append({
            "panel": "Visceral_Fibrosis_UP58_L2G", "trait": r["trait"], "group": "Visceral_Fibrosis",
            "variant_id": r["variant_id"], "rsid": r["rsid"], "chr": r["chr"], "pos": int(r["pos"]),
            "ref": str(r["ref"]), "alt": str(r["alt"]), "pip": np.nan,
            "enhancer_id": "L2G_Attractor_Gene", "enh_gene": r["l2g_gene"], "l2g_gene": r["l2g_gene"], "l2g_score": r["l2g_score"],
        })

cand_df = pd.DataFrame(cand_rows)
cand_df.to_csv(os.path.join(OUT, "priority_gwas_snps_for_eqtl_and_ag2.csv"), index=False)
print(f"\nPRIORITY VARIANT PANEL = {len(cand_df)} unique GWAS variants. Querying OpenTargets QTL/sc-eQTL credible sets...")

# 3. Query OpenTargets get-qtl-credible-sets (GTEx eQTL + sc-eQTL + sQTL + pQTL!) for every priority variant
qtl_rows = []
for _, r in cand_df.iterrows():
    vid = r["variant_id"]
    fp = os.path.join(OUT, f"qtl_{vid}.json")
    if not os.path.exists(fp):
        subprocess.run(["uv", "run", OT, "--output", fp, "--limit", "100", "get-qtl-credible-sets", vid], capture_output=True, text=True)
    if not os.path.exists(fp):
        continue
    d = json.load(open(fp, encoding="utf-8"))
    qcs = ((d.get("variant") or {}).get("qtlCredibleSets") or {}).get("rows", [])
    visc_qtls = []
    all_tissues = set()
    all_targets = set()
    for q in qcs:
        st = q.get("study") or {}
        bname = (st.get("biosample") or {}).get("biosampleName", "")
        tg = (st.get("target") or {}).get("approvedSymbol", "")
        stype = st.get("studyType", "")
        all_tissues.add(bname)
        if tg: all_targets.add(tg)
        if any(k in bname.lower() for k in ("liver", "hepato", "kidney", "renal", "lung", "colon", "intestin", "pancrea", "stomach", "gastric", "epithelial")):
            visc_qtls.append(f"{tg}@{bname}({stype},b={q.get('beta')})")
    qtl_rows.append({
        "panel": r["panel"], "trait": r["trait"], "variant_id": vid, "rsid": r["rsid"],
        "l2g_gene": r["l2g_gene"], "n_total_qtl_cs": len(qcs), "n_visc_qtl_cs": len(visc_qtls),
        "qtl_targets": ",".join(sorted(all_targets)[:6]),
        "top_visceral_qtls": "; ".join(visc_qtls[:4]),
    })

qdf = pd.DataFrame(qtl_rows)
qdf.to_csv(os.path.join(OUT, "priority_gwas_snps_opentargets_qtls.csv"), index=False)
print("\n=== OPENTARGETS eQTL / sc-eQTL COLOCALIZATION FOR PRIORITY GWAS VARIANTS ===")
print(qdf[["panel", "trait", "rsid", "l2g_gene", "n_total_qtl_cs", "n_visc_qtl_cs", "qtl_targets"]].to_string(index=False))
