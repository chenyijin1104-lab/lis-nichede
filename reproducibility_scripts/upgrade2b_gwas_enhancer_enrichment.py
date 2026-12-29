import os, json, subprocess
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
OUT = os.path.join(WS, "results", "stage16_upgrades", "opentargets_gwas")
os.makedirs(OUT, exist_ok=True)
OT = r"./archive_output"

# Resolve additional high-power EFO/MONDO disease IDs
EXTRA = [
    ("Colorectal_Cancer_EFO", "colorectal cancer", "Visceral_Cancer"),
    ("Pancreatic_Carcinoma", "pancreatic carcinoma", "Visceral_Cancer"),
    ("Lung_Carcinoma", "lung carcinoma", "Visceral_Cancer"),
    ("Ulcerative_Colitis", "ulcerative colitis", "Visceral_Fibrosis"),
    ("Crohn_Disease", "Crohn disease", "Visceral_Fibrosis"),
    ("eGFR_Kidney", "glomerular filtration rate", "Visceral_Fibrosis"),
    ("Coronary_Artery_Disease", "coronary artery disease", "NonVisceral_Ctrl"),
]
resolved = [
    ("Liver_Cirrhosis", "MONDO_0005155", "Visceral_Fibrosis"),
    ("MASLD_NAFLD", "EFO_1001248", "Visceral_Fibrosis"),
    ("IPF", "EFO_0000768", "Visceral_Fibrosis"),
    ("CKD", "MONDO_0005300", "Visceral_Fibrosis"),
    ("IBD", "MONDO_0005265", "Visceral_Fibrosis"),
    ("Colorectal_Cancer", "MONDO_0024331", "Visceral_Cancer"),
    ("Lung_Adeno", "MONDO_0005061", "Visceral_Cancer"),
    ("Renal_Cancer", "MONDO_0005086", "Visceral_Cancer"),
    ("Liver_HCC", "MONDO_0007256", "Visceral_Cancer"),
    ("Dilated_Cardiomyopathy", "MONDO_0005021", "NonVisceral_Ctrl"),
    ("Schizophrenia", "MONDO_0005090", "NonVisceral_Ctrl"),
    ("Atopic_Eczema", "MONDO_0004980", "NonVisceral_Ctrl"),
]
for tag, q, grp in EXTRA:
    fp = os.path.join(OUT, f"search_{tag}.json")
    if not os.path.exists(fp):
        subprocess.run(["uv", "run", OT, "--output", fp, "--limit", "5", "search-disease", q], capture_output=True, text=True)
    if os.path.exists(fp):
        hits = (json.load(open(fp, encoding="utf-8")).get("search") or {}).get("hits", [])
        if hits:
            resolved.append((tag, hits[0]["id"], grp))
            print(f"EXTRA {tag:24s} -> {hits[0]['id']} ({hits[0]['name']})")

Q_STUDIES = """
query getStudies($efoId: String!) {
  studies(diseaseIds: [$efoId], page: {index: 0, size: 100}) {
    count
    rows { id studyType traitFromSource nSamples publicationDate }
  }
}
"""
Q_CS_LITE = """
query getStudyCSLite($studyIds: [String!]!, $pageIdx: Int!, $pageSz: Int!) {
  credibleSets(studyIds: $studyIds, page: {index: $pageIdx, size: $pageSz}) {
    count
    rows {
      studyLocusId
      confidence
      finemappingMethod
      pValueMantissa
      pValueExponent
      study { id traitFromSource }
      variant { id chromosome position referenceAllele alternateAllele rsIds }
      l2GPredictions(page: {index: 0, size: 2}) {
        rows { score target { id approvedSymbol } }
      }
    }
  }
}
"""

all_cs = []
for tag, did, grp in resolved:
    sfp = os.path.join(OUT, f"studies_{tag}.json")
    if not os.path.exists(sfp):
        subprocess.run(["uv", "run", OT, "--output", sfp, "--limit", "200", "custom-query", Q_STUDIES, "--variables", json.dumps({"efoId": did})], capture_output=True, text=True)
    if not os.path.exists(sfp):
        continue
    srows = (json.load(open(sfp, encoding="utf-8")).get("studies") or {}).get("rows", [])
    gwas_s = [r for r in srows if str(r.get("studyType", "")).lower() == "gwas"]
    clean_s = [r for r in gwas_s if " or " not in str(r.get("traitFromSource", "")).lower() and "pleiotropy" not in str(r.get("traitFromSource", "")).lower()]
    use_s = clean_s if len(clean_s) >= 3 else gwas_s
    use_s.sort(key=lambda r: (r.get("nSamples") or 0), reverse=True)
    top_ids = [r["id"] for r in use_s[:15]]
    if not top_ids:
        continue
    rows = []
    for pg in (0, 1, 2):
        cfp = os.path.join(OUT, f"cs2_{tag}_p{pg}.json")
        if not os.path.exists(cfp):
            r = subprocess.run(["uv", "run", OT, "--output", cfp, "--limit", "5000", "custom-query", Q_CS_LITE, "--variables", json.dumps({"studyIds": top_ids, "pageIdx": pg, "pageSz": 250})], capture_output=True, text=True)
            if r.returncode != 0:
                break
        cd = json.load(open(cfp, encoding="utf-8"))
        cs = cd.get("credibleSets") or {}
        cur = cs.get("rows", [])
        rows.extend(cur)
        if len(rows) >= cs.get("count", 0) or len(cur) < 250:
            break
    print(f"  {tag:24s} ({grp:17s}): {len(top_ids):2d} studies -> {len(rows):4d} credible sets")
    for row in rows:
        lead = row.get("variant") or {}
        l2g = (row.get("l2GPredictions") or {}).get("rows", [])
        if lead.get("chromosome") and lead.get("position"):
            all_cs.append({
                "trait": tag, "group": grp, "disease_id": did,
                "studyId": (row.get("study") or {}).get("id", ""),
                "traitFromSource": (row.get("study") or {}).get("traitFromSource", ""),
                "studyLocusId": row.get("studyLocusId"),
                "confidence": row.get("confidence"), "method": row.get("finemappingMethod"),
                "chr": "chr" + str(lead["chromosome"]).replace("chr", ""), "pos": int(lead["position"]),
                "ref": lead.get("referenceAllele", ""), "alt": lead.get("alternateAllele", ""),
                "rsid": (lead.get("rsIds") or [""])[0], "variant_id": lead.get("id", ""),
                "p_mant": row.get("pValueMantissa"), "p_exp": row.get("pValueExponent"),
                "l2g_gene": l2g[0]["target"]["approvedSymbol"] if l2g else "",
                "l2g_score": l2g[0]["score"] if l2g else np.nan,
            })

cs_df = pd.DataFrame(all_cs).drop_duplicates(subset=["trait", "studyLocusId"])
cs_df.to_csv(os.path.join(OUT, "opentargets_19traits_credible_sets_full.csv"), index=False)
print(f"\nTOTAL CREDIBLE SETS = {len(cs_df)} | UNIQUE LEAD VARIANTS = {cs_df['variant_id'].nunique()}")

# ==================== ENHANCER ENRICHMENT & L2G GENE ENRICHMENT ====================
enh = pd.read_csv(os.path.join(WS, "results", "kidney_gse195460_snatac", "clean_dual_organ_pure_epi_enhancers_hg38.csv"))
up_e = pd.read_csv(os.path.join(WS, "results", "kidney_gse195460_snatac", "verified_triple_UP_clinical_hg38.csv"))
dn_e = pd.read_csv(os.path.join(WS, "results", "kidney_gse195460_snatac", "verified_triple_DN_clinical_hg38.csv"))
id_col = enh.columns[0]
up_ids = set(up_e[up_e.columns[0]].astype(str))
dn_ids = set(dn_e[dn_e.columns[0]].astype(str))
enh["cls"] = np.where(enh[id_col].astype(str).isin(up_ids), "TRIPLE_UP", np.where(enh[id_col].astype(str).isin(dn_ids), "TRIPLE_DN", "STATIC"))
enh["acc_dec"] = pd.qcut((enh["mean_log2cpm_Liv"] + enh["mean_log2cpm_Kid"]) / 2.0, 10, labels=False, duplicates="drop")
print("ENHANCER CLASSES:", enh["cls"].value_counts().to_dict())

def cmh_or(enh_df, hit_mask, grp_a="TRIPLE_UP", grp_b="REST"):
    sub = enh_df if grp_b == "REST" else enh_df[enh_df["cls"].isin([grp_a, grp_b])]
    hm = hit_mask.loc[sub.index].values
    is_a = (sub["cls"].values == grp_a)
    num, den, obs_a, exp_a, var_a = 0.0, 0.0, 0.0, 0.0, 0.0
    for dec in sorted(sub["acc_dec"].unique()):
        m = (sub["acc_dec"].values == dec)
        a = int((is_a[m] & hm[m]).sum())
        b = int((is_a[m] & ~hm[m]).sum())
        c = int((~is_a[m] & hm[m]).sum())
        d = int((~is_a[m] & ~hm[m]).sum())
        n = a + b + c + d
        if n == 0 or (a + b) == 0 or (c + d) == 0:
            continue
        num += a * d / n
        den += b * c / n
        obs_a += a
        r1, c1 = a + b, a + c
        exp_a += r1 * c1 / n
        if n > 1:
            var_a += (r1 * (n - r1) * c1 * (n - c1)) / (n * n * (n - 1))
    cmh_or_v = (num / den) if den > 0 else np.nan
    z = (obs_a - exp_a) / np.sqrt(var_a) if var_a > 0 else 0.0
    p_cmh = float(2.0 * stats.norm.sf(abs(z)))
    # Also exact unstratified Fisher
    a_tot = int((is_a & hm).sum()); b_tot = int((is_a & ~hm).sum())
    c_tot = int((~is_a & hm).sum()); d_tot = int((~is_a & ~hm).sum())
    or_f, p_f = stats.fisher_exact([[a_tot, b_tot], [c_tot, d_tot]])
    return a_tot, a_tot + b_tot, c_tot, c_tot + d_tot, float(or_f), float(p_f), float(cmh_or_v), p_cmh

# Vectorized chromosome-level proximity matching
enrich_rows = []
for win in (0, 10_000, 25_000, 50_000):
    for grp_name in ("Visceral_Fibrosis", "Visceral_Cancer", "ALL_VISCERAL", "NonVisceral_Ctrl"):
        sub_cs = cs_df if grp_name == "ALL_VISCERAL" and False else (
            cs_df[cs_df["group"].isin(["Visceral_Fibrosis", "Visceral_Cancer"])] if grp_name == "ALL_VISCERAL" else cs_df[cs_df["group"] == grp_name]
        )
        u_vars = sub_cs[["chr", "pos"]].drop_duplicates()
        by_chr = {ch: np.sort(g["pos"].values) for ch, g in u_vars.groupby("chr")}
        hit = np.zeros(len(enh), dtype=bool)
        for ch, idxs in enh.groupby("chr").groups.items():
            vp = by_chr.get(ch)
            if vp is None or len(vp) == 0:
                continue
            st = enh.loc[idxs, "start"].values - win
            en = enh.loc[idxs, "end"].values + win
            i_lo = np.searchsorted(vp, st, side="left")
            i_hi = np.searchsorted(vp, en, side="right")
            hit[enh.index.get_indexer(idxs)] = (i_hi > i_lo)
        hm = pd.Series(hit, index=enh.index)
        a, na, c, nc, or_f, p_f, or_c, p_c = cmh_or(enh, hm, "TRIPLE_UP", "REST")
        enrich_rows.append({
            "window_bp": win, "disease_group": grp_name, "n_unique_lead_snps": len(u_vars),
            "TRIPLE_UP_hits": a, "TRIPLE_UP_pct": round(a / na * 100, 2),
            "BG_hits": c, "BG_pct": round(c / nc * 100, 2),
            "Fisher_OR": round(or_f, 3), "Fisher_p": p_f, "CMH_acc_OR": round(or_c, 3), "CMH_acc_p": p_c,
        })

edf = pd.DataFrame(enrich_rows)
edf.to_csv(os.path.join(OUT, "enhancer_12303_gwas_lead_enrichment.csv"), index=False)
print("\n=== SHARED EPITHELIAL ENHANCER (242 TRIPLE_UP vs 12,061 REST) GWAS ENRICHMENT ===")
print(edf.to_string(index=False))

# Gene-level Open Targets L2G enrichment for 58-UP & 16-DN attractor genes
attr_df = pd.read_excel(os.path.join(WS, "manuscript", "Source_Data_Nature_v3.xlsx"), sheet_name="Fig1_Attractor_74Genes")
UP58 = set(attr_df[attr_df["direction"] == "UP_58"][attr_df.columns[0]].astype(str).str.strip())
DN16 = set(attr_df[attr_df["direction"] == "DN_16"][attr_df.columns[0]].astype(str).str.strip())
BG_GENES = 19500  # protein-coding background
print("\n=== GENE-LEVEL OPENTARGETS L2G CAUSAL-GENE OVERLAP (58-UP / 16-DN) ===")
for grp_name in ("Visceral_Fibrosis", "Visceral_Cancer", "ALL_VISCERAL", "NonVisceral_Ctrl"):
    sub_cs = cs_df[cs_df["group"].isin(["Visceral_Fibrosis", "Visceral_Cancer"])] if grp_name == "ALL_VISCERAL" else cs_df[cs_df["group"] == grp_name]
    l2g_set = set(sub_cs[sub_cs["l2g_score"].fillna(0) >= 0.3]["l2g_gene"].dropna()) - {""}
    h_up = sorted(UP58 & l2g_set)
    h_dn = sorted(DN16 & l2g_set)
    or_u, p_u = stats.fisher_exact([[len(h_up), len(UP58) - len(h_up)], [len(l2g_set) - len(h_up), BG_GENES - len(UP58) - (len(l2g_set) - len(h_up))]])
    print(f"  {grp_name:18s} | total_L2G={len(l2g_set):4d} | UP58_hits={len(h_up):2d}/58 (OR={or_u:.2f}, p={p_u:.3g}) {h_up} | DN16_hits={len(h_dn):2d}/16 {h_dn}")
