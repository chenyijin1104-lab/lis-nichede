import os, json, subprocess
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
OUT = os.path.join(WS, "results", "stage16_upgrades", "opentargets_gwas")
OT = r"./archive_output"

# 1. Load 19-trait credible sets + restore the 201 IPF credible sets from cslite_IPF_p0.json
cs_df = pd.read_csv(os.path.join(OUT, "opentargets_19traits_credible_sets_full.csv"))
ipf_p0 = os.path.join(OUT, "cslite_IPF_p0.json")
if os.path.exists(ipf_p0) and (cs_df["trait"] == "IPF").sum() == 0:
    cd = json.load(open(ipf_p0, encoding="utf-8"))
    ipf_rows = []
    for row in (cd.get("credibleSets") or {}).get("rows", []):
        lead = row.get("variant") or {}
        l2g = (row.get("l2GPredictions") or {}).get("rows", [])
        if lead.get("chromosome") and lead.get("position"):
            ipf_rows.append({
                "trait": "IPF", "group": "Visceral_Fibrosis", "disease_id": "EFO_0000768",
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
    cs_df = pd.concat([cs_df, pd.DataFrame(ipf_rows)], ignore_index=True).drop_duplicates(subset=["trait", "studyLocusId"])
    cs_df.to_csv(os.path.join(OUT, "opentargets_19traits_credible_sets_with_ipf.csv"), index=False)
    print(f"RESTORED {len(ipf_rows)} IPF credible sets -> TOTAL = {len(cs_df)}")

# 2. Load 12,303 shared enhancers (242 TRIPLE_UP, 1,023 TRIPLE_DN, 11,038 STATIC)
enh = pd.read_csv(os.path.join(WS, "results", "kidney_gse195460_snatac", "clean_dual_organ_pure_epi_enhancers_hg38.csv"))
up_e = pd.read_csv(os.path.join(WS, "results", "kidney_gse195460_snatac", "verified_triple_UP_clinical_hg38.csv"))
dn_e = pd.read_csv(os.path.join(WS, "results", "kidney_gse195460_snatac", "verified_triple_DN_clinical_hg38.csv"))
id_col = enh.columns[0]
up_ids, dn_ids = set(up_e[up_e.columns[0]].astype(str)), set(dn_e[dn_e.columns[0]].astype(str))
enh["cls"] = np.where(enh[id_col].astype(str).isin(up_ids), "TRIPLE_UP", np.where(enh[id_col].astype(str).isin(dn_ids), "TRIPLE_DN", "STATIC"))
enh["acc_dec"] = pd.qcut((enh["mean_log2cpm_Liv"] + enh["mean_log2cpm_Kid"]) / 2.0, 10, labels=False, duplicates="drop")

def cmh_test(enh_df, hm, target_cls):
    is_a = (enh_df["cls"].values == target_cls)
    h = hm.values
    num = den = obs_a = exp_a = var_a = 0.0
    for dec in sorted(enh_df["acc_dec"].unique()):
        m = (enh_df["acc_dec"].values == dec)
        a, b = int((is_a[m] & h[m]).sum()), int((is_a[m] & ~h[m]).sum())
        c, d = int((~is_a[m] & h[m]).sum()), int((~is_a[m] & ~h[m]).sum())
        n = a + b + c + d
        if n == 0 or (a + b) == 0 or (c + d) == 0: continue
        num += a * d / n; den += b * c / n; obs_a += a
        r1, c1 = a + b, a + c; exp_a += r1 * c1 / n
        if n > 1: var_a += (r1 * (n - r1) * c1 * (n - c1)) / (n * n * (n - 1))
    cmh_or_v = (num / den) if den > 0 else np.nan
    z = (obs_a - exp_a) / np.sqrt(var_a) if var_a > 0 else 0.0
    p_cmh = float(2.0 * stats.norm.sf(abs(z)))
    a_t, b_t, c_t, d_t = int((is_a & h).sum()), int((is_a & ~h).sum()), int((~is_a & h).sum()), int((~is_a & ~h).sum())
    or_f, p_f = stats.fisher_exact([[a_t, b_t], [c_t, d_t]])
    return a_t, a_t + b_t, c_t, c_t + d_t, float(or_f), float(p_f), float(cmh_or_v), p_cmh

# Per-trait & per-group enrichment at +/- 50 kb for BOTH TRIPLE_UP and TRIPLE_DN
per_rows = []
for t_cls in ("TRIPLE_UP", "TRIPLE_DN"):
    for tr in sorted(cs_df["trait"].unique()) + ["GROUP:Visceral_Fibrosis", "GROUP:Visceral_Cancer", "GROUP:NonVisceral_Ctrl"]:
        if tr.startswith("GROUP:"):
            sub = cs_df[cs_df["group"] == tr.split(":")[1]]
            grp = tr.split(":")[1]
        else:
            sub = cs_df[cs_df["trait"] == tr]
            grp = sub["group"].iloc[0]
        uv = sub[["chr", "pos"]].drop_duplicates()
        by_c = {ch: np.sort(g["pos"].values) for ch, g in uv.groupby("chr")}
        hit = np.zeros(len(enh), dtype=bool)
        for ch, idxs in enh.groupby("chr").groups.items():
            vp = by_c.get(ch)
            if vp is None: continue
            lo = np.searchsorted(vp, enh.loc[idxs, "start"].values - 50_000, side="left")
            hi = np.searchsorted(vp, enh.loc[idxs, "end"].values + 50_000, side="right")
            hit[enh.index.get_indexer(idxs)] = (hi > lo)
        a, na, c, nc, or_f, p_f, or_c, p_c = cmh_test(enh, pd.Series(hit, index=enh.index), t_cls)
        per_rows.append({"enh_cls": t_cls, "group": grp, "trait": tr, "n_snps": len(uv), "hits": a, "pct": round(a/na*100, 2), "bg_pct": round(c/nc*100, 2), "Fisher_OR": round(or_f, 2), "Fisher_p": p_f, "CMH_OR": round(or_c, 2), "CMH_p": p_c})

pdf = pd.DataFrame(per_rows)
pdf.to_csv(os.path.join(OUT, "per_trait_50kb_triple_up_dn_enrichment.csv"), index=False)
print("\n=== PER-TRAIT +/-50kb ENRICHMENT ON TRIPLE_UP (242) AND TRIPLE_DN (1,023) ===")
for tc in ("TRIPLE_UP", "TRIPLE_DN"):
    print(f"\n--- {tc} ---")
    sub_p = pdf[pdf["enh_cls"] == tc].sort_values("CMH_p")
    print(sub_p[["group", "trait", "n_snps", "hits", "pct", "bg_pct", "CMH_OR", "CMH_p", "Fisher_p"]].head(14).to_string(index=False))

# 3. Find ALL Visceral (Fibrosis + Cancer) credible sets within +/- 150 kb of ANY 242 TRIPLE_UP enhancer, then pull FULL fine-mapped locus variants!
up_enh = enh[enh["cls"] == "TRIPLE_UP"].copy()
vis_cs = cs_df[cs_df["group"].isin(["Visceral_Fibrosis", "Visceral_Cancer"])].copy()
cand_slids = set()
cand_map = {}
for _, r in vis_cs.iterrows():
    sub_e = up_enh[(up_enh["chr"] == r["chr"]) & (up_enh["start"] - 150_000 <= r["pos"]) & (up_enh["end"] + 150_000 >= r["pos"])]
    if not sub_e.empty:
        slid = r["studyLocusId"]
        cand_slids.add(slid)
        cand_map[slid] = (r["trait"], r["group"], r["l2g_gene"], r["l2g_score"], r["confidence"])

print(f"\nCANDIDATE VISCERAL CREDIBLE SETS WITHIN +/-150kb OF 242 TRIPLE_UP ENHANCERS: {len(cand_slids)}")

Q_LOCUS = """
query getLocus($slid: String!) {
  credibleSet(studyLocusId: $slid) {
    studyLocusId
    confidence
    finemappingMethod
    study { id traitFromSource }
    locus(page: {index: 0, size: 100}) {
      count
      rows {
        posteriorProbability
        pValueMantissa
        pValueExponent
        beta
        variant { id chromosome position referenceAllele alternateAllele rsIds }
      }
    }
    l2GPredictions(page: {index: 0, size: 2}) {
      rows { score target { id approvedSymbol } }
    }
  }
}
"""

exact_hits = []
for idx, slid in enumerate(sorted(cand_slids)):
    fp = os.path.join(OUT, f"locus_{slid}.json")
    if not os.path.exists(fp):
        r = subprocess.run(["uv", "run", OT, "--output", fp, "--limit", "500", "custom-query", Q_LOCUS, "--variables", json.dumps({"slid": slid})], capture_output=True, text=True)
        if r.returncode != 0:
            continue
    d = json.load(open(fp, encoding="utf-8")).get("credibleSet") or {}
    l2g = (d.get("l2GPredictions") or {}).get("rows", [])
    lgene = l2g[0]["target"]["approvedSymbol"] if l2g else cand_map[slid][2]
    lscore = l2g[0]["score"] if l2g else cand_map[slid][3]
    tr, grp, _, _, conf = cand_map[slid]
    for lv in (d.get("locus") or {}).get("rows", []):
        v = lv.get("variant") or {}
        if not v.get("chromosome") or not v.get("position"): continue
        ch = "chr" + str(v["chromosome"]).replace("chr", "")
        pos = int(v["position"])
        pip = float(lv.get("posteriorProbability") or 0.0)
        # Check EXACT overlap (0 bp) and +/- 500 bp summit proximity inside 242 TRIPLE_UP enhancers
        ov = up_enh[(up_enh["chr"] == ch) & (up_enh["start"] - 500 <= pos) & (up_enh["end"] + 500 >= pos)]
        for _, er in ov.iterrows():
            inside = (er["start"] <= pos <= er["end"])
            exact_hits.append({
                "trait": tr, "group": grp, "studyId": (d.get("study") or {}).get("id", ""),
                "studyLocusId": slid, "confidence": d.get("confidence", conf),
                "enhancer_id": er[id_col], "enh_gene": er["gene"], "enh_start": int(er["start"]), "enh_end": int(er["end"]),
                "enh_lfc_MASH": float(er["lfc_Liv_MASH"]), "enh_lfc_ALD": float(er["lfc_Liv_ALD_AC"]), "enh_lfc_DN": float(er["lfc_Kid_DN_PT"]),
                "inside_peak": inside, "dist_to_peak_center": abs(pos - (int(er["start"]) + int(er["end"])) // 2),
                "variant_id": v["id"], "rsid": (v.get("rsIds") or [""])[0],
                "chr": ch, "pos": pos, "ref": v.get("referenceAllele", ""), "alt": v.get("alternateAllele", ""),
                "pip": pip, "beta": lv.get("beta"), "p_mant": lv.get("pValueMantissa"), "p_exp": lv.get("pValueExponent"),
                "l2g_gene": lgene, "l2g_score": lscore,
            })

eh_df = pd.DataFrame(exact_hits)
if not eh_df.empty:
    eh_df = eh_df.sort_values(["inside_peak", "pip"], ascending=[False, False])
eh_df.to_csv(os.path.join(OUT, "finemapped_visceral_snps_in_triple_up_enhancers.csv"), index=False)
print(f"\n=== FINE-MAPPED VISCERAL DISEASE SNPs INSIDE (+/-500bp) 242 TRIPLE_UP ENHANCERS: {len(eh_df)} rows ({eh_df['variant_id'].nunique() if not eh_df.empty else 0} unique variants) ===")
if not eh_df.empty:
    print(eh_df[["trait", "group", "inside_peak", "variant_id", "rsid", "pip", "enh_gene", "l2g_gene", "l2g_score", "enh_lfc_MASH", "enh_lfc_DN"]].drop_duplicates(subset=["trait", "variant_id"]).head(30).to_string(index=False))
