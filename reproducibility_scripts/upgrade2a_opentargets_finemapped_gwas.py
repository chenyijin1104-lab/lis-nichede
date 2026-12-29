import os, json, subprocess
import numpy as np
import pandas as pd
from scipy import stats

WS = r"."
OUT = os.path.join(WS, "results", "stage16_upgrades", "opentargets_gwas")
os.makedirs(OUT, exist_ok=True)
OT = r"./archive_output"

DISEASES = [
    ("Liver_Cirrhosis", "MONDO_0005155", "Visceral_Fibrosis"),
    ("MASLD_NAFLD", "EFO_1001248", "Visceral_Fibrosis"),
    ("IPF", "EFO_0000768", "Visceral_Fibrosis"),
    ("CKD", "MONDO_0005300", "Visceral_Fibrosis"),
    ("IBD", "MONDO_0005265", "Visceral_Fibrosis"),
    ("Colorectal_Cancer", "MONDO_0024331", "Visceral_Cancer"),
    ("Lung_Adeno", "MONDO_0005061", "Visceral_Cancer"),
    ("Pancreatic_Cancer", "MONDO_0005184", "Visceral_Cancer"),
    ("Renal_Cancer", "MONDO_0005086", "Visceral_Cancer"),
    ("Liver_HCC", "MONDO_0007256", "Visceral_Cancer"),
    ("Dilated_Cardiomyopathy", "MONDO_0005021", "NonVisceral_Ctrl"),
    ("Schizophrenia", "MONDO_0005090", "NonVisceral_Ctrl"),
    ("Atopic_Eczema", "MONDO_0004980", "NonVisceral_Ctrl"),
]

Q_STUDIES = """
query getStudies($efoId: String!) {
  studies(diseaseIds: [$efoId], page: {index: 0, size: 100}) {
    count
    rows { id studyType traitFromSource nSamples publicationDate pubmedId }
  }
}
"""

Q_CS = """
query getStudyCS($studyIds: [String!]!, $pageIdx: Int!, $pageSz: Int!) {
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
      locus(page: {index: 0, size: 50}) {
        count
        rows {
          posteriorProbability
          variant { id chromosome position referenceAllele alternateAllele rsIds }
        }
      }
      l2GPredictions(page: {index: 0, size: 2}) {
        rows { score target { id approvedSymbol } }
      }
    }
  }
}
"""

all_cs_rows, all_var_rows = [], []
for tag, did, grp in DISEASES:
    sfp = os.path.join(OUT, f"studies_{tag}.json")
    if not os.path.exists(sfp):
        subprocess.run(["uv", "run", OT, "--output", sfp, "--limit", "200", "custom-query", Q_STUDIES, "--variables", json.dumps({"efoId": did})], check=True)
    sd = json.load(open(sfp, encoding="utf-8"))
    srows = (sd.get("studies") or {}).get("rows", [])
    gwas_s = [r for r in srows if str(r.get("studyType", "")).lower() == "gwas"]
    gwas_s.sort(key=lambda r: (r.get("nSamples") or 0), reverse=True)
    top_ids = [r["id"] for r in gwas_s[:12]]
    if not top_ids:
        print(f"  {tag:22s}: 0 GWAS studies")
        continue
    # Fetch up to 2 pages (1,000 credible sets) across top 12 largest studies for this disease
    rows = []
    for pg in (0, 1):
        cfp = os.path.join(OUT, f"cs_{tag}_p{pg}.json")
        if not os.path.exists(cfp):
            r = subprocess.run([
                "uv", "run", OT, "--output", cfp, "--limit", "5000", "custom-query",
                Q_CS, "--variables", json.dumps({"studyIds": top_ids, "pageIdx": pg, "pageSz": 500})
            ], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"  WARN {tag} p{pg}: {r.stderr[:250]}")
                break
        cd = json.load(open(cfp, encoding="utf-8"))
        cs = cd.get("credibleSets") or {}
        cur = cs.get("rows", [])
        rows.extend(cur)
        if len(rows) >= cs.get("count", 0) or len(cur) < 500:
            break
    print(f"  {tag:22s} ({did}): {len(top_ids)} top studies -> {len(rows)} credible sets")
    for row in rows:
        l2g = (row.get("l2GPredictions") or {}).get("rows", [])
        tg = l2g[0]["target"]["approvedSymbol"] if l2g else ""
        ts = l2g[0]["score"] if l2g else np.nan
        st_id = (row.get("study") or {}).get("id", "")
        lead = row.get("variant") or {}
        if lead.get("chromosome") and lead.get("position"):
            all_cs_rows.append({
                "trait": tag, "group": grp, "disease_id": did, "studyId": st_id,
                "studyLocusId": row.get("studyLocusId"), "confidence": row.get("confidence"),
                "chr": "chr" + str(lead["chromosome"]).replace("chr", ""), "pos": int(lead["position"]),
                "ref": lead.get("referenceAllele", ""), "alt": lead.get("alternateAllele", ""),
                "rsid": (lead.get("rsIds") or [""])[0], "variant_id": lead.get("id", ""),
                "p_mant": row.get("pValueMantissa"), "p_exp": row.get("pValueExponent"),
                "l2g_gene": tg, "l2g_score": ts,
            })
        for lv in (row.get("locus") or {}).get("rows", []):
            v = lv.get("variant") or {}
            pip = lv.get("posteriorProbability")
            if v.get("chromosome") and v.get("position") and pip is not None and float(pip) >= 0.01:
                all_var_rows.append({
                    "trait": tag, "group": grp, "studyId": st_id,
                    "studyLocusId": row.get("studyLocusId"), "confidence": row.get("confidence"),
                    "chr": "chr" + str(v["chromosome"]).replace("chr", ""), "pos": int(v["position"]),
                    "ref": v.get("referenceAllele", ""), "alt": v.get("alternateAllele", ""),
                    "rsid": (v.get("rsIds") or [""])[0], "variant_id": v.get("id", ""),
                    "pip": float(pip), "l2g_gene": tg, "l2g_score": ts,
                })

cs_df = pd.DataFrame(all_cs_rows)
var_df = pd.DataFrame(all_var_rows)
cs_df.to_csv(os.path.join(OUT, "opentargets_13diseases_lead_cs.csv"), index=False)
var_df.to_csv(os.path.join(OUT, "opentargets_13diseases_finemapped_variants_pip01.csv"), index=False)
print(f"\nSAVED TOTAL: {len(cs_df)} credible sets | {len(var_df)} fine-mapped variant rows (PIP>=0.01)")
print(var_df.groupby(["group", "trait"]).agg(n_unique_vars=("variant_id", "nunique"), n_loci=("studyLocusId", "nunique")).to_string())
