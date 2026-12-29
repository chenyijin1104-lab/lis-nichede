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

# Lightweight, fast GraphQL query (no heavy nested locus array!)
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
for tag, did, grp in DISEASES:
    sfp = os.path.join(OUT, f"studies_{tag}.json")
    sd = json.load(open(sfp, encoding="utf-8"))
    srows = (sd.get("studies") or {}).get("rows", [])
    gwas_s = [r for r in srows if str(r.get("studyType", "")).lower() == "gwas"]
    # Filter out obvious multi-trait pleiotropy composite strings like "FEV1 or IBD" when clean disease studies exist
    clean_s = [r for r in gwas_s if " or " not in str(r.get("traitFromSource", "")).lower() and "pleiotropy" not in str(r.get("traitFromSource", "")).lower()]
    use_s = clean_s if len(clean_s) >= 3 else gwas_s
    use_s.sort(key=lambda r: (r.get("nSamples") or 0), reverse=True)
    top_ids = [r["id"] for r in use_s[:10]]
    if not top_ids:
        print(f"  {tag:22s}: 0 studies")
        continue
    rows = []
    for pg in (0, 1):
        cfp = os.path.join(OUT, f"cslite_{tag}_p{pg}.json")
        if not os.path.exists(cfp):
            r = subprocess.run([
                "uv", "run", OT, "--output", cfp, "--limit", "5000", "custom-query",
                Q_CS_LITE, "--variables", json.dumps({"studyIds": top_ids, "pageIdx": pg, "pageSz": 250})
            ], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"  ERR {tag} p{pg}: {r.stderr.strip()[:220]}")
                break
        cd = json.load(open(cfp, encoding="utf-8"))
        cs = cd.get("credibleSets") or {}
        cur = cs.get("rows", [])
        rows.extend(cur)
        if len(rows) >= cs.get("count", 0) or len(cur) < 250:
            break
    print(f"  {tag:22s}: {len(top_ids)} studies -> {len(rows)} credible sets (total avail={cs.get('count', 0) if rows else 0})")
    for row in rows:
        lead = row.get("variant") or {}
        l2g = (row.get("l2GPredictions") or {}).get("rows", [])
        if lead.get("chromosome") and lead.get("position"):
            all_cs.append({
                "trait": tag, "group": grp, "disease_id": did,
                "studyId": (row.get("study") or {}).get("id", ""),
                "traitFromSource": (row.get("study") or {}).get("traitFromSource", ""),
                "studyLocusId": row.get("studyLocusId"),
                "confidence": row.get("confidence"),
                "method": row.get("finemappingMethod"),
                "chr": "chr" + str(lead["chromosome"]).replace("chr", ""),
                "pos": int(lead["position"]),
                "ref": lead.get("referenceAllele", ""),
                "alt": lead.get("alternateAllele", ""),
                "rsid": (lead.get("rsIds") or [""])[0],
                "variant_id": lead.get("id", ""),
                "p_mant": row.get("pValueMantissa"),
                "p_exp": row.get("pValueExponent"),
                "l2g_gene": l2g[0]["target"]["approvedSymbol"] if l2g else "",
                "l2g_score": l2g[0]["score"] if l2g else np.nan,
            })

df = pd.DataFrame(all_cs)
df.to_csv(os.path.join(OUT, "opentargets_13diseases_credible_sets_lite.csv"), index=False)
print(f"\nTOTAL CREDIBLE SETS = {len(df)} | UNIQUE LEAD VARIANTS = {df['variant_id'].nunique()}")
print(df.groupby(["group", "trait"]).agg(n_cs=("studyLocusId", "nunique"), n_vars=("variant_id", "nunique"), n_l2g=("l2g_gene", lambda s: (s != "").sum())).to_string())
