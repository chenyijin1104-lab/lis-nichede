import os, json, subprocess
import pandas as pd

WS = r"."
OUT = os.path.join(WS, "results", "stage16_upgrades", "chembl_hdac")
os.makedirs(OUT, exist_ok=True)
CHEMBL = r"./archive_output"

DRUGS = [
    ("Panobinostat", "PANOBINOSTAT"),
    ("Belinostat", "BELINOSTAT"),
    ("Tucidinostat", "TUCIDINOSTAT"),
    ("Ricolinostat", "RICOLINOSTAT"),
    ("Tubastatin A", "TUBASTATIN A"),
    ("RGFP966", "RGFP966"),
    ("Entinostat", "ENTINOSTAT"),
    ("Vorinostat", "VORINOSTAT"),
]

def run_chembl(args, out_file):
    cmd = ["uv", "run", CHEMBL] + args + ["--output", out_file]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("ERR:", args, r.stderr[:200])
        return {}
    return json.load(open(out_file, encoding="utf-8"))

# 1. Resolve exact ChEMBL IDs for all 8 drugs
mol_ids = {}
for label, q in DRUGS:
    fp = os.path.join(OUT, f"mol_{label.replace(' ', '_')}.json")
    d = run_chembl(["molecule", "--filter", f"pref_name__iexact={q}", "--limit", "5"], fp)
    mols = d.get("molecules", [])
    if not mols:
        d = run_chembl(["molecule", "--search", label, "--limit", "5"], fp)
        mols = d.get("molecules", [])
    cid = mols[0]["molecule_chembl_id"] if mols else None
    pname = mols[0].get("pref_name") if mols else None
    mol_ids[label] = cid
    print(f"DRUG {label:14s} -> {cid} ({pname})")

# 2. Resolve human single-protein HDAC1..HDAC11 target ChEMBL IDs via UniProt accessions
HDAC_UNIPROT = {
    "HDAC1": "Q13547", "HDAC2": "Q92769", "HDAC3": "O15379", "HDAC4": "P56524",
    "HDAC5": "Q9UQL6", "HDAC6": "Q9UBN7", "HDAC7": "Q8WUI4", "HDAC8": "Q9BY41",
    "HDAC9": "Q9UKV0", "HDAC10": "Q969S8", "HDAC11": "Q96DB2",
}
tgt_ids = {}
for g, acc in HDAC_UNIPROT.items():
    fp = os.path.join(OUT, f"tgt_{g}.json")
    d = run_chembl(["target", "--filter", f"target_components__accession={acc}", "target_type=SINGLE PROTEIN", "organism=Homo sapiens", "--limit", "5"], fp)
    tgts = d.get("targets", [])
    tid = tgts[0]["target_chembl_id"] if tgts else None
    tgt_ids[g] = tid
    print(f"TGT  {g:6s} ({acc}) -> {tid}")

# 3. Pull ALL Ki & IC50 biochemical activities for these drugs across all 11 human HDACs
tid_to_gene = {v: k for k, v in tgt_ids.items() if v}
tid_csv = ",".join(tid_to_gene.keys())
rows = []
for label, cid in mol_ids.items():
    if not cid:
        continue
    for stype in ("Ki", "IC50"):
        fp = os.path.join(OUT, f"act_{label.replace(' ', '_')}_{stype}.json")
        d = run_chembl([
            "activity", "--filter",
            f"molecule_chembl_id={cid}",
            f"target_chembl_id__in={tid_csv}",
            f"standard_type={stype}",
            "assay_type=B",
            "--normalize", "--limit", "500"
        ], fp)
        acts = d.get("activities", [])
        tot = d.get("page_meta", {}).get("total_count", len(acts))
        print(f"  {label:14s} {stype:4s}: fetched {len(acts)}/{tot}")
        for a in acts:
            val = a.get("normalized_value_nM")
            if val is None:
                continue
            rows.append({
                "drug": label,
                "molecule_chembl_id": cid,
                "hdac": tid_to_gene.get(a.get("target_chembl_id"), a.get("target_chembl_id")),
                "standard_type": stype,
                "relation": a.get("standard_relation", "="),
                "value_nM": float(val),
                "pchembl": a.get("pchembl_value"),
                "document_chembl_id": a.get("document_chembl_id"),
                "assay_chembl_id": a.get("assay_chembl_id"),
            })

raw_df = pd.DataFrame(rows)
raw_df.to_csv(os.path.join(OUT, "chembl_hdac1_11_raw_activities.csv"), index=False)

# Summarize median exact/censored nM per drug x HDAC (prioritizing Ki, fallback IC50, and reporting both!)
sum_rows = []
for (dr, hd, st), grp in raw_df.groupby(["drug", "hdac", "standard_type"]):
    eq = grp[grp["relation"].isin(["=", "~"])]
    use = eq if len(eq) > 0 else grp
    sum_rows.append({
        "drug": dr, "hdac": hd, "type": st, "n_total": len(grp), "n_exact": len(eq),
        "median_nM": float(use["value_nM"].median()),
        "iqr_lo_nM": float(use["value_nM"].quantile(0.25)),
        "iqr_hi_nM": float(use["value_nM"].quantile(0.75)),
        "all_gt": bool((grp["relation"].isin([">", ">="])).all()),
        "min_nM": float(grp["value_nM"].min()),
    })
sdf = pd.DataFrame(sum_rows)
sdf.to_csv(os.path.join(OUT, "chembl_hdac1_11_summary.csv"), index=False)

# Compact pivot (Ki preferred, IC50 shown separately)
for st in ("Ki", "IC50"):
    sub = sdf[sdf["type"] == st]
    if not sub.empty:
        piv = sub.pivot(index="drug", columns="hdac", values="median_nM")
        cols = [f"HDAC{i}" for i in range(1, 12) if f"HDAC{i}" in piv.columns]
        print(f"\n=== ChEMBL MEDIAN {st} (nM) ACROSS HUMAN HDAC1-11 ===")
        print(piv[cols].round(1).to_string())
