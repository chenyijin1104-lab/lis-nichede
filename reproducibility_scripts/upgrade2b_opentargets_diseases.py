import os, json, subprocess

OUT = r".\results\stage16_upgrades\opentargets_gwas"
os.makedirs(OUT, exist_ok=True)
OT = r"./archive_output"

DISEASES = [
    "liver cirrhosis", "idiopathic pulmonary fibrosis", "chronic kidney disease",
    "inflammatory bowel disease", "colorectal carcinoma", "lung adenocarcinoma",
    "pancreatic ductal adenocarcinoma", "renal cell carcinoma", "hepatocellular carcinoma",
    "dilated cardiomyopathy", "schizophrenia", "atopic eczema"
]

found = {}
for dname in DISEASES:
    fp = os.path.join(OUT, f"search_{dname.replace(' ', '_')}.json")
    subprocess.run(["uv", "run", OT, "--output", fp, "--limit", "5", "search-disease", dname], capture_output=True, text=True)
    if os.path.exists(fp):
        data = json.load(open(fp, encoding="utf-8"))
        hits = data.get("data", {}).get("search", {}).get("hits", []) if isinstance(data, dict) else []
        top = [(h.get("id"), h.get("name")) for h in hits[:3]]
        found[dname] = top
        print(f"{dname:34s} -> {top[:2]}")

json.dump(found, open(os.path.join(OUT, "disease_ids.json"), "w", encoding="utf-8"), indent=2)
