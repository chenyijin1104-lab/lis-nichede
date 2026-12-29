import json
import urllib.request
import urllib.parse

# Query official ENCODE Portal REST API for human GRCh38 IDR-thresholded TF ChIP-seq BED narrowPeak files
# Strictly epithelial/hepatic/renal/colonic/lung human cell lines (HepG2, A549, Caco-2, HEK293/HK-2/K562)
TFS = ["FOSL1", "FOSL2", "JUN", "JUND", "JUNB", "FOS", "ATF3", "ELF3", "EHF", "RELA", "HNF4A", "FOXA2", "FOXA1", "HNF1A", "CTCF"]
BIOS = {"HepG2", "A549", "Caco-2", "HCT116", "HEK293", "HEK293T", "PC-3", "MCF-7", "liver", "kidney"}

found = []
for tf in TFS:
    q = (
        "https://www.encodeproject.org/search/?type=Experiment"
        "&assay_title=TF+ChIP-seq&status=released"
        f"&target.label={urllib.parse.quote(tf)}"
        "&replicates.library.biosample.donor.organism.scientific_name=Homo+sapiens"
        "&limit=25&format=json"
    )
    req = urllib.request.Request(q, headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"})
    try:
        data = json.loads(urllib.request.urlopen(req, timeout=25).read().decode("utf-8"))
    except Exception as e:
        print(f"ERR {tf}: {e}")
        continue
    hits = []
    for exp in data.get("@graph", []):
        bio = exp.get("biosample_summary", "")
        bterm = exp.get("biosample_ontology", {}).get("term_name", "")
        if bterm in BIOS or any(b in bio for b in ["HepG2", "A549", "Caco-2", "HCT116", "liver", "kidney"]):
            hits.append((exp["accession"], bterm or bio))
    print(f"{tf:8s}: total_exp={len(data.get('@graph', [])):2d} | epithelial/organ_hits={hits[:6]}")
    for acc, bio in hits[:4]:
        found.append({"tf": tf, "exp_acc": acc, "biosample": bio})

with open(r".\results\stage7_encode_chip_probe.json", "w") as f:
    json.dump(found, f, indent=2)
print(f"\nSaved {len(found)} ENCODE TF ChIP-seq candidate experiments.")
