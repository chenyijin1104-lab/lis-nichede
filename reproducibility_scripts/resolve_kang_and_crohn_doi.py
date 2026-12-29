import json, os, time, urllib.request, urllib.parse

# 1. Resolve Zenodo 10651059 (Kang 2024) and PMID 42409960 (GSE289496)
with urllib.request.urlopen("https://zenodo.org/api/records/10651059", timeout=15) as r:
    z = json.loads(r.read().decode("utf-8"))
print("ZENODO 10651059 title:", z.get("metadata", {}).get("title"))
print("ZENODO 10651059 related_identifiers:", z.get("metadata", {}).get("related_identifiers"))
print("ZENODO 10651059 description:", (z.get("metadata", {}).get("description") or "")[:400])

with urllib.request.urlopen("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=pubmed&retmode=json&id=42409960", timeout=15) as r:
    pm = json.loads(r.read().decode("utf-8"))["result"]["42409960"]
doi_289496 = next((x["value"] for x in pm.get("articleids", []) if x.get("idtype") == "doi"), "")
print("PMID 42409960:", pm.get("pubdate"), "|", pm.get("source"), "| DOI:", doi_289496, "|", pm.get("title"))
