import urllib.request, urllib.parse, json

for k, q in [
    ("bradner_2010", "Chemical phylogenetics of histone deacetylases"),
    ("saito_2017_hdac6", "Histone deacetylase 6 is a therapeutic target for idiopathic pulmonary fibrosis Saito"),
    ("moorman_2025", "Progressive plasticity during colorectal cancer metastasis Moorman Nature"),
]:
    url = f"https://api.openalex.org/works?search={urllib.parse.quote(q)}&per-page=2&mailto=research@example.org"
    req = urllib.request.Request(url, headers={"User-Agent": "SciAudit/1.0"})
    with urllib.request.urlopen(req, timeout=15) as r:
        for h in json.loads(r.read().decode()).get("results", [])[:2]:
            fa = (h.get("authorships") or [{}])[0].get("author", {}).get("display_name", "")
            jr = ((h.get("primary_location") or {}).get("source") or {}).get("display_name", "")
            print(f"[{k}] {h.get('publication_year')} | {fa} | {jr} | {h.get('doi')} | {(h.get('title') or '')[:80]}")
