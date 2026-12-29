import os, json, urllib.request, urllib.parse

OUT = r".\results\stage16_upgrades\geo_hdac_search"
os.makedirs(OUT, exist_ok=True)

queries = {
    "ricolinostat_acy1215": '("Ricolinostat"[All Fields] OR "ACY-1215"[All Fields] OR "ACY1215"[All Fields]) AND "Homo sapiens"[Organism] AND ("Expression profiling by high throughput sequencing"[DataSet Type] OR "Expression profiling by array"[DataSet Type])',
    "tubastatin_nexturastat": '("Tubastatin"[All Fields] OR "Nexturastat"[All Fields] OR "Citarinostat"[All Fields]) AND "Homo sapiens"[Organism] AND ("Expression profiling by high throughput sequencing"[DataSet Type] OR "Expression profiling by array"[DataSet Type])',
    "rgfp966_hdac3i": '("RGFP966"[All Fields] OR "RGFP-966"[All Fields] OR "HDAC3 inhibitor"[All Fields]) AND "Homo sapiens"[Organism] AND ("Expression profiling by high throughput sequencing"[DataSet Type] OR "Expression profiling by array"[DataSet Type])',
    "hdac6_ko_kd": '("HDAC6"[Title] AND ("knockdown"[All Fields] OR "knockout"[All Fields] OR "shRNA"[All Fields] OR "siRNA"[All Fields] OR "CRISPR"[All Fields])) AND "Homo sapiens"[Organism] AND "Expression profiling by high throughput sequencing"[DataSet Type]',
    "hdac3_ko_kd": '("HDAC3"[Title] AND ("knockdown"[All Fields] OR "knockout"[All Fields] OR "shRNA"[All Fields] OR "siRNA"[All Fields] OR "CRISPR"[All Fields])) AND "Homo sapiens"[Organism] AND "Expression profiling by high throughput sequencing"[DataSet Type]',
    "hdac7_ko_kd": '("HDAC7"[Title] AND ("knockdown"[All Fields] OR "knockout"[All Fields] OR "shRNA"[All Fields] OR "siRNA"[All Fields] OR "CRISPR"[All Fields])) AND "Homo sapiens"[Organism] AND "Expression profiling by high throughput sequencing"[DataSet Type]',
}

all_hits = {}
for k, q in queries.items():
    u = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urllib.parse.urlencode({"db": "gds", "term": q, "retmax": 25, "retmode": "json"})
    ids = json.loads(urllib.request.urlopen(u, timeout=20).read().decode("utf-8")).get("esearchresult", {}).get("idlist", [])
    items = []
    if ids:
        u2 = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?" + urllib.parse.urlencode({"db": "gds", "id": ",".join(ids), "retmode": "json"})
        s = json.loads(urllib.request.urlopen(u2, timeout=20).read().decode("utf-8")).get("result", {})
        for i in ids:
            rec = s.get(i, {})
            if rec.get("entrytype") == "GSE":
                items.append({
                    "gse": rec.get("accession"),
                    "n_samples": rec.get("n_samples"),
                    "suppfile": rec.get("suppfile"),
                    "title": rec.get("title"),
                    "summary": (rec.get("summary") or "")[:240],
                })
    all_hits[k] = items
    print(f"\n=== {k} ({len(items)} GSEs) ===")
    for it in items[:10]:
        print(f"  {it['gse']} (n={it['n_samples']}, supp={it['suppfile']}): {it['title'][:100]}")

json.dump(all_hits, open(os.path.join(OUT, "geo_hdac_candidates.json"), "w", encoding="utf-8"), indent=2)
