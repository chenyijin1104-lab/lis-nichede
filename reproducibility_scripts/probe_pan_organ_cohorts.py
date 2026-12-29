import os
import json
import urllib.request
import urllib.parse

OUT_DIR = r".\results"
os.makedirs(OUT_DIR, exist_ok=True)

def fetch_json(url, timeout=25):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))

def head_mb(url):
    u = url.replace("ftp://ftp.ncbi.nlm.nih.gov", "https://ftp.ncbi.nlm.nih.gov")
    try:
        req = urllib.request.Request(u, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            return round(int(r.headers.get("Content-Length", 0)) / 1e6, 1)
    except Exception as e:
        return f"ERR:{e}"

def inspect_gse(gse):
    u = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=self&form=text&view=quick"
    try:
        txt = urllib.request.urlopen(u, timeout=20).read().decode("utf-8", errors="replace")
    except Exception as e:
        return {"gse": gse, "err": str(e)}
    title = next((l.split("= ", 1)[1].strip() for l in txt.splitlines() if l.startswith("!Series_title =")), "")
    status = next((l.split("= ", 1)[1].strip() for l in txt.splitlines() if l.startswith("!Series_status =")), "")
    pmids = [l.split("= ", 1)[1].strip() for l in txt.splitlines() if l.startswith("!Series_pubmed_id =")]
    n_gsm = sum(1 for l in txt.splitlines() if l.startswith("!Series_sample_id ="))
    supps = [l.split("= ", 1)[1].strip() for l in txt.splitlines() if l.startswith("!Series_supplementary_file =")]
    supp_info = []
    for s in supps[:6]:
        if s and s != "NONE":
            supp_info.append({"file": s.split("/")[-1], "mb": head_mb(s), "url": s})
    return {"gse": gse, "n_gsm": n_gsm, "status": status, "pmids": pmids, "title": title[:120], "supps": supp_info}

# Curated landmark human multi-etiology solid-organ snRNA-seq & Multiome cohorts + live GEO search for 2023-2026 Multiome/snRNA
known_candidates = {
    "KIDNEY": ["GSE183276", "GSE183277", "GSE195460", "GSE211785", "GSE151302", "GSE131882", "GSE202109", "GSE209781"],
    "HEART":  ["GSE183852", "GSE218392", "GSE191120", "GSE145154", "GSE161470", "GSE226314"],
    "LUNG":   ["GSE135893", "GSE136831", "GSE122960", "GSE171524", "GSE227136", "GSE190889"],
}

report = {}
for organ, gses in known_candidates.items():
    print(f"\n=== {organ} CANDIDATE HUMAN COHORTS ===", flush=True)
    report[organ] = []
    for gse in gses:
        info = inspect_gse(gse)
        report[organ].append(info)
        if "err" in info:
            print(f"  {gse}: ERR {info['err']}", flush=True)
            continue
        s_str = ", ".join([f"{x['file']}({x['mb']}MB)" for x in info["supps"][:3]])
        print(f"  {gse} | n={info['n_gsm']:3d} | PMID={info['pmids']} | {info['title'][:75]} | {s_str}", flush=True)

# Also run live GEO DataSets search for 2024-2026 human kidney/heart/lung Multiome (snRNA+snATAC) or multi-etiology snRNA!
print("\n=== LIVE GEO SEARCH: 2024-2026 HUMAN KIDNEY / HEART / LUNG MULTIOME & FIBROSIS snRNA ===", flush=True)
live_queries = {
    "KIDNEY_MULTIOME": 'Homo sapiens[orgn] AND kidney[tiab] AND (multiome[tiab] OR "snATAC"[tiab] OR "chronic kidney disease"[tiab]) AND ("single nucleus"[tiab] OR "snRNA"[tiab]) AND 2023:2026[pdat]',
    "HEART_MULTIOME":  'Homo sapiens[orgn] AND (cardiomyopathy[tiab] OR "heart failure"[tiab]) AND (multiome[tiab] OR "snATAC"[tiab] OR "single nucleus"[tiab]) AND 2023:2026[pdat]',
    "LUNG_MULTIOME":   'Homo sapiens[orgn] AND ("pulmonary fibrosis"[tiab] OR IPF[tiab] OR COPD[tiab]) AND (multiome[tiab] OR "snATAC"[tiab] OR "single nucleus"[tiab]) AND 2023:2026[pdat]',
}
live_hits = {}
for lbl, q in live_queries.items():
    u = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=gds&retmode=json&retmax=10&term=" + urllib.parse.quote(q + " AND gse[etyp]")
    ids = fetch_json(u).get("esearchresult", {}).get("idlist", [])
    live_hits[lbl] = []
    if ids:
        su = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=gds&retmode=json&id={','.join(ids)}"
        sd = fetch_json(su).get("result", {})
        print(f"\n  [{lbl}] ({len(ids)} hits):", flush=True)
        for gid in ids:
            rec = sd.get(str(gid), {})
            acc = rec.get("accession", "")
            if acc.startswith("GSE"):
                n = rec.get("n_samples", 0)
                t = rec.get("title", "")[:100]
                pdat = rec.get("pdat", "")
                live_hits[lbl].append({"gse": acc, "n": n, "pdat": pdat, "title": t})
                print(f"    {acc} | n={n:3d} | {pdat} | {t}", flush=True)

report["live_search"] = live_hits
with open(os.path.join(OUT_DIR, "pan_organ_geo_probe.json"), "w", encoding="utf-8") as fh:
    json.dump(report, fh, indent=2)
print("\nSaved pan_organ_geo_probe.json", flush=True)
