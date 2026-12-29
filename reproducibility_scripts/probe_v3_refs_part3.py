import glob, re, urllib.request, urllib.parse, json

for p in glob.glob(r".\scripts\*kang*") + glob.glob(r".\scripts\*stage13*"):
    txt = open(p, encoding="utf-8", errors="ignore").read()
    urls = re.findall(r"https?://[^\s'\"<>]+", txt)
    if urls:
        print(p.split("\\")[-1], "->", list(dict.fromkeys(urls))[:5])

# Check GSE289496 title/PMID on GEO SOFT quick page
try:
    with urllib.request.urlopen("https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE289496&targ=self&form=text&view=quick", timeout=15) as r:
        for line in r.read().decode("utf-8", "ignore").splitlines():
            if any(k in line for k in ("!Series_title", "!Series_pubmed_id", "!Series_contributor")):
                print("GEO289496:", line[:220])
except Exception as e:
    print("GEO ERR:", e)

# Check Kang 2024 Zenodo record 10076550 or whatever ID was in stage13 scripts via Zenodo API / OpenAlex
for k, q in [
    ("kang_2024_cancer", "Comprehensive pan-cancer single-cell spatial Kang"),
    ("kang_2024_atlas", "A pan-cancer single-cell and spatial atlas of the tumor microenvironment"),
    ("jimenez_2014", "ESCRT machinery is required for plasma membrane repair"),
    ("san_miguel_2014", "Panobinostat plus bortezomib and dexamethasone versus placebo in patients with relapsed or relapsed and refractory multiple myeloma"),
    ("guarnaccia_2018_wdr5", "Moonlighting with WDR5: A Cellular Multitasker"),
    ("di_giorgio_hdac7", "Class IIa HDACs transcriptional regulation"),
    ("di_giorgio_2015", "Class IIa HDACs: from chromatin remodelling to cancer"),
]:
    url = f"https://api.openalex.org/works?search={urllib.parse.quote(q)}&per-page=2&mailto=research@example.org"
    req = urllib.request.Request(url, headers={"User-Agent": "SciAudit/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            for h in json.loads(r.read().decode()).get("results", [])[:2]:
                fa = (h.get("authorships") or [{}])[0].get("author", {}).get("display_name", "")
                src = ((h.get("primary_location") or {}).get("source") or {}).get("display_name", "")
                print(f"[{k}] {h.get('publication_year')} | {fa} | {src} | {h.get('doi')} | {(h.get('title') or '')[:90]}")
    except Exception as e:
        print(f"[{k}] ERR: {e}")
