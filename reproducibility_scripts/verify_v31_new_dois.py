import urllib.request, urllib.parse, json, time

# Fetch exact verified DOIs for the key 2024-2026 spatial/cancer/HDAC/IPF references flagged by Seats 2 & 3!
NEW_REFS = [
    ("proseg_2025", "10.1038/s41592-025-02697-0"),       # Jones et al. Nat Methods 2025 (Proseg)
    ("resolvi_2026", "10.1038/s41592-026-03212-9"),      # ResolVI Nat Methods 2026
    ("ovrlpy_2026", "10.1038/s41587-026-03004-8"),       # ovrlpy Nat Biotechnol 2026 (3D Z-overlap doublets)
    ("youssef_2024", "10.1038/s43018-024-00839-5"),      # Youssef et al. Nat Cancer 2024 (fibrosis-to-cancer inflammatory EMT)
    ("lahm_2007_hdac", "10.1073/pnas.0706487104"),       # Lahm et al. PNAS 2007 (Class IIa HDAC catalytic impairment)
    ("bradner_2010_hdac", "10.1038/nchembio.413"),       # Bradner et al. Nat Chem Biol 2010 (HDAC isoform selectivity)
    ("panther_ipf_2012", "10.1056/nejmoa1113354"),       # Raghu et al. NEJM 2012 PANTHER-IPF (prednisone harm!)
    ("saito_2017_hdac6", "10.1172/jci.insight.90373"),   # Saito et al. JCI Insight 2017 (HDAC6 IPF/EMT)
    ("mitchel_2026", "10.1038/s41588-025-02497-4"),      # Mitchel et al. Nat Genet 2026
]

for key, doi in NEW_REFS:
    ok = False
    for src in ("crossref", "openalex"):
        try:
            if src == "crossref":
                url = f"https://api.crossref.org/works/{urllib.parse.quote(doi)}"
                req = urllib.request.Request(url, headers={"User-Agent": "SciAudit/1.0 (mailto:research@example.org)"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    m = json.loads(r.read().decode("utf-8"))["message"]
                title = ((m.get("title") or [""])[0]).strip()
                jr = (m.get("container-title") or [""])[0]
                dp = (m.get("published-print") or m.get("published-online") or m.get("issued") or {}).get("date-parts", [[0]])[0]
                fa = m.get("author", [{}])[0].get("family", "")
                print(f"OK [CR] {key:18s}: {fa} ({dp[0]}) {jr} | {title[:75]} | {doi}")
                ok = True; break
            else:
                url = f"https://api.openalex.org/works/https://doi.org/{urllib.parse.quote(doi)}?mailto=research@example.org"
                req = urllib.request.Request(url, headers={"User-Agent": "SciAudit/1.0"})
                with urllib.request.urlopen(req, timeout=15) as r:
                    w = json.loads(r.read().decode("utf-8"))
                fa = (w.get("authorships") or [{}])[0].get("author", {}).get("display_name", "")
                jr = ((w.get("primary_location") or {}).get("source") or {}).get("display_name", "")
                print(f"OK [OA] {key:18s}: {fa} ({w.get('publication_year')}) {jr} | {(w.get('title') or '')[:75]} | {doi}")
                ok = True; break
        except Exception:
            continue
    if not ok:
        print(f"MISS {key} ({doi})")
    time.sleep(0.12)
