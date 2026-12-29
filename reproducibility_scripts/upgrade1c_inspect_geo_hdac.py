import os, json, urllib.request, re

GSES = ["GSE302383", "GSE251743", "GSE250542", "GSE276560", "GSE180606", "GSE148623", "GSE286177", "GSE84405", "GSE309350", "GSE180248", "GSE302329", "GSE253744"]
OUT = r".\results\stage16_upgrades\geo_hdac_search"

details = {}
for gse in GSES:
    url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=self&form=text&view=quick"
    txt = urllib.request.urlopen(url, timeout=20).read().decode("utf-8", errors="ignore")
    title = re.findall(r"!Series_title = (.*)", txt)
    summ = " ".join(re.findall(r"!Series_summary = (.*)", txt))
    design = " ".join(re.findall(r"!Series_overall_design = (.*)", txt))
    supps = re.findall(r"!Series_supplementary_file = (.*)", txt)
    samps = re.findall(r"!Series_sample_id = (.*)", txt)
    details[gse] = {"title": title[0] if title else "", "n_samples": len(samps), "summary": summ[:350], "design": design[:350], "supps": supps}
    print(f"\n[{gse}] (n={len(samps)}) {details[gse]['title']}")
    print(f"  DESIGN: {design[:260]}")
    print(f"  SUPPS: {[os.path.basename(s.strip()) for s in supps]}")

json.dump(details, open(os.path.join(OUT, "geo_hdac_selected_metadata.json"), "w", encoding="utf-8"), indent=2)
