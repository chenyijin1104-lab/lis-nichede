import urllib.request

for gse in ["GSE247128", "GSE185477", "GSE292956", "GSE245620", "GSE240429", "GSE193084", "GSE180394"]:
    u = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=gsm&form=text&view=brief"
    txt = urllib.request.urlopen(u, timeout=25).read().decode("utf-8", errors="ignore")
    gsms, cur = [], {}
    for l in txt.splitlines():
        if l.startswith("^SAMPLE"):
            if cur:
                gsms.append(cur)
            cur = {"gsm": l.split(" = ")[1].strip(), "supps": []}
        elif l.startswith("!Sample_title"):
            cur["title"] = l.split(" = ", 1)[1].strip()
        elif l.startswith("!Sample_supplementary_file"):
            cur["supps"].append(l.split(" = ", 1)[1].strip().split("/")[-1])
    if cur:
        gsms.append(cur)
    print(f"=== {gse} (n_gsm={len(gsms)}) ===")
    for g in gsms[:5]:
        print(" ", g["gsm"], "|", g.get("title", "")[:65], "|", g["supps"][:3])
