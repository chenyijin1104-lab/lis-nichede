import urllib.request

# 1. Test TCGA PanCanAtlas Xena GET (first 300 bytes)
print("=== 1. TCGA PANCAN ATLAS XENA DIRECT GET PROBE ===", flush=True)
xena_urls = [
    ("Pancan_Surv", "https://pancanatlas.xenahubs.net/download/Survival_SupplementalTable_S1_20171025_xena_sp"),
    ("Pancan_Expr", "https://pancanatlas.xenahubs.net/download/EB%2B%2BAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz"),
    ("Pancan_Pheno", "https://pancanatlas.xenahubs.net/download/TCGA_phenotype_denseDataOnlyDownload.tsv.gz"),
    ("GDC_Surv", "https://gdc.xenahubs.net/download/GDC-PANCAN.survival.tsv"),
]
for k, u in xena_urls:
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-255"})
        with urllib.request.urlopen(req, timeout=15) as r:
            b = r.read(256)
            print(f"  {k:15s}: HTTP {r.getcode()} | CR={r.headers.get('Content-Range')} | sample={b[:60]!r}", flush=True)
    except Exception as e:
        print(f"  {k:15s}: ERR {e}", flush=True)

# 2. Check GSE294957 (Skin Ectoderm Multiome) & GSE269412 (Liver MASH n=262) & GSE286182 (Lung IPF Multiome) GSM titles
for gse in ["GSE294957", "GSE269412", "GSE286182"]:
    u = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=gsm&form=text&view=brief"
    txt = urllib.request.urlopen(u, timeout=20).read().decode("utf-8", errors="ignore")
    gsms, cur = [], {}
    for l in txt.splitlines():
        if l.startswith("^SAMPLE"):
            if cur: gsms.append(cur)
            cur = {"gsm": l.split(" = ")[1].strip(), "title": "", "supps": []}
        elif l.startswith("!Sample_title"): cur["title"] = l.split(" = ", 1)[1].strip()
        elif l.startswith("!Sample_supplementary_file"): cur["supps"].append(l.split(" = ", 1)[1].strip().split("/")[-1])
    if cur: gsms.append(cur)
    print(f"\n=== {gse} (n_gsm={len(gsms)}) ===", flush=True)
    for g in gsms[:6]:
        print(" ", g["gsm"], "|", g["title"][:65], "|", g["supps"][:2], flush=True)
