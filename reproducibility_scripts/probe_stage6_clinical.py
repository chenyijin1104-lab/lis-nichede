import urllib.request

COHORTS = [
    ("Liver_MASH_F0F4", "GSE135251"),
    ("Liver_MASH_271", "GSE193084"),
    ("Kidney_CKD_Tub", "GSE30529"),
    ("Kidney_CKD_61", "GSE66494"),
    ("Kidney_CKD_41", "GSE137570"),
    ("Lung_IPF_Surv", "GSE70866"),
    ("Lung_IPF_FVC", "GSE47460"),
    ("Lung_IPF_StGeorge", "GSE32537"),
]

for lbl, gse in COHORTS:
    u = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=self&form=text&view=brief"
    txt = urllib.request.urlopen(u, timeout=20).read().decode("utf-8", errors="ignore")
    title = [l.split(" = ", 1)[1] for l in txt.splitlines() if l.startswith("!Series_title")]
    supps = [l.split(" = ", 1)[1].split("/")[-1] for l in txt.splitlines() if l.startswith("!Series_supplementary_file")]
    n_s = len([l for l in txt.splitlines() if l.startswith("!Series_sample_id")])
    # Also check series_matrix.txt.gz URL availability via HEAD
    pref = gse[:-3] + "nnn"
    m_url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{pref}/{gse}/matrix/{gse}_series_matrix.txt.gz"
    try:
        r = urllib.request.urlopen(urllib.request.Request(m_url, method="HEAD"), timeout=10)
        msz = f"{int(r.headers.get('Content-Length', 0))/1e6:.1f}MB"
    except Exception:
        msz = "MULTI/NONE"
    print(f"{lbl:18s} {gse} (n={n_s:3d}, matrix={msz:10s}): {title[0][:75] if title else ''}")
    if supps:
        print("   supps:", supps[:4])
