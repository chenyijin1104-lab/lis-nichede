import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

TARGETS = [
    ("GASTRIC_IM_13", "GSE134520"),
    ("GASTRIC_IM_29", "GSE210991"),
    ("GASTRIC_IM_4", "GSE302888"),
    ("SWISNF_LOSS_86", "GSE347898"),
    ("SWISNF_LOSS_25", "GSE301318"),
    ("LUNG_XENIUM_45", "GSE250346"),
    ("LUNG_XENIUM_46", "GSE276945"),
]

def head_mb(url):
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"}), timeout=8)
        return f"{int(r.headers.get('Content-Length', 0))/1e6:.1f}MB"
    except Exception:
        return "?"

def probe(tag, gse):
    u = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=self&form=text&view=brief"
    txt = urllib.request.urlopen(u, timeout=15).read().decode("utf-8", errors="ignore")
    supps = [l.split(" = ", 1)[1].strip() for l in txt.splitlines() if l.startswith("!Series_supplementary_file")]
    s_info = [f"{s.split('/')[-1]}({head_mb('https://' + s[6:] if s.startswith('ftp://') else s)})" for s in supps[:4]]
    return f"{tag:16s} {gse} | n_supps={len(supps)} | {s_info}"

with ThreadPoolExecutor(max_workers=7) as ex:
    for f in as_completed([ex.submit(probe, t, g) for t, g in TARGETS]):
        print(f.result(), flush=True)
