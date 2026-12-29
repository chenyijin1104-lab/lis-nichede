import urllib.request, re

def list_ftp(url):
    try:
        html = urllib.request.urlopen(url, timeout=20).read().decode("utf-8", errors="ignore")
        # Parse apache directory listing lines
        rows = re.findall(r'href="([^"]+)"[^>]*>[^<]+</a>\s+[\d-]+\s+[\d:]+\s+([0-9.]+[KMG]?|-)', html)
        return [(fn, sz) for fn, sz in rows if not fn.startswith("?") and fn != "/"]
    except Exception as e:
        return [("ERR", str(e))]

def gse_base(gse):
    pref = gse[:-3] + "nnn"
    return f"https://ftp.ncbi.nlm.nih.gov/geo/series/{pref}/{gse}/suppl/"

for gse in ("GSE325587", "GSE286184", "GSE312698", "GSE306111", "GSE250346"):
    print(f"\n=== {gse} ({gse_base(gse)}) ===")
    for fn, sz in list_ftp(gse_base(gse))[:15]:
        print(f"  {fn:65s} {sz}")

# Check individual GSM8720409 (GSE286184 kidney xenium #1) and GSM7990532 (GSE250346 lung xenium #1) for molecule transcripts.parquet!
for label, url in [
    ("GSE286184/GSM8720409 (Kidney Xenium #1)", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8720nnn/GSM8720409/suppl/"),
    ("GSE286184/GSM8720410 (Kidney Xenium #2)", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM8720nnn/GSM8720410/suppl/"),
    ("GSE250346/GSM7990532 (Lung Xenium #1)", "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7990nnn/GSM7990532/suppl/"),
]:
    print(f"\n=== {label} ===")
    for fn, sz in list_ftp(url)[:15]:
        print(f"  {fn:65s} {sz}")
