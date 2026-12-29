import urllib.request
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

TARGETS = [
    ("ORGAN3_LUNG_MULTIOME", "GSE286182"),
    ("ORGAN3_COLON_IBD_ATAC", "GSE282442"),
    ("ORGAN3_COLON_IBD_RNA", "GSE282444"),
    ("ORGAN5_SKIN_MULTIOME", "GSE294957"),
    ("ORGAN5_SKIN_SSc_SCRNA", "GSE299141"),
    ("ORGAN5_SKIN_KELOID", "GSE325137"),
    ("ORGAN6_PANCREAS_CP", "GSE165045"),
    ("PERTURB_AP1_ANTAG", "GSE347695"),
    ("PERTURB_AP1_LUNG_EPI", "GSE267599"),
    ("PERTURB_STIFF_ATAC", "GSE243753"),
    ("PERTURB_STIFF_RNA", "GSE243763"),
    ("PERTURB_TGFB_A549", "GSE351288"),
    ("SPATIAL_LIVER_MASH_31", "GSE287826"),
    ("SPATIAL_LUNG_IPF_12", "GSE285246"),
    ("SPATIAL_LUNG_IPF_5", "GSE292956"),
    ("CLIN_IBD_IFX_133", "GSE16879"),
    ("CLIN_IBD_VDZ_178", "GSE73661"),
    ("CLIN_IBD_VDZ_442", "GSE234982"),
    ("CLIN_LUNG_LGRC_582", "GSE47460"),
    ("CLIN_LIVER_271", "GSE193084"),
]

def head_mb(url):
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"}), timeout=8)
        return f"{int(r.headers.get('Content-Length', 0))/1e6:.1f}MB"
    except Exception:
        return "?"

def probe_one(tag, gse):
    u = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}&targ=self&form=text&view=brief"
    try:
        txt = urllib.request.urlopen(u, timeout=12).read().decode("utf-8", errors="ignore")
    except Exception as e:
        return f"{tag:22s} {gse}: ERR {e}"
    n_s = len([l for l in txt.splitlines() if l.startswith("!Series_sample_id")])
    supps = [l.split(" = ", 1)[1].strip() for l in txt.splitlines() if l.startswith("!Series_supplementary_file")]
    s_info = []
    for su in supps[:3]:
        hu = "https://" + su[6:] if su.startswith("ftp://") else su
        s_info.append(f"{su.split('/')[-1]}({head_mb(hu)})")
    return f"{tag:22s} {gse} (n={n_s:3d}) | supps={s_info}"

with ThreadPoolExecutor(max_workers=8) as ex:
    futs = [ex.submit(probe_one, t, g) for t, g in TARGETS]
    for f in as_completed(futs):
        print(f.result(), flush=True)

print("\n=== XENA TCGA PANCAN ATLAS MIRROR PROBE ===", flush=True)
xena_urls = [
    ("Xena_Pancan_Surv", "https://pancanatlas.xenahubs.net/download/Survival_SupplementalTable_S1_20171025_xena_sp"),
    ("Xena_Pancan_Expr", "https://pancanatlas.xenahubs.net/download/EB%2B%2BAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz"),
    ("Xena_Toil_Surv", "https://toil-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA_survival_data"),
    ("Xena_GDC_PANCAN_Surv", "https://gdc-hub.s3.us-east-1.amazonaws.com/download/GDC-PANCAN.survival.tsv"),
    ("Xena_Toil_RSEM", "https://toil-xena-hub.s3.us-east-1.amazonaws.com/download/TcgaTargetGtex_rsem_gene_tpm.gz"),
]
for k, u in xena_urls:
    print(f"  {k:22s}: {head_mb(u)}", flush=True)
