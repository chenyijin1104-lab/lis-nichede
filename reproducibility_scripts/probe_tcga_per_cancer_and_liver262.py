import urllib.request, json

# 1. Check GDC Data Portal / UCSC Xena per-cancer TCGA epithelial cohorts & GSE269412 Liver MASH (n=262)
urls = [
    ("GSE269412_Liver262", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE269nnn/GSE269412/suppl/GSE269412_DRX0FLO_rnaseq_count_mat.txt.gz"),
    ("GSE269412_Matrix", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE269nnn/GSE269412/matrix/GSE269412_series_matrix.txt.gz"),
    ("Xena_GDC_LIHC", "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-LIHC.star_tpm.tsv.gz"),
    ("Xena_GDC_KIRC", "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-KIRC.star_tpm.tsv.gz"),
    ("Xena_GDC_LUAD", "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-LUAD.star_tpm.tsv.gz"),
    ("Xena_GDC_COAD", "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-COAD.star_tpm.tsv.gz"),
    ("Xena_GDC_PAAD", "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-PAAD.star_tpm.tsv.gz"),
    ("Xena_GDC_LUSC", "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-LUSC.star_tpm.tsv.gz"),
    ("Xena_GDC_BRCA", "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-BRCA.star_tpm.tsv.gz"),
    ("Xena_GDC_HNSC", "https://gdc-hub.s3.us-east-1.amazonaws.com/download/TCGA-HNSC.star_tpm.tsv.gz"),
    ("Xena_TCGA_LIHC_hub", "https://tcga-xena-hub.s3.us-east-1.amazonaws.com/download/TCGA.LIHC.sampleMap%2FHiSeqV2.gz"),
    ("Xena_GDC_xenahub_LIHC", "https://gdc.xenahubs.net/download/TCGA-LIHC.star_tpm.tsv.gz"),
    ("Xena_TCGA_xenahub_LIHC", "https://tcga.xenahubs.net/download/TCGA.LIHC.sampleMap%2FHiSeqV2.gz"),
]
for k, u in urls:
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-127"})
        with urllib.request.urlopen(req, timeout=12) as r:
            print(f"  {k:24s}: HTTP {r.getcode()} | CR={r.headers.get('Content-Range')}")
    except Exception as e:
        print(f"  {k:24s}: ERR {e}")
