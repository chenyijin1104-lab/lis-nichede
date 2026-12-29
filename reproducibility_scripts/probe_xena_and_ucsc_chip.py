import urllib.request

urls = [
    ("TCGA_Survival", "https://tcga-pancan-atlas-hub.s3.us-east-1.amazonaws.com/download/Survival_SupplementalTable_S1_20171025_xena_sp"),
    ("TCGA_Expr_EB", "https://tcga-pancan-atlas-hub.s3.us-east-1.amazonaws.com/download/EB%2B%2BAdjustPANCAN_IlluminaHiSeq_RNASeqV2.geneExp.xena.gz"),
    ("TCGA_Pheno", "https://tcga-pancan-atlas-hub.s3.us-east-1.amazonaws.com/download/TCGA_phenotype_denseDataOnlyDownload.tsv.gz"),
    ("UCSC_ENCODE_TFBS", "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/encRegTfbsClustered/encRegTfbsClusteredWithCells.hg38.bed.gz"),
    ("ReMap2022_hg38", "https://remap.univ-amu.fr/storage/remap2022/hg38/MACS2/remap2022_nr_macs2_hg38_v1_0.bed.gz"),
]
for k, u in urls:
    try:
        r = urllib.request.urlopen(urllib.request.Request(u, method="HEAD", headers={"User-Agent": "Mozilla/5.0"}), timeout=20)
        sz = int(r.headers.get("Content-Length", "0")) / 1e6
        print(f"{k:20s}: OK {sz:8.1f} MB")
    except Exception as e:
        print(f"{k:20s}: ERR {e}")
