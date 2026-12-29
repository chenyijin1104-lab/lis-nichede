import os, urllib.request, pandas as pd

DATA_DIR = r"./data_raw\stage16_gwas_catalog"
os.makedirs(DATA_DIR, exist_ok=True)
dst = os.path.join(DATA_DIR, "gwas_catalog_v1.0.2_associations_grch38.tsv")

if not (os.path.exists(dst) and os.path.getsize(dst) > 50_000_000):
    url = "https://ftp.ebi.ac.uk/pub/databases/gwas/releases/latest/gwas-catalog-associations_ontology-annotated.tsv"
    print("DOWNLOADING NHGRI-EBI GWAS Catalog GRCh38 TSV from EBI FTP HTTPS...")
    req = urllib.request.Request(url, headers={"User-Agent": "AcademicResearch/1.0"})
    tmp = dst + ".part"
    with urllib.request.urlopen(req, timeout=300) as resp, open(tmp, "wb") as out:
        tot = 0
        while True:
            b = resp.read(1024 * 1024)
            if not b:
                break
            out.write(b)
            tot += len(b)
    os.replace(tmp, dst)
    print(f"SAVED GWAS Catalog: {os.path.getsize(dst)/1e6:.1f} MB")
else:
    print(f"CACHED GWAS Catalog: {os.path.getsize(dst)/1e6:.1f} MB")

df = pd.read_csv(dst, sep="\t", usecols=["CHR_ID", "CHR_POS", "SNPS", "STRONGEST SNP-RISK ALLELE", "DISEASE/TRAIT", "MAPPED_TRAIT", "P-VALUE", "STUDY ACCESSION"], low_memory=False)
print("GWAS_ROWS=", len(df), "UNIQUE_TRAITS=", df["MAPPED_TRAIT"].nunique())
print(df.head(3).to_string())
