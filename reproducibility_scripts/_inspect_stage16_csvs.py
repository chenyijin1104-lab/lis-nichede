import os, pandas as pd

RES = r".\results\stage16_upgrades"
CSVS = [
    r"chembl_hdac\chembl_hdac1_11_summary.csv",
    r"depmap_opentargets\depmap_ot_panel_visceral_dependency.csv",
    r"geo_hdac_validation\geo_independent_hdac_perturb_validation.csv",
    r"opentargets_gwas\enhancer_12303_gwas_lead_enrichment.csv",
    r"opentargets_gwas\per_trait_50kb_triple_up_dn_enrichment.csv",
    r"opentargets_gwas\visceral_cancer_50kb_triple_up_loci.csv",
    r"opentargets_gwas\ag2_real_gwas_snp_cellstate_exact_v2.csv",
    r"upgrade3_spatial_benchmark\gse286184_22biopsy_xenium_nucleus_gt_benchmark.csv",
    r"upgrade3_spatial_benchmark\gse286184_22biopsy_xenium_all541genes.csv",
    r"upgrade3_spatial_benchmark\gse325587_17donor_kidney_cosmx_lis_nichede.csv",
    r"upgrade3_spatial_benchmark\gse325587_17donor_kidney_dkd_staging.csv",
    r"upgrade3_spatial_benchmark\gse312698_liver_masld_cosmx_lis_nichede.csv",
]
for rel in CSVS:
    p = os.path.join(RES, rel)
    df = pd.read_csv(p)
    print(f"\n=== {rel} ({len(df)} rows) ===")
    print("COLS:", list(df.columns))
    print(df.head(5).to_string(index=False))
