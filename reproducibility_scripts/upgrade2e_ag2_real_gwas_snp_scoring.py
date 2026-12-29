import os, pathlib, time
import anndata as ad
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from alphagenome.data import genome
from alphagenome.models.v2 import dna_client, gene_counts_condition, variant_scorers

WS = r"."
RES_LIV = r"./archive_output"
OUT = os.path.join(WS, "results", "stage16_upgrades", "opentargets_gwas")
IN_CSV = os.path.join(OUT, "priority_gwas_snps_for_eqtl_and_ag2.csv")
OUT_CSV = os.path.join(OUT, "ag2_real_gwas_snp_cellstate_exact_v2.csv")

kid_hpt = ad.read_h5ad(os.path.join(WS, "results", "ag2_kidney", "Kidney_Healthy_PT.h5ad"))
kid_apt = ad.read_h5ad(os.path.join(WS, "results", "ag2_kidney", "Kidney_Adaptive_aPT.h5ad"))
liv_norm = ad.read_h5ad(os.path.join(RES_LIV, "ag2_states", "NORMAL_CoreHep.h5ad"))
liv_c6 = ad.read_h5ad(os.path.join(RES_LIV, "ag2_states", "NASH_HepC6.h5ad"))
for a in (kid_hpt, kid_apt, liv_norm, liv_c6):
    a.var_names = [gene_counts_condition.clean_gene_id(str(g)) for g in a.var_names]

load_dotenv(pathlib.Path.home() / ".env")
key = os.environ.get("ALPHAGENOME_API_KEY") or os.environ.get("ALPHA_GENOME_API_KEY")
client = dna_client.create(api_key=key, timeout=60.0)

SCS = [
    variant_scorers.CenterMaskScorer(requested_output=dna_client.OutputType.SC_ATAC, width=1201, aggregation_type=variant_scorers.AggregationType.DIFF_LOG2_SUM),
    variant_scorers.CenterMaskScorer(requested_output=dna_client.OutputType.SC_ATAC, width=1201, aggregation_type=variant_scorers.AggregationType.ACTIVE_SUM),
    variant_scorers.GeneMaskLFCScorer(requested_output=dna_client.OutputType.SC_GENE_EXPRESSION_DENOISED, aggregation_type=variant_scorers.AggregationType.DIFF_SUM),
    variant_scorers.CenterMaskScorer(requested_output=dna_client.OutputType.CHIP_TF, width=501, aggregation_type=variant_scorers.AggregationType.DIFF_LOG2_SUM),
]
AP1_TFS = {"JUN", "JUND", "JUNB", "FOS", "FOSL1", "FOSL2", "ATF3", "BATF"}

def score_retry(iv, var, s_ad, sname):
    global client
    for att in range(4):
        try:
            return client.score_variant(interval=iv, variant=var, cell_conditioning=s_ad, cell_condition_name=sname, variant_scorers=SCS)
        except Exception as e:
            time.sleep(2 * (att + 1))
            client = dna_client.create(api_key=key, timeout=60.0)
            if att == 3:
                raise e

cand = pd.read_csv(IN_CSV)
cand = cand[(cand["ref"].astype(str).str.len() <= 5) & (cand["alt"].astype(str).str.len() <= 5)].drop_duplicates(subset=["variant_id"]).reset_index(drop=True)
print(f"SCORING {len(cand)} REAL HUMAN GWAS SNPs (EXACT DIFF_LOG2_SUM + EXPR + CHIP_TF)...")

STATES = [("Liv_Norm", liv_norm), ("Liv_C6", liv_c6), ("Kid_HPT", kid_hpt), ("Kid_aPT", kid_apt)]
rows = []
for idx, r in cand.iterrows():
    ch, pos, ref, alt = str(r["chr"]), int(r["pos"]), str(r["ref"]), str(r["alt"])
    var = genome.Variant(chromosome=ch, position=pos, reference_bases=ref, alternate_bases=alt)
    iv = var.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
    target_g = str(r["l2g_gene"]) if pd.notna(r["l2g_gene"]) and str(r["l2g_gene"]) != "" else str(r["enh_gene"])
    rec = {
        "panel": r["panel"], "trait": r["trait"], "variant_id": r["variant_id"], "rsid": r["rsid"],
        "chr": ch, "pos": pos, "ref": ref, "alt": alt, "pip": r["pip"],
        "enh_gene": r["enh_gene"], "l2g_gene": target_g, "l2g_score": r["l2g_score"],
    }
    for sname, s_ad in STATES:
        try:
            s_diff, s_act, s_exp, s_tf = score_retry(iv, var, s_ad, sname)
            rec[f"{sname}_ATAC_diff"] = float(np.mean(s_diff.X))
            rec[f"{sname}_ATAC_active"] = float(np.mean(s_act.X))
            # Expression
            ev = np.asarray(s_exp.X, dtype=np.float64).ravel()
            gnames = s_exp.obs["gene_name"].astype(str).values if (s_exp.obs is not None and "gene_name" in s_exp.obs.columns) else np.array([])
            top_i = int(np.argmax(np.abs(ev))) if len(ev) else -1
            rec[f"{sname}_Expr_TopGene"] = str(gnames[top_i]) if (top_i >= 0 and len(gnames) > top_i) else ""
            rec[f"{sname}_Expr_TopLFC"] = float(ev[top_i]) if top_i >= 0 else np.nan
            if len(gnames) > 0 and (gnames == target_g).any():
                sv = ev[gnames == target_g]
                rec[f"{sname}_Expr_L2G"] = float(sv[np.argmax(np.abs(sv))])
            else:
                rec[f"{sname}_Expr_L2G"] = np.nan
            # Top perturbed TF & max AP-1 TF delta
            tfv = np.asarray(s_tf.X, dtype=np.float64).ravel()
            tfs = s_tf.var["transcription_factor"].astype(str).values if "transcription_factor" in s_tf.var.columns else np.array([])
            if len(tfv) and len(tfs) == len(tfv):
                ti = int(np.argmax(np.abs(tfv)))
                rec[f"{sname}_TopTF"] = f"{tfs[ti]}({tfv[ti]:+.3f})"
                ap_m = np.isin(tfs, list(AP1_TFS))
                if ap_m.any():
                    apv = tfv[ap_m]
                    rec[f"{sname}_AP1_maxTF"] = float(apv[np.argmax(np.abs(apv))])
        except Exception as e:
            print(f"  WARN {r['rsid']} {sname}: {str(e)[:120]}")
    rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"  [{len(rows):2d}/{len(cand)}] {str(r['rsid']):12s} | {r['trait'][:15]:15s} | L2G={target_g:8s} | Liv_dATAC: N={rec.get('Liv_Norm_ATAC_diff',np.nan):+.3f} C6={rec.get('Liv_C6_ATAC_diff',np.nan):+.3f} | Kid_dATAC: H={rec.get('Kid_HPT_ATAC_diff',np.nan):+.3f} aPT={rec.get('Kid_aPT_ATAC_diff',np.nan):+.3f} | L2G_Expr(C6)={rec.get('Liv_C6_Expr_L2G',np.nan):+.3f} | TF={rec.get('Liv_C6_TopTF','')}")

df_out = pd.DataFrame(rows)
print("\n=== TOP REAL HUMAN GWAS VARIANTS BY |SC_ATAC DIFF_LOG2_SUM| IN FAILED-REPAIR STATES ===")
df_out["max_abs_dATAC"] = df_out[["Liv_C6_ATAC_diff", "Kid_aPT_ATAC_diff"]].abs().max(axis=1)
print(df_out.sort_values("max_abs_dATAC", ascending=False)[["panel", "trait", "rsid", "l2g_gene", "Liv_Norm_ATAC_diff", "Liv_C6_ATAC_diff", "Kid_HPT_ATAC_diff", "Kid_aPT_ATAC_diff", "Liv_C6_Expr_L2G", "Liv_C6_Expr_TopGene", "Liv_C6_Expr_TopLFC", "Liv_C6_TopTF"]].head(20).round(4).to_string(index=False))
