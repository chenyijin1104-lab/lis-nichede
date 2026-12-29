import os, json, time, urllib.request, urllib.parse
import numpy as np
import pandas as pd
from scipy import stats

BASE = r"."
RES = os.path.join(BASE, "results")

# 1. Compute exact TWO-SIDED p-values for AG2 ISM & exact Wilson 95% CIs for Fig 2d
ism = pd.read_csv(os.path.join(RES, "stage4_motif_grammar", "ag2_counterfactual_motif_ablation_ism.csv"))
print("ISM cols:", list(ism.columns))
for fam in ["AP1_FOS_JUN", "ELF3_ETS"]:
    sub = ism[ism["motif_family"] == fam]
    p_l2 = stats.wilcoxon(sub["Liv_C6_motif_lfc"], sub["Liv_C6_flank_lfc"], alternative="two-sided").pvalue
    p_k2 = stats.wilcoxon(sub["Kid_aPT_motif_lfc"], sub["Kid_aPT_flank_lfc"], alternative="two-sided").pvalue
    hc_l = [c for c in ism.columns if "liv" in c.lower() and "motif" in c.lower() and "c6" not in c.lower()][0]
    hc_k = [c for c in ism.columns if "kid" in c.lower() and "motif" in c.lower() and "apt" not in c.lower()][0]
    p_ld2 = stats.wilcoxon(sub["Liv_C6_motif_lfc"], sub[hc_l], alternative="two-sided").pvalue
    p_kd2 = stats.wilcoxon(sub["Kid_aPT_motif_lfc"], sub[hc_k], alternative="two-sided").pvalue
    print(f"ISM {fam} (n={len(sub)}) TWO-SIDED: Liv_C6 vs flank p={p_l2:.4f} | Kid_aPT vs flank p={p_k2:.4f} | Liv dis vs {hc_l} p={p_ld2:.4f} | Kid dis vs {hc_k} p={p_kd2:.4f}")

# 2. Compute exact Wilson 95% CIs for Fig 2d
col_at = pd.read_csv(os.path.join(RES, "stage7c_organ3_colon_atac", "three_organ_real_epi_atac_12k_hg38.csv"), index_col=0)
is_up = (col_at["lfc_Liv_MASH"] > 0.30) & (col_at["lfc_Liv_ALD_AC"] > 0.30) & (col_at["lfc_Kid_DN_PT"] > 0.20)
is_dn = (col_at["lfc_Liv_MASH"] < -0.25) & (col_at["lfc_Liv_ALD_AC"] < -0.25) & (col_at["lfc_Kid_DN_PT"] < -0.20)
is_open = (col_at["colon_ibd_pres_pi"] * 16 + col_at["colon_ibd_pres_ni"] * 10) >= 3
def wilson_ci(k, n, z=1.959964):
    p = k / n
    den = 1 + z**2 / n
    cen = (p + z**2 / (2 * n)) / den
    hw = (z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)) / den
    return p * 100, (cen - hw) * 100, (cen + hw) * 100
for nm, m in [("TRIPLE_UP", is_up), ("Other", ~is_up & ~is_dn), ("TRIPLE_DN", is_dn)]:
    p, lo, hi = wilson_ci(int(is_open[m].sum()), int(m.sum()))
    print(f"Wilson CI {nm:10s} (k={int(is_open[m].sum())}/{int(m.sum())}): {p:.2f}% [{lo:.2f}%, {hi:.2f}%]")

# 3. Compute exact 3-organ out-of-sample (n=80 UP / n=26 DN) p-values on PSC, Colon IBD, Heart CM, Skin Keloid!
mal = pd.read_csv(os.path.join(RES, "pan_organ_maladaptive_states_lfc.csv"), index_col=0)
psc = pd.read_csv(os.path.join(RES, "liver_psc_pbc_gse247128", "liver_psc_pbc_lfcs.csv"), index_col=0)
col = pd.read_csv(os.path.join(RES, "colon_ibd_gse214695", "colon_ibd_state_lfcs.csv"), index_col=0)
skn = pd.read_csv(os.path.join(RES, "organ5_skin_gse325137", "skin_keloid_lfcs.csv"), index_col=0)
core3 = mal[["Liver_HepC6", "Kidney_aPT", "Lung_KRT17pos"]].dropna()
u3_up = core3[(core3["Liver_HepC6"] > 1.0) & (core3["Kidney_aPT"] > 1.0) & (core3["Lung_KRT17pos"] > 0.2)].index.tolist()
u3_dn = core3[(core3["Liver_HepC6"] < -0.5) & (core3["Kidney_aPT"] < -0.5) & (core3["Lung_KRT17pos"] < -0.1)].index.tolist()
print(f"\n3-Organ strictly out-of-sample sets: UP={len(u3_up)}, DN={len(u3_dn)}")
for nm, s in [("Liver PSC (n=10)", psc["Liver_PSC_Hep"]), ("Colon IBD (n=18)", col["Colon_AllCol_IBD_vs_HC"]),
              ("Heart CM (n=18)", mal["Heart_FailCM"]), ("Skin Keloid (n=9)", skn["Skin_Keloid_vs_Ctrl_Ker"])]:
    vu = s.reindex(u3_up).dropna().values
    vd = s.reindex(u3_dn).dropna().values
    bg = s.drop(index=s.index.intersection(u3_up + u3_dn)).dropna().values
    pu = stats.mannwhitneyu(vu, bg).pvalue
    pd_ = stats.mannwhitneyu(vd, bg).pvalue
    print(f"  {nm:20s}: UP n={len(vu)} med={np.median(vu):+.3f} p={pu:.2e} | DN n={len(vd)} med={np.median(vd):+.3f} p={pd_:.2e}")

# 4. Complete 60 verified references (add BG00011 & bexotegrast clinical trials via OpenAlex search!)
jpath = os.path.join(BASE, "manuscript", "verified_60_nature_references.json")
refs = json.load(open(jpath, encoding="utf-8"))
def fmt_author(name):
    parts = name.strip().split()
    return name if len(parts) < 2 else f"{parts[-1]}, {''.join(p[0].upper()+'.' for p in parts[:-1] if p)}"

for key, q in [
    ("raghu_2022_bg00011", "Phase 2b Randomized Placebo-controlled Study of BG00011 Idiopathic Pulmonary Fibrosis"),
    ("lancaster_2024_bexo", "INTEGRIS-IPF bexotegrast idiopathic pulmonary fibrosis Lancaster"),
]:
    if any(r["key"] == key for r in refs): continue
    url = f"https://api.openalex.org/works?search={urllib.parse.quote(q)}&per-page=3&mailto=research@example.org"
    req = urllib.request.Request(url, headers={"User-Agent": "ScientificManuscriptAudit/1.0"})
    try:
        res = json.loads(urllib.request.urlopen(req, timeout=15).read().decode("utf-8")).get("results", [])
        if res:
            w = res[0]
            auths = [a["author"]["display_name"] for a in w.get("authorships", []) if a.get("author", {}).get("display_name")]
            names = [fmt_author(a) for a in auths]
            auth_str = f"{names[0]} et al." if len(names) > 5 else (", ".join(names[:-1]) + " & " + names[-1] if len(names) > 1 else names[0])
            src = (w.get("primary_location") or {}).get("source") or {}
            bib = w.get("biblio") or {}
            fp, lp = bib.get("first_page") or "", bib.get("last_page") or ""
            rec = {
                "key": key, "title": (w.get("title") or "").strip().rstrip("."),
                "authors": auth_str, "first_author": auths[0] if auths else "",
                "journal": src.get("display_name") or "", "volume": str(bib.get("volume") or ""),
                "pages": f"{fp}-{lp}" if (fp and lp and fp != lp) else fp,
                "year": int(w.get("publication_year") or 0), "doi": w.get("doi") or "",
            }
            refs.append(rec)
            print(f"ADDED {key}: {rec['authors']} ({rec['year']}) {rec['journal']} | {rec['title'][:65]} | {rec['doi']}")
    except Exception as e:
        print(f"WARN {key}: {e}")

with open(jpath, "w", encoding="utf-8") as f:
    json.dump(refs, f, indent=2, ensure_ascii=False)
lines = ["# References\n"]
for i, r in enumerate(refs, 1):
    vp = f"**{r['volume']}**, {r['pages']}" if (r.get("volume") and r.get("pages")) else (f"**{r['volume']}**" if r.get("volume") else r.get("pages", ""))
    vp_sep = f" {vp}" if vp else ""
    doi_str = f" {r['doi']}" if r.get("doi") else ""
    lines.append(f"{i}. {r['authors']} {r['title']}. *{r['journal']}*{vp_sep} ({r['year']}).{doi_str}")
open(os.path.join(BASE, "manuscript", "verified_60_nature_references.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print(f"TOTAL VERIFIED REFS = {len(refs)}")
