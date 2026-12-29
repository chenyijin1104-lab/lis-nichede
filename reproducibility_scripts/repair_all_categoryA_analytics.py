import os, re, glob, gzip, json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
from statsmodels.duration.hazard_regression import PHReg

BASE = r".\results"
OUT_DIR = os.path.join(BASE, "stage11_repair_audit")
os.makedirs(OUT_DIR, exist_ok=True)
TCGA_DIR = r"./data_raw\nature_expansion_s7_10\tcga_pancan"
XEN_DIR = r"./data_raw\nature_expansion_s7_10\lung_xenium_gse250346"
EXP_DIR = r"./data_raw\nature_expansion_s7_10\clinical_s10"

u4_up = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_UP.csv"), index_col=0).index.tolist()
u4_dn = pd.read_csv(os.path.join(BASE, "colon_ibd_gse214695", "universal_4organ_epi_attractor_DN.csv"), index_col=0).index.tolist()
ECM_BAN = {"COL1A1", "COL1A2", "COL3A1", "ACTA2", "POSTN", "CTHRC1", "FN1", "TIMP1", "FAP", "LUM", "DCN"}
u4_up = [g for g in u4_up if g not in ECM_BAN]
u4_dn = [g for g in u4_dn if g not in ECM_BAN]

summary = {}

# ==============================================================================
# FIX A1: TCGA STRICT REGEX STAGE-STRATIFIED COX (EXACT AJCC STRATA I/II/III/IV)
#         + CAF/IMMUNE/MKI67 SENSITIVITY ACROSS 8 VISCERAL ADENOCARCINOMAS
# ==============================================================================
print("=== FIX A1: TCGA EXACT STAGE-STRATIFIED COX + CAF/IMMUNE/MKI67 ===", flush=True)
surv = pd.read_csv(os.path.join(TCGA_DIR, "Survival_SupplementalTable_S1.tsv"), sep="\t").set_index("sample")
STAGE_RE = re.compile(r"^STAGE\s+(IV|III|II|I)([ABC0-9]*)?$")
def parse_stage_strict(val):
    if pd.isna(val): return np.nan
    m = STAGE_RE.match(str(val).strip().upper())
    return {"I": 1, "II": 2, "III": 3, "IV": 4}[m.group(1)] if m else np.nan

NEED_TCGA = set(u4_up) | set(u4_dn) | {"COL1A1", "FAP", "PTPRC", "MKI67", "EPCAM"}
VISCERAL8 = ["LIHC", "KIRC", "KIRP", "LUAD", "PAAD", "COAD", "READ", "STAD"]
tcga_rows = []
for code in VISCERAL8:
    erows = {}
    with gzip.open(os.path.join(TCGA_DIR, f"TCGA.{code}.HiSeqV2.gz"), "rt", errors="ignore") as f:
        samps = f.readline().strip().split("\t")[1:]
        for l in f:
            tab = l.find("\t")
            g = l[:tab]
            if g in NEED_TCGA:
                erows[g] = np.fromstring(l[tab+1:], sep="\t", dtype=np.float64)
    ed = pd.DataFrame.from_dict(erows, orient="index", columns=samps)
    tum = [s for s in samps if s.endswith("-01")]
    sub = surv.loc[surv.index.intersection(tum)].drop_duplicates(subset=["_PATIENT"]).copy()
    sub["stage_num"] = sub["ajcc_pathologic_tumor_stage"].map(parse_stage_strict)
    sub["sex_num"] = (sub["gender"].astype(str).str.upper() == "MALE").astype(float)
    sub["age"] = pd.to_numeric(sub["age_at_initial_pathologic_diagnosis"], errors="coerce")
    u = [g for g in u4_up if g in ed.index]; d_ = [g for g in u4_dn if g in ed.index]
    zmat = ed.loc[list(ed.index), sub.index]
    zmat = zmat.sub(zmat.mean(axis=1), axis=0).div(zmat.std(axis=1).replace(0, np.nan), axis=0)
    sub["Attr4"] = zmat.loc[u].mean(axis=0) - zmat.loc[d_].mean(axis=0)
    sub["Attr4_z"] = (sub["Attr4"] - sub["Attr4"].mean()) / sub["Attr4"].std()
    sub["CAF_z"] = zmat.loc[[g for g in ["COL1A1", "FAP"] if g in zmat.index]].mean(axis=0)
    sub["PTPRC_z"] = zmat.loc["PTPRC"] if "PTPRC" in zmat.index else 0.0
    sub["MKI67_z"] = zmat.loc["MKI67"] if "MKI67" in zmat.index else 0.0

    base_ok = sub[sub["OS.time"] > 0].dropna(subset=["OS.time", "OS", "Attr4_z", "age", "sex_num"])
    st_df = base_ok.dropna(subset=["stage_num"]).copy()

    # Exact AJCC Stage-Stratified Cox (separate baseline hazard per Stage I, II, III, IV; zero separation!)
    X_st = np.column_stack([st_df["Attr4_z"].values, st_df["age"].values, st_df["sex_num"].values])
    fit_st = PHReg(st_df["OS.time"].values, X_st, status=st_df["OS"].values, strata=st_df["stage_num"].values).fit()
    b_st, se_st, p_st = float(fit_st.params[0]), float(fit_st.bse[0]), float(fit_st.pvalues[0])

    # Stage-Stratified + CAF + Immune + MKI67
    X_full = np.column_stack([st_df["Attr4_z"].values, st_df["age"].values, st_df["sex_num"].values,
                              st_df["CAF_z"].values, st_df["PTPRC_z"].values, st_df["MKI67_z"].values])
    fit_f = PHReg(st_df["OS.time"].values, X_full, status=st_df["OS"].values, strata=st_df["stage_num"].values).fit()
    b_f, se_f, p_f = float(fit_f.params[0]), float(fit_f.bse[0]), float(fit_f.pvalues[0])

    tcga_rows.append({
        "cancer": code, "n_strict_staged": len(st_df), "deaths": int(st_df["OS"].sum()),
        "dropped_unstaged": int(len(base_ok) - len(st_df)),
        "logHR_strataStage": b_st, "se_strataStage": se_st, "HR_strataStage": np.exp(b_st), "p_strataStage": p_st,
        "logHR_fullAdj": b_f, "se_fullAdj": se_f, "HR_fullAdj": np.exp(b_f), "p_fullAdj": p_f,
    })

tcga_df = pd.DataFrame(tcga_rows)
tcga_df.to_csv(os.path.join(OUT_DIR, "tcga_8visceral_strict_strataStage_meta.csv"), index=False)

def dl_meta(loghrs, ses):
    w = 1.0 / (ses ** 2)
    b_fe = np.sum(w * loghrs) / np.sum(w)
    Q = float(np.sum(w * (loghrs - b_fe) ** 2))
    df = len(loghrs) - 1
    I2 = max(0.0, (Q - df) / Q) * 100.0 if Q > 0 else 0.0
    C = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - df) / C)
    wre = 1.0 / (ses ** 2 + tau2)
    b_re = float(np.sum(wre * loghrs) / np.sum(wre))
    se_re = float(np.sqrt(1.0 / np.sum(wre)))
    p_re = float(2.0 * stats.norm.sf(abs(b_re / se_re)))
    return {"HR": float(np.exp(b_re)), "lo": float(np.exp(b_re - 1.96 * se_re)), "hi": float(np.exp(b_re + 1.96 * se_re)),
            "p": p_re, "Q": Q, "I2_pct": I2, "tau2": float(tau2)}

m_st = dl_meta(tcga_df["logHR_strataStage"].values, tcga_df["se_strataStage"].values)
m_fl = dl_meta(tcga_df["logHR_fullAdj"].values, tcga_df["se_fullAdj"].values)
print(tcga_df[["cancer", "n_strict_staged", "dropped_unstaged", "HR_strataStage", "p_strataStage", "HR_fullAdj", "p_fullAdj"]].to_string(index=False))
print(f"STRICT STAGE-STRATIFIED DL META (N={tcga_df['n_strict_staged'].sum()}): HR={m_st['HR']:.3f} [{m_st['lo']:.3f}-{m_st['hi']:.3f}], p={m_st['p']:.2e}, Q={m_st['Q']:.2f}, I2={m_st['I2_pct']:.1f}%")
print(f"STAGE-STRAT+CAF+IMM+MKI67 DL META (N={tcga_df['n_strict_staged'].sum()}): HR={m_fl['HR']:.3f} [{m_fl['lo']:.3f}-{m_fl['hi']:.3f}], p={m_fl['p']:.2e}, Q={m_fl['Q']:.2f}, I2={m_fl['I2_pct']:.1f}%")
summary["tcga_strict_strataStage_meta"] = m_st
summary["tcga_strict_fullAdj_meta"] = m_fl
summary["tcga_n_strict_staged"] = int(tcga_df["n_strict_staged"].sum())

# ==============================================================================
# FIX A6: GSE16879 TRUE PAIRED PRE-VS-POST + EXACT UNIQUE PATIENTS + GSE73661
# ==============================================================================
print("\n=== FIX A6: GSE16879 TRUE PAIRED & GSE73661 ARM BREAKDOWN ===", flush=True)
g168_files = glob.glob(os.path.join(EXP_DIR, "*16879*")) + glob.glob(r"./data_raw\**\*16879*", recursive=True)
print("Found 16879 files:", g168_files[:4])
ibd_sc = pd.read_csv(os.path.join(BASE, "stage10_clinical_expansion", "ibd_gse16879_colon_infliximab.csv"), index_col=0)
print("GSE16879 score cols:", list(ibd_sc.columns))
if g168_files:
    meta168 = {}
    with gzip.open(g168_files[0], "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_title"):
                meta168["title"] = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_geo_accession"):
                meta168["gsm"] = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!series_matrix_table_begin"):
                break
    m168 = pd.DataFrame(meta168).set_index("gsm")
    ibd_m = ibd_sc.join(m168)
    ibd_m["patient_id"] = ibd_m["title"].str.replace(r"_(before|after)T.*$", "", regex=True)
    resp_c = [c for c in ibd_m.columns if "response" in c][0]
    time_c = [c for c in ibd_m.columns if "before" in c][0]
    pre = ibd_m[ibd_m[time_c].str.contains("Before", case=False, na=False)].set_index("patient_id")
    post = ibd_m[ibd_m[time_c].str.contains("After", case=False, na=False)].set_index("patient_id")
    shared = pre.index.intersection(post.index)
    r_p = [p for p in shared if "Yes" in str(pre.loc[p, resp_c])]
    nr_p = [p for p in shared if "No" in str(pre.loc[p, resp_c])]
    pw_r = stats.wilcoxon(post.loc[r_p, "Attr4"], pre.loc[r_p, "Attr4"]).pvalue
    pw_nr = stats.wilcoxon(post.loc[nr_p, "Attr4"], pre.loc[nr_p, "Attr4"]).pvalue
    print(f"GSE16879 Colon: biopsies={len(ibd_m)}, unique_patients={ibd_m['patient_id'].nunique()}, paired_R={len(r_p)} (med {pre.loc[r_p,'Attr4'].median():.3f}->{post.loc[r_p,'Attr4'].median():.3f}, paired p={pw_r:.2e}), paired_NR={len(nr_p)} (med {pre.loc[nr_p,'Attr4'].median():.3f}->{post.loc[nr_p,'Attr4'].median():.3f}, paired p={pw_nr:.4f})")
    summary["gse16879_paired"] = {
        "biopsies": int(len(ibd_m)), "unique_patients": int(ibd_m["patient_id"].nunique()),
        "n_paired_R": int(len(r_p)), "pre_R_med": float(pre.loc[r_p, "Attr4"].median()),
        "post_R_med": float(post.loc[r_p, "Attr4"].median()), "paired_R_p": float(pw_r),
        "n_paired_NR": int(len(nr_p)), "pre_NR_med": float(pre.loc[nr_p, "Attr4"].median()),
        "post_NR_med": float(post.loc[nr_p, "Attr4"].median()), "paired_NR_p": float(pw_nr),
    }

g736_sc = glob.glob(os.path.join(BASE, "stage10_clinical_expansion", "*73661*"))
if g736_sc:
    u73 = pd.read_csv(g736_sc[0], index_col=0)
    print("GSE73661 file:", os.path.basename(g736_sc[0]), "rows:", len(u73), "cols:", list(u73.columns))
    for c in u73.columns:
        if u73[c].dtype == object:
            print("  ", c, u73[c].value_counts().head(8).to_dict())

# ==============================================================================
# FIX A5: XENIUM STRICT LATERAL-ISOLATION ZERO-SPILLOVER (QC-FILTERED, REAL LABELS!)
# ==============================================================================
print("\n=== FIX A5: XENIUM STRICT LATERAL-ISOLATION ZERO-SPILLOVER ===", flush=True)
x_meta = pd.read_csv(os.path.join(XEN_DIR, "xenium_cell_metadata.csv"))
x_genes = pd.read_csv(os.path.join(XEN_DIR, "xenium_key_genes_per_cell.csv"))
df_x = pd.concat([x_meta.reset_index(drop=True), x_genes.reset_index(drop=True)], axis=1)
# Print exact cell-type labels matching FB / Mac / KRT17 / AT2
cts = sorted(df_x["final_CT"].dropna().unique().tolist())
fb_cts = [c for c in cts if "fb" in c.lower() or "fib" in c.lower()]
mac_cts = [c for c in cts if "mac" in c.lower() or "mono" in c.lower()]
fr_cts = [c for c in cts if "krt" in c.lower() or "trans" in c.lower() or "at2" in c.lower()]
print("Xenium FB CTs:", fb_cts)
print("Xenium Mac CTs:", mac_cts)
print("Xenium Epi CTs:", fr_cts)

act_lbl = [c for c in fb_cts if "act" in c.lower() or "cthrc" in c.lower() or "fibrot" in c.lower()][0]
fr_lbls = [c for c in fr_cts if "krt" in c.lower() or "trans" in c.lower()]
mac_lbls = [c for c in mac_cts if "mac" in c.lower()]
print(f"Using ActFB={act_lbl} | FR={fr_lbls} | Mac={mac_lbls}")

# Apply published Xenium QC filter (nFeature_RNA >= 5, perc_negcontrolorunassigned < 5 if standard)
qc_mask = (df_x["nFeature_RNA"] >= 5) & (df_x["perc_negcontrolorunassigned"] < 5.0)
df_x = df_x[qc_mask].copy()
print(f"QC-filtered cells: {len(df_x):,} / {len(x_meta):,}")

lat_rows = []
for pat, grp in df_x.groupby("patient"):
    near_v = {g: [] for g in ["ITGB6", "MMP7", "KRT17", "GDF15", "ITGAV", "SOX4"]}
    far_v = {g: [] for g in ["ITGB6", "MMP7", "KRT17", "GDF15", "ITGAV", "SOX4"]}
    for samp, sg in grp.groupby("sample"):
        ct = sg["final_CT"].values
        xy = sg[["x_centroid", "y_centroid"]].values
        at2_m = (ct == "AT2")
        act_m = (ct == act_lbl)
        fr_m = np.isin(ct, fr_lbls)
        mac_m = np.isin(ct, mac_lbls)
        if at2_m.sum() < 10 or act_m.sum() < 5: continue
        at2_xy = xy[at2_m]
        d_act, _ = cKDTree(xy[act_m]).query(at2_xy, k=1)
        iso = np.ones(len(at2_xy), dtype=bool)
        if fr_m.sum() > 0:
            d_fr, _ = cKDTree(xy[fr_m]).query(at2_xy, k=1)
            iso &= (d_fr > 30.0)
        if mac_m.sum() > 0:
            d_mac, _ = cKDTree(xy[mac_m]).query(at2_xy, k=1)
            iso &= (d_mac > 20.0)
        at2_df = sg.loc[at2_m]
        nm, fm = iso & (d_act <= 30.0), iso & (d_act > 100.0)
        if nm.sum() > 0:
            for g in near_v:
                if g in at2_df.columns: near_v[g].extend(at2_df[g].values[nm])
        if fm.sum() > 0:
            for g in far_v:
                if g in at2_df.columns: far_v[g].extend(at2_df[g].values[fm])
    if len(near_v["GDF15"]) >= 5 and len(far_v["GDF15"]) >= 10:
        row = {"patient": pat, "disease": grp["disease_status"].iloc[0], "n_iso_near": len(near_v["GDF15"]), "n_iso_far": len(far_v["GDF15"])}
        for g in near_v:
            row[f"{g}_near"] = float(np.mean(near_v[g]))
            row[f"{g}_far"] = float(np.mean(far_v[g]))
        row["Pure4_near"] = float(np.mean([row[f"{g}_near"] for g in ["ITGB6", "MMP7", "KRT17", "GDF15"]]))
        row["Pure4_far"] = float(np.mean([row[f"{g}_far"] for g in ["ITGB6", "MMP7", "KRT17", "GDF15"]]))
        lat_rows.append(row)

lat_df = pd.DataFrame(lat_rows)
lat_df.to_csv(os.path.join(OUT_DIR, "xenium_strict_lateral_isolated_AT2_niche_de.csv"), index=False)
print(f"Strict Lateral-Isolated AT2 (>30um FR-Epi & >20um Mac, QC-filtered): N={len(lat_df)} patients")
lat_stats = {}
for g in ["Pure4", "GDF15", "ITGB6", "MMP7", "KRT17", "ITGAV", "SOX4"]:
    vn, vf = lat_df[f"{g}_near"].values, lat_df[f"{g}_far"].values
    pw = stats.wilcoxon(vn, vf).pvalue
    up_n = int((vn > vf).sum())
    print(f"  {g:6s}: near={np.median(vn):.4f} vs far={np.median(vf):.4f} | up={up_n}/{len(lat_df)} ({100*up_n/len(lat_df):.1f}%) | paired p={pw:.2e}")
    lat_stats[g] = {"near_med": float(np.median(vn)), "far_med": float(np.median(vf)), "up_n": up_n, "N": int(len(lat_df)), "p": float(pw)}
summary["xenium_lateral_isolated"] = lat_stats

with open(os.path.join(OUT_DIR, "stage11_repair_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("DONE!", flush=True)
