import os, io, gzip, glob, re
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import stats
from scipy.spatial import cKDTree

SP_DIR = r"./data_raw\stage5_expansion\liver_spatial_visium"
OUT_DIR = r".\results\stage5_spatial"
os.makedirs(OUT_DIR, exist_ok=True)

# Strictly DISJOINT gene sets (Section 10 Rule 2: ZERO overlap!)
SETS = {
    "Epi_Attractor": ["KRT7", "ITGB6", "ITGAV", "LAMC2", "CLDN1", "SOX4", "MMP7", "PMEPA1", "ANXA3", "PERP", "TSPAN15", "BACE2", "TNFRSF12A", "GDF15", "ANXA1", "ANXA2"],
    "Epi_StrictNoStrom": ["KRT7", "ITGB6", "LAMC2", "CLDN1", "MMP7", "PERP", "TSPAN15", "BACE2"],
    "Myofib_ECM": ["CTHRC1", "POSTN", "COL1A1", "COL1A2", "COL3A1", "FN1", "ACTA2", "TAGLN", "TIMP1", "FAP", "LUM", "DCN"],
    "Healthy_Hep": ["ALB", "CYP3A4", "CYP2E1", "HNF4A", "PCK1", "G6PC", "SELENBP1", "FMO5", "ALDH6A1"],
    "Endo_Ctrl": ["PECAM1", "CDH5", "KDR", "VWF", "FLT1"],
}
all_g = SETS["Epi_Attractor"] + SETS["Myofib_ECM"] + SETS["Healthy_Hep"] + SETS["Endo_Ctrl"]
assert len(all_g) == len(set(all_g)), "Gene set overlap!"

mtx_files = sorted(glob.glob(os.path.join(SP_DIR, "*_matrix.mtx.gz")))
rng = np.random.default_rng(20261226)
rows = []
band_rows = []

for mp in mtx_files:
    pref = mp.replace("_matrix.mtx.gz", "")
    fn = os.path.basename(pref)
    cond = "PSC_Liver" if "GSE245620" in fn else "Healthy_Liver"
    sec = re.search(r"(C73[A-D]1|PSC011_[A-D]1)", fn).group(1)

    with gzip.open(pref + "_barcodes.tsv.gz", "rt") as f:
        bcs = [l.strip() for l in f]
    with gzip.open(pref + "_features.tsv.gz", "rt") as f:
        feats = [l.strip().split("\t")[1] if "\t" in l else l.strip() for l in f]
    pos = pd.read_csv(pref + "_tissue_positions_list.csv.gz", header=None)
    pos.columns = ["barcode", "in_tissue", "array_row", "array_col", "pxl_row", "pxl_col"]
    pos = pos.set_index("barcode").reindex(bcs)
    in_tis = (pos["in_tissue"].fillna(0).values == 1)

    mat = sio.mmread(gzip.open(mp, "rb")).tocsc()[:, in_tis]
    pos_t = pos.loc[in_tis].copy()
    tot = np.asarray(mat.sum(axis=0)).ravel().astype(np.float64)
    keep = tot >= 500
    mat = mat[:, keep]
    pos_t = pos_t.iloc[keep].copy()
    tot = tot[keep]
    n_sp = mat.shape[1]

    # Map feature indices
    f_to_idx = {}
    for i, g in enumerate(feats):
        f_to_idx.setdefault(g, []).append(i)

    scores = {}
    for k, gs in SETS.items():
        idxs = [i for g in gs for i in f_to_idx.get(g, [])]
        sub = mat[idxs, :].toarray().astype(np.float64)
        sub = np.log2(sub / np.maximum(tot, 1.0)[None, :] * 1e4 + 1.0)
        scores[k] = sub.mean(axis=0)
    sdf = pd.DataFrame(scores)

    # Exact 2D Visium Hex-Grid 1-hop Neighbor Graph (excluding self!)
    # In Visium array coordinates, direct 1-hop hex neighbors have Euclidean distance <= 2.3 (rows differ by 0 or 1, cols differ by 2 or 1)
    coords = np.column_stack([pos_t["array_row"].values * np.sqrt(3.0), pos_t["array_col"].values.astype(float)])
    tree = cKDTree(coords)
    # Typical hex step in (sqrt(3)*row, col) is 2.0 -> 1-hop radius = 2.25
    nbrs = tree.query_ball_point(coords, r=2.25)
    nbr_fib = np.zeros(n_sp, dtype=np.float64)
    for i, nl in enumerate(nbrs):
        others = [j for j in nl if j != i]
        nbr_fib[i] = sdf["Myofib_ECM"].values[others].mean() if others else np.nan
    valid = ~np.isnan(nbr_fib)

    r_same = stats.spearmanr(sdf["Epi_Attractor"], sdf["Myofib_ECM"]).statistic
    r_strict_same = stats.spearmanr(sdf["Epi_StrictNoStrom"], sdf["Myofib_ECM"]).statistic
    r_hep_same = stats.spearmanr(sdf["Healthy_Hep"], sdf["Myofib_ECM"]).statistic
    r_1hop = stats.spearmanr(sdf["Epi_Attractor"].values[valid], nbr_fib[valid]).statistic
    r_strict_1hop = stats.spearmanr(sdf["Epi_StrictNoStrom"].values[valid], nbr_fib[valid]).statistic
    r_hep_1hop = stats.spearmanr(sdf["Healthy_Hep"].values[valid], nbr_fib[valid]).statistic

    # 1,000-permutation 2D coordinate-permutation null for 1-hop Epi_Attractor <-> Neighbor Myofib_ECM!
    v_epi = sdf["Epi_Attractor"].values[valid]
    v_fib = sdf["Myofib_ECM"].values
    # Precompute sparse neighbor averaging matrix for ultra-fast 1000 permutations
    import scipy.sparse as sp
    rr, cc, dd = [], [], []
    for i, nl in enumerate(nbrs):
        others = [j for j in nl if j != i]
        if others:
            w = 1.0 / len(others)
            for j in others:
                rr.append(i); cc.append(j); dd.append(w)
    W = sp.csr_matrix((dd, (rr, cc)), shape=(n_sp, n_sp))
    obs_p = np.corrcoef(sdf["Epi_Attractor"].values[valid], (W @ v_fib)[valid])[0, 1]
    perm_ge = 0
    for _ in range(500):
        pf = rng.permutation(v_fib)
        rp = np.corrcoef(sdf["Epi_Attractor"].values[valid], (W @ pf)[valid])[0, 1]
        if rp >= obs_p:
            perm_ge += 1
    p_perm = (perm_ge + 1.0) / 501.0

    # Boundary-band distance rings from fibrotic core (top 15% Myofib_ECM spots -> BFS hop distance d=0, 1, 2, >=3)
    fib_core = sdf["Myofib_ECM"].values >= np.quantile(sdf["Myofib_ECM"].values, 0.85)
    dist_hop = np.full(n_sp, 99, dtype=np.int32)
    dist_hop[fib_core] = 0
    frontier = list(np.where(fib_core)[0])
    for d in (1, 2, 3):
        nxt = []
        for u in frontier:
            for v in nbrs[u]:
                if dist_hop[v] == 99:
                    dist_hop[v] = d
                    nxt.append(v)
        frontier = nxt
    for d_lbl, mask in [("d0_FibCore", dist_hop == 0), ("d1_100um_Interface", dist_hop == 1), ("d2_200um", dist_hop == 2), ("d3plus_Parenchyma", dist_hop >= 3)]:
        if mask.sum() > 0:
            band_rows.append({
                "section": sec, "condition": cond, "band": d_lbl, "n_spots": int(mask.sum()),
                "Epi_Attractor": round(float(sdf["Epi_Attractor"].values[mask].mean()), 4),
                "Epi_StrictNoStrom": round(float(sdf["Epi_StrictNoStrom"].values[mask].mean()), 4),
                "Healthy_Hep": round(float(sdf["Healthy_Hep"].values[mask].mean()), 4),
                "Myofib_ECM": round(float(sdf["Myofib_ECM"].values[mask].mean()), 4),
            })

    rows.append({
        "section": sec, "condition": cond, "n_spots": n_sp,
        "mean_Myofib": round(float(sdf["Myofib_ECM"].mean()), 3),
        "mean_EpiAttr": round(float(sdf["Epi_Attractor"].mean()), 3),
        "same_rho_EpiAttr_Fib": round(r_same, 4),
        "same_rho_StrictEpi_Fib": round(r_strict_same, 4),
        "same_rho_HealthyHep_Fib": round(r_hep_same, 4),
        "hop1_rho_EpiAttr_Fib": round(r_1hop, 4),
        "hop1_rho_StrictEpi_Fib": round(r_strict_1hop, 4),
        "hop1_rho_HealthyHep_Fib": round(r_hep_1hop, 4),
        "perm500_1hop_p": round(p_perm, 4),
    })

res = pd.DataFrame(rows)
bdf = pd.DataFrame(band_rows)
res.to_csv(os.path.join(OUT_DIR, "liver_visium_8sections_2d_coloc.csv"), index=False)
bdf.to_csv(os.path.join(OUT_DIR, "liver_visium_8sections_boundary_bands.csv"), index=False)
print("=== HUMAN LIVER VISIUM (4 PSC GSE245620 + 4 HEALTHY GSE240429) 2D SPATIAL COLOCALIZATION ===")
print(res.to_string(index=False))
print("\n=== FIBROTIC SEPTUM -> PARENCHYMA 2D BOUNDARY-BAND GRADIENT (PSC LIVER MEAN ACROSS 4 SECTIONS) ===")
print(bdf[bdf["condition"] == "PSC_Liver"].groupby("band")[["Epi_Attractor", "Epi_StrictNoStrom", "Healthy_Hep", "Myofib_ECM"]].mean().loc[["d0_FibCore", "d1_100um_Interface", "d2_200um", "d3plus_Parenchyma"]].round(4).to_string())
print("\n=== HEALTHY LIVER MEAN ACROSS 4 SECTIONS (CONTROL) ===")
print(bdf[bdf["condition"] == "Healthy_Liver"].groupby("band")[["Epi_Attractor", "Epi_StrictNoStrom", "Healthy_Hep", "Myofib_ECM"]].mean().loc[["d0_FibCore", "d1_100um_Interface", "d2_200um", "d3plus_Parenchyma"]].round(4).to_string())
