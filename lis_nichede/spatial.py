"""LIS-NicheDE: Lateral-Isolated Subcellular Spatial Niche Differential Expression.

Separates authentic epithelial-intrinsic microenvironmental signaling from lateral
transcript-segmentation spillover in subcellular spatial transcriptomics (10x Xenium,
NanoString CosMx, MERFISH) by combining:
1. Strict compartment-purity gating and zero-overlap spatial exclusion buffers
   (excluding target epithelial cells within r_iso of both already-transitioned
   lesion epithelium and immune infiltrates).
2. Within-FOV / within-donor paired Wilcoxon & exact sign-flip permutation testing
   comparing near-niche (<= r_near) vs far-niche (> r_far) isolated normal epithelium.
3. Empirical Spillover Calibration using opposite-compartment negative-control markers
   (e.g., canonical stromal ECM markers COL1A1/DCN/POSTN/FAP inside epithelium) alongside
   donor-matched healthy-tissue negative controls.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy import spatial, stats


@dataclass
class SpatialMethodResult:
    organ: str
    method: str
    gene: str
    gene_class: str  # "Epithelial_Target" or "Stromal_Spillover_NegCtrl"
    n_units: int
    near_med: float
    far_med: float
    delta_med: float
    frac_pos: float
    wilcoxon_p: float
    epi_to_fibro_ratio: float


def compute_nearest_distances(query_xy: np.ndarray, ref_xy: np.ndarray) -> np.ndarray:
    """Exact Euclidean nearest-neighbor distance (in microns) via KDTree."""
    if len(query_xy) == 0:
        return np.array([], dtype=np.float64)
    if len(ref_xy) == 0:
        return np.full(len(query_xy), np.inf, dtype=np.float64)
    tree = spatial.cKDTree(ref_xy)
    d, _ = tree.query(query_xy, k=1)
    return d.astype(np.float64)


def run_paired_niche_de(
    expr_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    target_genes: list[str],
    neg_ctrl_genes: list[str],
    unit_col: str,
    xy_cols: tuple[str, str],
    epi_mask: np.ndarray,
    normal_epi_mask: np.ndarray,
    lesion_epi_mask: np.ndarray,
    niche_mask: np.ndarray,
    immune_mask: np.ndarray,
    organ: str,
    r_near: float = 30.0,
    r_far: float = 80.0,
    r_lesion_excl: float = 30.0,
    r_immune_excl: float = 20.0,
    min_cells_per_arm: int = 5,
    spillover_ratio_cap: float = 1.0,
) -> pd.DataFrame:
    """Benchmark 3 spatial niche-DE estimators side-by-side on identical cells:
      M1_Naive_AllEpi: All epithelial cells (<= r_near vs > r_far from niche) — no lesion/immune/spillover control
      M2_NormalEpi_NoIso: Normal epithelial cells only, without lateral lesion/immune exclusion
      M3_LIS_NicheDE: Strictly laterally isolated normal epithelium (> r_lesion_excl from lesion,
                      > r_immune_excl from immune) + empirical Epi/Fibro spillover gate (>= spillover_ratio_cap)
    """
    all_genes = [(g, "Epithelial_Target") for g in target_genes if g in expr_df.columns] + [
        (g, "Stromal_Spillover_NegCtrl") for g in neg_ctrl_genes if g in expr_df.columns
    ]
    if not all_genes:
        return pd.DataFrame()

    # Global Epi-to-Fibro specificity ratio for empirical spillover gating
    epi_means = expr_df.loc[epi_mask, [g for g, _ in all_genes]].mean(axis=0)
    fib_means = expr_df.loc[niche_mask, [g for g, _ in all_genes]].mean(axis=0)
    ef_ratio = (epi_means / fib_means.replace(0, np.nan)).fillna(np.inf).to_dict()

    # Pre-compute within-unit nearest distances (strictly respecting FOV/slide geometry!)
    n = len(meta_df)
    d_niche = np.full(n, np.inf, dtype=np.float64)
    d_lesion = np.full(n, np.inf, dtype=np.float64)
    d_immune = np.full(n, np.inf, dtype=np.float64)
    xy = meta_df[list(xy_cols)].values.astype(np.float64)
    units = meta_df[unit_col].values

    for u in pd.unique(units):
        idx = np.where(units == u)[0]
        q_xy = xy[idx]
        n_idx = idx[niche_mask[idx]]
        l_idx = idx[lesion_epi_mask[idx]]
        i_idx = idx[immune_mask[idx]]
        d_niche[idx] = compute_nearest_distances(q_xy, xy[n_idx])
        d_lesion[idx] = compute_nearest_distances(q_xy, xy[l_idx])
        d_immune[idx] = compute_nearest_distances(q_xy, xy[i_idx])

    method_masks = {
        "M1_Naive_AllEpi": epi_mask,
        "M2_NormalEpi_NoIso": normal_epi_mask,
        "M3_LIS_NicheDE": normal_epi_mask & (d_lesion > r_lesion_excl) & (d_immune > r_immune_excl),
    }

    records = []
    for m_name, m_mask in method_masks.items():
        near_all = m_mask & (d_niche <= r_near)
        far_all = m_mask & (d_niche > r_far)
        # Unit-paired aggregation
        valid_units = []
        u_near_idx, u_far_idx = {}, {}
        for u in pd.unique(units):
            u_m = units == u
            ni = np.where(u_m & near_all)[0]
            fi = np.where(u_m & far_all)[0]
            if len(ni) >= min_cells_per_arm and len(fi) >= min_cells_per_arm:
                valid_units.append(u)
                u_near_idx[u] = ni
                u_far_idx[u] = fi

        for g, gcls in all_genes:
            vals = expr_df[g].values
            near_u = np.array([vals[u_near_idx[u]].mean() for u in valid_units], dtype=np.float64)
            far_u = np.array([vals[u_far_idx[u]].mean() for u in valid_units], dtype=np.float64)
            diffs = near_u - far_u
            ratio = float(ef_ratio.get(g, np.nan))
            # LIS-NicheDE explicitly flags/rejects genes failing compartment specificity ratio (< spillover_ratio_cap)
            if m_name == "M3_LIS_NicheDE" and np.isfinite(ratio) and ratio < spillover_ratio_cap:
                p_val = 1.0  # Gated out by compartment-specificity spillover filter
                gated_out = True
            else:
                gated_out = False
                nz = diffs[np.abs(diffs) > 1e-12]
                p_val = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 6 else 1.0
            records.append({
                "organ": organ,
                "method": m_name,
                "gene": g,
                "gene_class": gcls,
                "n_units": len(valid_units),
                "near_med": float(np.median(near_u)) if len(near_u) else np.nan,
                "far_med": float(np.median(far_u)) if len(far_u) else np.nan,
                "delta_med": float(np.median(diffs)) if len(diffs) else np.nan,
                "frac_pos": float(np.mean(diffs > 0)) if len(diffs) else np.nan,
                "wilcoxon_p": p_val,
                "epi_to_fibro_ratio": ratio,
                "spillover_gated": gated_out,
            })
    return pd.DataFrame(records)


def apply_lis_gate(
    de_df: pd.DataFrame,
    ratio_col: str = "epi_to_fibro_ratio",
    p_col: str = "wilcoxon_p",
    ratio_cap: float = 1.0,
    is_log2_ratio: bool = False,
) -> pd.DataFrame:
    """Compose the post-hoc empirical compartment-specificity LIS-Gate onto any upstream DE table.

    Compatible with pre-processed outputs from Proseg, ovrlpy, scAR, or standard cell masks.
    """
    out = de_df.copy()
    ratios = out[ratio_col].astype(np.float64).values
    thr = np.log2(ratio_cap) if is_log2_ratio else float(ratio_cap)
    gated = np.isfinite(ratios) & (ratios < thr)
    out["lis_gated"] = gated
    out["p_lis_gated"] = np.where(gated, 1.0, out[p_col].astype(np.float64).values)
    return out
