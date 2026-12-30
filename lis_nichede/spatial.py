"""LIS-NicheDE: Lateral-Isolated Subcellular Spatial Niche Differential Expression."""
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


def _compute_ef_ratios(
    expr_df: pd.DataFrame,
    genes: list[str],
    epi_mask: np.ndarray,
    niche_mask: np.ndarray,
    is_log1p: bool = False,
) -> dict[str, float]:
    """Compute global epithelial-to-fibroblast mean expression ratios with clean 0/0 handling."""
    sub_epi = expr_df.loc[epi_mask, genes]
    sub_fib = expr_df.loc[niche_mask, genes]
    if is_log1p:
        epi_means = np.expm1(sub_epi.to_numpy(dtype=np.float64)).mean(axis=0)
        fib_means = np.expm1(sub_fib.to_numpy(dtype=np.float64)).mean(axis=0)
    else:
        epi_means = sub_epi.to_numpy(dtype=np.float64).mean(axis=0)
        fib_means = sub_fib.to_numpy(dtype=np.float64).mean(axis=0)

    out: dict[str, float] = {}
    for g, em, fm in zip(genes, epi_means, fib_means):
        if not np.isfinite(em) or not np.isfinite(fm) or (em <= 0.0 and fm <= 0.0):
            out[g] = float("nan")
        elif fm <= 0.0:
            out[g] = float("inf")
        else:
            out[g] = float(em / fm)
    return out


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
    min_nonzero_units: int = 5,
    spillover_ratio_cap: float = 1.0,
    is_log1p: bool = False,
) -> pd.DataFrame:
    """Benchmark 3 spatial niche-DE estimators side-by-side on identical cells:
      M1_Naive_AllEpi: All epithelial cells (<= r_near vs > r_far from niche)
      M2_NormalEpi_NoIso: Normal epithelial cells only, without lateral exclusion
      M3_LIS_NicheDE: Laterally isolated normal epithelium (> r_lesion_excl from lesion,
                      > r_immune_excl from immune) + empirical Epi/Fibro spillover gate (> spillover_ratio_cap)
    """
    all_genes = [(g, "Epithelial_Target") for g in target_genes if g in expr_df.columns] + [
        (g, "Stromal_Spillover_NegCtrl") for g in neg_ctrl_genes if g in expr_df.columns
    ]
    if not all_genes:
        return pd.DataFrame()

    gene_names = [g for g, _ in all_genes]
    ef_ratio = _compute_ef_ratios(expr_df, gene_names, epi_mask, niche_mask, is_log1p=is_log1p)

    n = len(meta_df)
    d_niche = np.full(n, np.inf, dtype=np.float64)
    d_lesion = np.full(n, np.inf, dtype=np.float64)
    d_immune = np.full(n, np.inf, dtype=np.float64)
    xy = meta_df[list(xy_cols)].values.astype(np.float64)
    units = meta_df[unit_col].values

    for u in pd.unique(units):
        idx = np.where(units == u)[0]
        q_xy = xy[idx]
        d_niche[idx] = compute_nearest_distances(q_xy, xy[idx[niche_mask[idx]]])
        d_lesion[idx] = compute_nearest_distances(q_xy, xy[idx[lesion_epi_mask[idx]]])
        d_immune[idx] = compute_nearest_distances(q_xy, xy[idx[immune_mask[idx]]])

    method_masks = {
        "M1_Naive_AllEpi": epi_mask,
        "M2_NormalEpi_NoIso": normal_epi_mask,
        "M3_LIS_NicheDE": normal_epi_mask & (d_lesion > r_lesion_excl) & (d_immune > r_immune_excl),
    }

    records = []
    for m_name, m_mask in method_masks.items():
        near_all = m_mask & (d_niche <= r_near)
        far_all = m_mask & (d_niche > r_far)
        valid_units, u_near_idx, u_far_idx = [], {}, {}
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
            nz = diffs[np.abs(diffs) > 1e-12]
            p_raw = float(stats.wilcoxon(nz).pvalue) if len(nz) >= min_nonzero_units else 1.0
            ratio = float(ef_ratio.get(g, np.nan))
            gated_out = bool(m_name == "M3_LIS_NicheDE" and (np.isnan(ratio) or ratio <= spillover_ratio_cap))
            p_val = 1.0 if gated_out else p_raw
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
                "wilcoxon_p_raw": p_raw,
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

    Requires strict inequality ``ratio > ratio_cap`` (or ``log2_ratio > log2(ratio_cap)``);
    genes with ``-inf`` (zero epithelial expression), ``NaN`` (0/0 unexpressed), or
    ``<= threshold`` are gated out (``lis_gated = True``, ``p_lis_gated = 1.0``).
    """
    out = de_df.copy()
    ratios = out[ratio_col].astype(np.float64).values
    thr = float(np.log2(ratio_cap)) if is_log2_ratio else float(ratio_cap)
    gated = np.isnan(ratios) | (ratios <= thr)
    out["lis_gated"] = gated
    out["p_lis_gated"] = np.where(gated, 1.0, out[p_col].astype(np.float64).values)
    return out
