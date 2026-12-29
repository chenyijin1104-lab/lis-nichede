"""AnnData / Scanpy native interface for LIS-NicheDE."""
from __future__ import annotations

from typing import Sequence
import numpy as np
import pandas as pd
from scipy import sparse

from .spatial import apply_lis_gate, run_paired_niche_de

DEFAULT_STROMAL_NEG_CTRLS: tuple[str, ...] = (
    "COL1A1", "COL1A2", "COL3A1", "FN1", "POSTN",
    "PDGFRB", "TGFB1", "DCN", "LUM", "ACTA2",
)


def _bh_fdr(pvals: np.ndarray) -> np.ndarray:
    """Two-sided Benjamini-Hochberg step-up adjusted q-values."""
    p = np.asarray(pvals, dtype=np.float64)
    n = len(p)
    if n == 0:
        return np.array([], dtype=np.float64)
    q = np.full(n, np.nan, dtype=np.float64)
    valid = np.isfinite(p)
    if not np.any(valid):
        return q
    pv = np.clip(p[valid], 0.0, 1.0)
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = adj
    q[valid] = out
    return q


def _to_dense_subset(adata, genes: list[str], layer: str | None = None) -> pd.DataFrame:
    """Extract only requested genes as a float64 DataFrame without densifying full X."""
    var_idx = [adata.var_names.get_loc(g) for g in genes]
    mat = adata.layers[layer] if layer is not None else adata.X
    sub = mat[:, var_idx]
    if sparse.issparse(sub):
        arr = sub.toarray().astype(np.float64, copy=False)
    else:
        arr = np.asarray(sub, dtype=np.float64)
    return pd.DataFrame(arr, index=adata.obs_names, columns=genes)


def run_lis_nichede_adata(
    adata,
    unit_col: str,
    cell_type_col: str,
    normal_epi_types: Sequence[str],
    niche_types: Sequence[str],
    target_genes: Sequence[str],
    lesion_epi_types: Sequence[str] = (),
    immune_types: Sequence[str] = (),
    neg_ctrl_genes: Sequence[str] | None = None,
    spatial_key: str = "spatial",
    xy_cols: tuple[str, str] | None = None,
    layer: str | None = None,
    organ: str = "Spatial_Tissue",
    r_near: float = 30.0,
    r_far: float = 80.0,
    r_lesion_excl: float = 30.0,
    r_immune_excl: float = 20.0,
    min_cells_per_arm: int = 5,
    spillover_ratio_cap: float = 1.0,
    key_added: str | None = "lis_nichede",
    inplace: bool = True,
) -> pd.DataFrame:
    """Run LIS-NicheDE directly on a Scanpy/Squidpy AnnData object.

    Parameters
    ----------
    adata : anndata.AnnData
        Single-cell spatial AnnData with coordinates in ``adata.obsm[spatial_key]``
        (in microns) or explicit ``xy_cols`` in ``adata.obs``.
    unit_col : str
        Column in ``adata.obs`` identifying independent biological units
        (e.g., ``patient``, ``biopsy``, ``donor``, or ``fov``).
    cell_type_col : str
        Column in ``adata.obs`` holding cell-type labels.
    normal_epi_types : Sequence[str]
        Morphologically normal target epithelial label(s).
    niche_types : Sequence[str]
        Adjacent stromal/myofibroblast niche cell label(s).
    target_genes : Sequence[str]
        Candidate epithelial target genes to test.
    lesion_epi_types : Sequence[str], optional
        Already-transitioned lesion epithelial label(s) excluded within ``r_lesion_excl``.
    immune_types : Sequence[str], optional
        Immune infiltrate label(s) excluded within ``r_immune_excl``.
    neg_ctrl_genes : Sequence[str] or None, optional
        Opposite-compartment negative-control genes (defaults to canonical stromal ECM markers).
    spatial_key : str, default ``"spatial"``
        Key in ``adata.obsm`` containing 2D ``(x, y)`` micron coordinates.
    xy_cols : tuple[str, str] or None, optional
        Explicit ``(x_col, y_col)`` in ``adata.obs``; overrides ``spatial_key`` if set.
    layer : str or None, optional
        Layer in ``adata.layers`` to use instead of ``adata.X``.
    key_added : str or None, default ``"lis_nichede"``
        Key under ``adata.uns`` where the result DataFrame is stored when ``inplace=True``.

    Returns
    -------
    pd.DataFrame
        Unit-paired results across ``M1_Naive_AllEpi``, ``M2_NormalEpi_NoIso``, and
        ``M3_LIS_NicheDE``, with within-method Benjamini-Hochberg ``q_bh`` and
        ``log2_epi_to_fibro`` ratios.
    """
    if neg_ctrl_genes is None:
        neg_ctrl_genes = [g for g in DEFAULT_STROMAL_NEG_CTRLS if g in adata.var_names]
    tgt = [g for g in dict.fromkeys(target_genes) if g in adata.var_names]
    neg = [g for g in dict.fromkeys(neg_ctrl_genes) if g in adata.var_names and g not in tgt]
    genes = tgt + neg
    if not genes:
        raise ValueError("None of target_genes or neg_ctrl_genes found in adata.var_names.")

    expr_df = _to_dense_subset(adata, genes, layer=layer)
    meta_df = pd.DataFrame({unit_col: adata.obs[unit_col].values}, index=adata.obs_names)
    if xy_cols is not None:
        meta_df["_lis_x"] = adata.obs[xy_cols[0]].astype(np.float64).values
        meta_df["_lis_y"] = adata.obs[xy_cols[1]].astype(np.float64).values
    else:
        if spatial_key not in adata.obsm:
            raise KeyError(f"adata.obsm['{spatial_key}'] not found; pass xy_cols or spatial_key.")
        coords = np.asarray(adata.obsm[spatial_key], dtype=np.float64)
        meta_df["_lis_x"] = coords[:, 0]
        meta_df["_lis_y"] = coords[:, 1]

    ct = adata.obs[cell_type_col].astype(str)
    norm_mask = ct.isin(set(normal_epi_types)).values
    les_mask = ct.isin(set(lesion_epi_types)).values if lesion_epi_types else np.zeros(len(ct), dtype=bool)
    epi_mask = norm_mask | les_mask
    niche_mask = ct.isin(set(niche_types)).values
    imm_mask = ct.isin(set(immune_types)).values if immune_types else np.zeros(len(ct), dtype=bool)

    res = run_paired_niche_de(
        expr_df=expr_df,
        meta_df=meta_df,
        target_genes=tgt,
        neg_ctrl_genes=neg,
        unit_col=unit_col,
        xy_cols=("_lis_x", "_lis_y"),
        epi_mask=epi_mask,
        normal_epi_mask=norm_mask,
        lesion_epi_mask=les_mask,
        niche_mask=niche_mask,
        immune_mask=imm_mask,
        organ=organ,
        r_near=r_near,
        r_far=r_far,
        r_lesion_excl=r_lesion_excl,
        r_immune_excl=r_immune_excl,
        min_cells_per_arm=min_cells_per_arm,
        spillover_ratio_cap=spillover_ratio_cap,
    )
    if not res.empty:
        res["log2_epi_to_fibro"] = np.log2(np.clip(res["epi_to_fibro_ratio"].values, 1e-12, 1e12))
        res["q_bh"] = 1.0
        for m_name, grp in res.groupby("method").groups.items():
            res.loc[grp, "q_bh"] = _bh_fdr(res.loc[grp, "wilcoxon_p"].values)
    if inplace and key_added:
        adata.uns[key_added] = res
    return res
