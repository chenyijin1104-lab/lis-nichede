# LIS-NicheDE: Lateral-Isolated Subcellular Spatial Niche Differential Expression

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)
[![CI](https://github.com/chenyijin1104-lab/lis-nichede/actions/workflows/ci.yml/badge.svg)](https://github.com/chenyijin1104-lab/lis-nichede/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25758449.svg)](https://doi.org/10.5281/zenodo.25758449)

`lis_nichede` (`v0.3.1`) is an open-source, Scanpy/AnnData-native Python package and reproducible multi-organ analysis archive for separating epithelial-intrinsic microenvironmental signaling from lateral and 3D axial transcript-segmentation spillover in subcellular spatial transcriptomics (10x Xenium, NanoString CosMx, MERFISH).

## Core Methodological Safeguards

Standard proximity-based spatial differential expression compares target epithelial cells near versus far from adjacent fibroblasts. In dense human tissues, optical blur, nuclear-expansion masks, and 3D axial overlap leak stromal transcripts (`COL1A1`, `FN1`, `PDGFRB`, `POSTN`, `TGFB1`, `DCN`, `LUM`, `ACTA2`), immune transcripts, and adjacent lesion epithelial transcripts (`KRT17`, `HAVCR1`) into morphologically normal epithelial masks, driving 60%–100% ECM false-positive rates even after physical nuclear truncation or 3D transcript re-segmentation.

`LIS-NicheDE` addresses spillover through three deterministic layers:
1. **Zero-overlap spatial exclusion buffers**: Restricts test cells to morphologically normal target epithelium located simultaneously `> r_lesion_excl` (default `30 μm`) from already-transitioned lesion epithelium and `> r_immune_excl` (default `20 μm`) from immune infiltrates via exact within-unit Euclidean `cKDTree` geometry.
2. **Paired biological-unit inference**: Aggregates near-niche (`≤ r_near`) and far-niche (`> r_far`) cells strictly within independent patients, biopsies, donors, or non-overlapping FOVs (`min_cells_per_arm >= 5`) before applying two-sided paired Wilcoxon signed-rank tests with Benjamini-Hochberg FDR control.
3. **Empirical compartment-specificity spillover gate (`LIS-Gate`)**: Computes the global epithelial-to-fibroblast mean expression ratio across the section and gates out stroma-enriched transcripts below `spillover_ratio_cap` (default `1.0`, i.e., `log2(Epi/Fib) <= 0.0`). Can be run matrix-only in milliseconds or composed post-hoc via `apply_lis_gate` on top of upstream re-segmentation or ambient-RNA tools (`Proseg`, `ovrlpy`, `scAR`).

## Installation

Install directly from GitHub with optional `AnnData`/Scanpy support:

```bash
pip install "lis-nichede[spatial] @ git+https://github.com/chenyijin1104-lab/lis-nichede.git"
```

Or install locally in editable mode with test dependencies:

```bash
git clone https://github.com/chenyijin1104-lab/lis-nichede.git
cd lis-nichede
pip install -e ".[dev]"
```

## Quick Start (One-Line Scanpy / AnnData API)

```python
from lis_nichede import run_lis_nichede_adata

# adata.obsm["spatial"] stores (x, y) micron coordinates; adata.X may be sparse or dense
results = run_lis_nichede_adata(
    adata,
    unit_col="donor",
    cell_type_col="cell_type",
    normal_epi_types=["Normal_PT"],
    lesion_epi_types=["Injured_HAVCR1_PT"],
    niche_types=["CTHRC1_Myofibroblast"],
    immune_types=["Macrophage", "T_cell"],
    target_genes=["ITGB6", "ITGAV", "SOX4", "GDF15", "TPM1", "LAMC2"],
    organ="Human_Kidney_Spatial",
)
# Results are also stored in adata.uns["lis_nichede"] with BH-FDR q_bh
print(results[results["method"] == "M3_LIS_NicheDE"])
```

Post-hoc composition on top of upstream decontamination outputs (`Proseg`, `ovrlpy`, `scAR`):

```python
from lis_nichede import apply_lis_gate

gated_df = apply_lis_gate(
    upstream_de_df,
    ratio_col="log2_epi_fib_ratio",
    p_col="q_upstream",
    ratio_cap=1.0,
    is_log2_ratio=True,
)
```

Run the bundled 2-second reproducible demo (Scanpy `AnnData` + authentic 18-biopsy `GSE286184` post-hoc verification):

```bash
python examples/quickstart_anndata.py
```

## Identical-Coordinate Third-Party Benchmark (`GSE286184`, 18 Kidney Xenium Biopsies)

Across `18` deduplicated human kidney Xenium biopsies (`313,693` QC cells, `17,337,193` `qv >= 20` mRNAs, `50` genes; `5` canonical ECM controls, `12` immune/endothelial controls, `6` active / `7` total tubular injury targets):

| Method | Input Required | ECM FP (`/5`) | All-Neg FP (`/17`) | Active-6 TP | Active-6 F1 | All-7 F1 | 18-Biopsy Wall Time | Peak Memory |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw Xenium Full-Cell | Matrix | 5 (100%) | 6 (35.3%) | 6 | 0.667 | 0.632 | 0.116 s (19.0 s disk) | 3.5 MB heap (754 MB RSS) |
| Physical Nucleus-Only (drops 54.4% mRNAs) | Transcripts | 5 (100%) | 7 (41.2%) | 6 | 0.632 | 0.600 | 1.779 s (17.3 s disk) | 44.1 MB heap |
| Proseg v3.2.0 (Expected, 12-thread Rust) | 3D Transcripts | 5 (100%) | 11 (64.7%) | 6 | 0.522 | 0.500 | 6,063.8 s | 3.82 GB OS RSS |
| Proseg v3.2.0 (Self-Typed, n = 16 biopsies) | 3D Transcripts | 5 (100%) | 7 (41.2%) | 6 (7/7 All-7) | 0.632 | 0.667 | 6,063.8 s | 3.82 GB OS RSS |
| ovrlpy v0.2.1 (`VSI < 0.7`) | 3D Transcripts | 5 (100%) | 6 (35.3%) | 5 | 0.588 | 0.556 | 1,499.5 s | 3.94 GB heap |
| ResolVI (`scvi-tools v1.4.2`, GPU) | Matrix + GPU | 3 (60%) | 3 (17.6%) | 3 | 0.500 | 0.462 | 1,177.3 s | 445.5 MB Py + GPU |
| scAR (`UNASSIGNED` ambient NB, GPU) | Matrix + Unassigned | 5 (100%) | 6 (35.3%) | 6 | 0.667 | 0.632 | 894.3 s | 203.1 MB Py + GPU |
| 15-μm Spatial-Lag OLS | Matrix | 1 (20%) | 1 (5.9%) | 4 | 0.727 | 0.667 | 1.972 s | 34.5 MB heap |
| **LIS-Gate (Matrix-Only; 2-fold disjoint: 0/19 & 1/19 FP)** | **Matrix** | **0 (0%)** | **0 (0%)** | **4** | **0.800** | **0.727** | **0.131 s (17.2 s disk)** | **3.5 MB heap (754 MB RSS)** |
| **Proseg v3.2.0 (Self-Typed) + LIS-Gate** | 3D Transcripts | **0 (0%)** | **0 (0%)** | **4 (5/7 All-7)** | **0.800** | **0.833** | 6,063.9 s | 3.82 GB OS RSS |
| **scAR + LIS-Gate (`JUN` +0.024 boundary)** | Matrix + Unassigned | **0 (0%)** | **0 (0%)** | **5** | **0.909** | **0.833** | 894.5 s | 203.1 MB Py + GPU |

## Repository Structure

- `lis_nichede/`: Installable Python package (`spatial.py` array/DataFrame engine, `anndata_api.py` Scanpy/AnnData wrapper, `apply_lis_gate` post-hoc composer).
- `examples/`: Self-contained 2-second `quickstart_anndata.py` demo and authentic `GSE286184` 50-gene summary CSV.
- `tests/`: Automated `pytest` verification suite covering 2D KD-tree geometry, sparse/dense `AnnData` parity, spillover rejection, and post-hoc gating.
- `reproducibility_scripts/` (or `scripts/` in the offline peer-review zip): Full sanitized analysis, third-party benchmark, and 600-DPI figure-generation scripts accompanying the manuscript.

## Testing

```bash
pytest tests/ -v
```

## Citation and License

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.
