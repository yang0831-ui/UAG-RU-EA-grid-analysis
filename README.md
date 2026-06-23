# UAG/RU/EA grid-level analysis minimal release

This is a lightweight GitHub release package for the Shanghai 500 m grid analysis.

## Core concepts

- `RU` = routine use, the final z-standardised physical/routine-use surface.
- `EA` = experiential attention, the final z-standardised digital/experiential-attention surface.
- `UAG` = urban attention gap, defined as `EA - RU`.

## Package contents

- `code/`: selected scripts used to generate the main figures, OLS summaries, SHAP/ALE plots, and robustness checks.
- `data/`: grid-level derived data and selected result/source-data tables.
- `figures/`: lightweight PNG/SVG versions of representative figures.

## Data note

The package contains derived grid-level data and model outputs only. It does not include raw geotagged social-media records, raw raster datasets, full shapefile folders, temporary caches, TIFF exports, or large intermediate files.

## Recommended starting points

- `data/derived_grid_metrics_with_uag.csv`: main 500 m grid-level analytical table.
- `data/ols_RU_EA_UAG_coefficients_HC3.csv`: OLS coefficients for RU, EA, and UAG.
- `data/UAG_ALE_shape_typology.csv`: ALE response-shape classification and transition/reference points.
- `figures/Figure4_RU_EA_grid_scatter_UAG_labels.png`: RU-EA scatter with the 45-degree identity line.
- `figures/Figure5_UAG_SHAP_beeswarm_readable.png`: SHAP beeswarm for UAG.
- `figures/FigureS_UAG_15panel_ALE_transition_xaxislabels_clean.png`: 15-panel ALE plot for UAG.

## Reproducibility note

Several scripts were originally run in a local Windows project structure and may contain absolute paths. To rerun them from this release package, update the `ROOT` path near the top of each script to the package or project location.

