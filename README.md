# Single-Cell + Spatial Integration Explorer

A Streamlit app for exploring 10x Genomics **Visium** and **Xenium** data end-to-end:
QC → normalization → PCA/clustering → an MD-style **PCA report** panel (free-energy-landscape
style density, gene correlation matrix, variance chart, projection KDEs) → spatial
visualization → neighborhood enrichment → reference-based cell-type deconvolution.

## Install

```bash
pip install -r requirements.txt
```

`squidpy` pulls in `leidenalg`/`igraph` for clustering and neighborhood enrichment;
if you hit build issues on Apple Silicon, install via conda instead:
`conda install -c conda-forge squidpy scanpy leidenalg python-igraph`.

## Run

```bash
streamlit run app.py
```

## Using the app

1. **Load spatial sample** — zip the sample's output folder and upload it:
   - **Visium**: the SpaceRanger `outs/` folder (must contain
     `filtered_feature_bc_matrix.h5` and a `spatial/` subfolder with
     `scalefactors_json.json`, `tissue_positions.csv`, and the hires/lowres images).
   - **Xenium**: the Xenium output folder (must contain `cell_feature_matrix.h5`
     and `cells.parquet` or `cells.csv.gz`).
   - Or upload a plain `.h5ad` (AnnData) file directly.
   - Format is auto-detected, or you can force it in the dropdown.

2. **Set QC / normalization / clustering parameters** in the sidebar, then click
   **▶ Run full pipeline**. This runs, in order:
   - QC metric calculation (auto-detects human `MT-` / mouse `mt-` mito genes)
   - Cell/gene filtering (min genes, min cells, max % mito)
   - Normalization (CPM-style total-count + log1p) and HVG selection
   - Scaling → PCA → kNN graph → Leiden clustering → UMAP

3. Explore the tabs:
   - **QC** — violin plots of counts/genes/%mito
   - **PCA Report** — 2×2 report styled after MD essential-dynamics figures:
     cell-state density landscape (PC1/PC2), top-loading-gene correlation matrix,
     explained-variance bars + cumulative curve, PC1/PC2 projection KDEs
   - **Clustering / UMAP** — cluster UMAP + gene-expression UMAP + cluster sizes
   - **Spatial** — tissue-coordinate plots by cluster or by gene
   - **Neighborhood Enrichment** — squidpy spatial neighbor graph + permutation
     z-scores between cluster pairs, plotted as a correlation-style heatmap
   - **Deconvolution** — upload a reference single-cell `.h5ad` with a cell-type
     column in `.obs`; the app builds a marker-gene signature matrix (Wilcoxon
     rank-genes per type) and solves per-spot NNLS to estimate cell-type
     proportions, visualized as a cluster×type heatmap, stacked composition bars,
     and spatial pie-glyphs.

4. Download the processed `.h5ad`, the PCA report PNG, or the deconvolution
   proportions CSV from the relevant tab/sidebar.

## Notes & limitations

- The deconvolution method here is a lightweight NNLS-on-marker-genes approach —
  good for quick exploration, not a replacement for cell2location/RCTD/Tangram
  in a publication pipeline.
- Xenium files load via `squidpy.read.xenium` when possible, with a manual
  `cell_feature_matrix.h5` + `cells.parquet/csv.gz` fallback.
- Large Xenium/Visium datasets: spatial and pie-glyph plots subsample points for
  rendering speed (configurable via the "max points" sliders).
- All heavy computation (PCA, clustering, neighborhood enrichment, deconvolution)
  is triggered explicitly by buttons so the app doesn't recompute on every widget
  interaction.
