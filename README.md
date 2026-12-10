# Single-Cell + Spatial Integration Explorer

A Streamlit app for exploring 10x Genomics **Visium** and **Xenium** data end-to-end:
QC → normalization → PCA/clustering → an MD-style PCA report panel → spatial
visualization → neighbourhood enrichment → reference-based cell-type deconvolution.

**Live app:** https://spatial-sc-explorer.streamlit.app/

## Features

| Module | What it does |
|---|---|
| **Quality control** | Auto-detects human `MT-` / mouse `mt-` genes; violin plots; cell/gene filtering with before/after counts |
| **PCA report** | 2×2 panel styled after MD essential-dynamics figures: density landscape (PC1/PC2), top-loading gene correlations, explained variance, projection KDEs. Exportable PNG |
| **Clustering & UMAP** | Leiden clusters, gene-expression UMAP (defaults to the top HVG), cluster sizes |
| **Spatial** | Clusters and gene expression on tissue coordinates |
| **Neighbourhood enrichment** | Squidpy spatial graph + permutation z-scores between cluster pairs, exportable heatmap |
| **Deconvolution** | Wilcoxon marker-gene signature matrix from a reference `.h5ad` + per-spot NNLS; heatmap, stacked bars, spatial pie glyphs, CSV export |

## Install

```bash
pip install -r requirements.txt
```

The UI needs **Streamlit ≥ 1.48**. Add `streamlit>=1.48` to `requirements.txt`.

`squidpy` pulls in `leidenalg` / `igraph`. On Apple Silicon, if builds fail, use conda:
`conda install -c conda-forge squidpy scanpy leidenalg python-igraph`.

## Run

```bash
streamlit run app.py
```

The theme lives in `.streamlit/config.toml`. Commit this file so Streamlit Cloud uses it too. It also raises the upload limit to 1 GB.

## Using the app

1. **Load a sample** (sidebar → *1 · Load spatial sample*)
   - **Visium:** zip of the SpaceRanger `outs/` folder (`filtered_feature_bc_matrix.h5` + `spatial/` with `scalefactors_json.json`, `tissue_positions.csv`, images)
   - **Xenium:** zip of the Xenium output folder (`cell_feature_matrix.h5` + `cells.parquet` or `cells.csv.gz`)
   - **AnnData:** a plain `.h5ad`
   - Format is auto-detected, or can be forced.
2. **Set parameters** in sections 2–4. These sit inside a form, so moving sliders doesn't recompute anything until you click **Run analysis pipeline**.
3. **Explore the tabs.** A progress tracker at the top shows which stages are done.
4. **(Optional) Deconvolve:** load a reference `.h5ad` in section 5. The app guesses which column holds the cell types (`cell_type`, `annotation`, …), and you can change it.
5. **Export:** processed `.h5ad` (sidebar), PCA report and enrichment PNGs, proportions CSV.

Re-running the pipeline with new parameters always starts from the **original raw counts**, so data is never normalized twice.

## Notes & limitations

- The NNLS-on-marker-genes deconvolution is for quick exploration. For publication pipelines, use cell2location, RCTD or Tangram instead.
- Xenium loads via `squidpy.read.xenium` when possible. If that fails, the app reads `cell_feature_matrix.h5` + cells table directly.
- Spatial and pie-glyph plots subsample large datasets to keep rendering fast. Adjust this with the "max spots" slider.
- Heavy computation (pipeline, enrichment, deconvolution) runs only when you click its button.
