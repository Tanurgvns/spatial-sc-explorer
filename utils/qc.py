"""
qc.py
QC metric computation, filtering, normalization and HVG selection for
single-cell / spatial AnnData objects.
"""

import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt


def guess_mito_prefix(adata):
    """Heuristic: human genes are 'MT-', mouse genes are 'mt-'."""
    var_names = adata.var_names
    if any(v.startswith("MT-") for v in var_names):
        return "MT-"
    if any(v.startswith("mt-") for v in var_names):
        return "mt-"
    return None


def compute_qc_metrics(adata):
    """Annotate mito genes and compute standard QC metrics in-place."""
    mito_prefix = guess_mito_prefix(adata)
    if mito_prefix is not None:
        adata.var["mt"] = adata.var_names.str.startswith(mito_prefix)
    else:
        adata.var["mt"] = False

    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True
    )
    return adata, mito_prefix


def filter_cells_genes(adata, min_genes=200, min_cells=3, max_pct_mt=20.0,
                        max_counts=None):
    """Apply standard QC filters. Returns (adata, n_before, n_after)."""
    n_before = adata.n_obs
    sc.pp.filter_cells(adata, min_genes=min_genes)
    sc.pp.filter_genes(adata, min_cells=min_cells)
    adata = adata[adata.obs["pct_counts_mt"] <= max_pct_mt].copy()
    if max_counts is not None:
        adata = adata[adata.obs["total_counts"] <= max_counts].copy()
    n_after = adata.n_obs
    return adata, n_before, n_after


def normalize_and_hvg(adata, target_sum=1e4, n_top_genes=2000, flavor="seurat"):
    """Normalize, log-transform, select HVGs, and keep a raw copy."""
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    adata.raw = adata
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, flavor=flavor)
    return adata


def run_pca_neighbors_cluster(adata, n_pcs=30, n_neighbors=15, resolution=1.0,
                               use_hvg=True, cluster_key="leiden"):
    """PCA -> neighbors graph -> Leiden clustering -> UMAP."""
    adata_use = adata[:, adata.var["highly_variable"]].copy() if use_hvg and \
        "highly_variable" in adata.var else adata

    sc.pp.scale(adata_use, max_value=10)
    sc.tl.pca(adata_use, n_comps=min(n_pcs, adata_use.n_obs - 1, adata_use.n_vars - 1),
              svd_solver="arpack")

    # propagate PCA results back onto the full adata
    adata.obsm["X_pca"] = adata_use.obsm["X_pca"]
    adata.uns["pca"] = adata_use.uns["pca"]
    adata.varm = adata.varm if hasattr(adata, "varm") else {}

    sc.pp.neighbors(adata, n_neighbors=n_neighbors, use_rep="X_pca")
    sc.tl.leiden(adata, resolution=resolution, key_added=cluster_key)
    sc.tl.umap(adata)
    return adata


def qc_violin_figure(adata):
    """3-panel QC violin plot: total_counts, n_genes_by_counts, pct_counts_mt."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    metrics = [("total_counts", "Total counts / cell"),
               ("n_genes_by_counts", "Genes detected / cell"),
               ("pct_counts_mt", "% mitochondrial counts")]
    for ax, (col, title) in zip(axes, metrics):
        vals = adata.obs[col].values
        parts = ax.violinplot(vals, showmeans=True, showextrema=True)
        for pc in parts["bodies"]:
            pc.set_facecolor("steelblue")
            pc.set_alpha(0.6)
        jitter = np.random.normal(1, 0.03, size=len(vals))
        ax.scatter(jitter, vals, s=3, color="navy", alpha=0.25)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks([])
        ax.grid(True, axis="y", alpha=0.3, linestyle="--")
    fig.suptitle("Quality-Control Metrics", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig
