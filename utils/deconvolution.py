"""
deconvolution.py
Lightweight marker-based deconvolution: builds a cell-type expression
signature from a reference single-cell AnnData (with cell-type labels),
then estimates per-spot / per-cell cell-type proportions in a spatial
AnnData via non-negative least squares (NNLS) on shared marker genes.

This is a fast, dependency-light stand-in for heavier tools
(cell2location, RCTD, Tangram, ...) — good for exploratory analysis.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scanpy as sc
from scipy.optimize import nnls


def build_signature_matrix(ref_adata, cell_type_key, n_marker_genes=50):
    """
    Rank marker genes per cell type (Wilcoxon) on the reference, then build
    a genes x cell_types mean-expression signature matrix restricted to the
    union of markers.

    Returns (signature_df, marker_genes)
    """
    ref = ref_adata.copy()
    if ref.X.min() < 0:
        raise ValueError("Reference matrix appears already scaled/centred; "
                          "please provide log-normalized (non-negative) data.")

    sc.tl.rank_genes_groups(ref, groupby=cell_type_key, method="wilcoxon",
                             n_genes=n_marker_genes)

    cell_types = list(ref.obs[cell_type_key].astype("category").cat.categories)
    marker_genes = sorted(set(
        g for ct in cell_types for g in ref.uns["rank_genes_groups"]["names"][ct][:n_marker_genes]
    ))

    sig = pd.DataFrame(index=marker_genes, columns=cell_types, dtype=float)
    for ct in cell_types:
        mask = (ref.obs[cell_type_key] == ct).values
        X = ref[mask, marker_genes].X
        X = X.toarray() if sp.issparse(X) else np.asarray(X)
        sig[ct] = X.mean(axis=0)

    return sig, marker_genes


def deconvolve_spots(spatial_adata, signature_df, layer=None):
    """
    Solve non-negative least squares per spot/cell against the signature
    matrix, on the intersection of genes present in both datasets.

    Returns a DataFrame (obs_names x cell_types) of proportions summing to 1.
    """
    common_genes = [g for g in signature_df.index if g in spatial_adata.var_names]
    if len(common_genes) < 10:
        raise ValueError(
            f"Only {len(common_genes)} marker genes overlap with the spatial "
            "dataset — too few for reliable deconvolution."
        )

    sig = signature_df.loc[common_genes].to_numpy()  # genes x cell_types
    X = spatial_adata[:, common_genes].layers[layer] if layer else spatial_adata[:, common_genes].X
    X = X.toarray() if sp.issparse(X) else np.asarray(X)

    n_spots, n_types = X.shape[0], sig.shape[1]
    props = np.zeros((n_spots, n_types))
    for i in range(n_spots):
        y = X[i, :]
        coef, _ = nnls(sig, y)
        total = coef.sum()
        props[i] = coef / total if total > 0 else np.zeros(n_types)

    return pd.DataFrame(props, index=spatial_adata.obs_names, columns=signature_df.columns), common_genes


def mean_proportion_by_cluster(props_df, cluster_series):
    """Average deconvolved proportions within each spatial cluster."""
    df = props_df.copy()
    df["_cluster"] = cluster_series.values
    return df.groupby("_cluster").mean()
