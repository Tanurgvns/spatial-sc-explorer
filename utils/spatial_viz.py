"""
spatial_viz.py
Tissue-coordinate plots (cluster / gene expression) and neighborhood
enrichment analysis for spatial AnnData objects (Visium or Xenium).
"""

import numpy as np
import matplotlib.pyplot as plt
import scipy.sparse as sp

try:
    import squidpy as sq
except ImportError:
    sq = None


def has_tissue_image(adata):
    return "spatial" in adata.uns and isinstance(adata.uns["spatial"], dict) and len(adata.uns["spatial"]) > 0


def _get_hires_image_and_scale(adata):
    lib_id = list(adata.uns["spatial"].keys())[0]
    entry = adata.uns["spatial"][lib_id]
    img = None
    scale = 1.0
    if "images" in entry:
        img = entry["images"].get("hires", entry["images"].get("lowres"))
        key = "tissue_hires_scalef" if "hires" in entry["images"] else "tissue_lowres_scalef"
        scale = entry.get("scalefactors", {}).get(key, 1.0)
    return img, scale


def plot_spatial_categorical(adata, color_key, point_size=8, max_points=40000):
    """Scatter plot of spatial coordinates coloured by a categorical obs column."""
    coords = adata.obsm["spatial"]
    n = coords.shape[0]
    idx = np.arange(n)
    if n > max_points:
        idx = np.random.choice(n, max_points, replace=False)

    fig, ax = plt.subplots(figsize=(7, 7))

    if has_tissue_image(adata):
        img, scale = _get_hires_image_and_scale(adata)
        if img is not None:
            ax.imshow(img)
            xs, ys = coords[idx, 0] * scale, coords[idx, 1] * scale
        else:
            xs, ys = coords[idx, 0], coords[idx, 1]
    else:
        xs, ys = coords[idx, 0], coords[idx, 1]

    cats = adata.obs[color_key].astype("category")
    cmap = plt.get_cmap("tab20")
    for i, cat in enumerate(cats.cat.categories):
        m = (cats.values[idx] == cat)
        ax.scatter(xs[m], ys[m], s=point_size, color=cmap(i % 20),
                   label=str(cat), linewidths=0, alpha=0.85)

    ax.set_title(f"Spatial distribution — {color_key}", fontsize=12, fontweight="bold")
    ax.legend(fontsize=6, ncol=2, markerscale=2, loc="upper right",
             bbox_to_anchor=(1.32, 1.0))
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    return fig


def plot_spatial_continuous(adata, gene, point_size=8, max_points=40000, layer=None):
    """Scatter plot of spatial coordinates coloured by expression of one gene."""
    if gene not in adata.var_names:
        raise ValueError(f"Gene '{gene}' not found in this dataset.")

    coords = adata.obsm["spatial"]
    n = coords.shape[0]
    idx = np.arange(n)
    if n > max_points:
        idx = np.random.choice(n, max_points, replace=False)

    X = adata[:, gene].layers[layer] if layer else adata[:, gene].X
    vals = X.toarray().ravel() if sp.issparse(X) else np.asarray(X).ravel()

    fig, ax = plt.subplots(figsize=(7, 7))
    if has_tissue_image(adata):
        img, scale = _get_hires_image_and_scale(adata)
        if img is not None:
            ax.imshow(img)
            xs, ys = coords[idx, 0] * scale, coords[idx, 1] * scale
        else:
            xs, ys = coords[idx, 0], coords[idx, 1]
    else:
        xs, ys = coords[idx, 0], coords[idx, 1]

    sca = ax.scatter(xs, ys, c=vals[idx], s=point_size, cmap="viridis", linewidths=0)
    fig.colorbar(sca, ax=ax, fraction=0.046, pad=0.04, label=f"{gene} expression")
    ax.set_title(f"Spatial expression — {gene}", fontsize=12, fontweight="bold")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    return fig


def neighborhood_enrichment(adata, cluster_key="leiden", n_neighs=6, n_perms=100, seed=0):
    """
    Build the spatial neighbor graph and compute squidpy's neighborhood
    enrichment z-scores between cluster pairs. Returns (zscore_matrix, categories).
    """
    if sq is None:
        raise ImportError("squidpy is required for neighborhood enrichment analysis.")

    sq.gr.spatial_neighbors(adata, n_neighs=n_neighs, coord_type="generic")
    sq.gr.nhood_enrichment(adata, cluster_key=cluster_key, n_perms=n_perms, seed=seed)
    zscore = adata.uns[f"{cluster_key}_nhood_enrichment"]["zscore"]
    categories = list(adata.obs[cluster_key].astype("category").cat.categories)
    return zscore, categories


def plot_neighborhood_enrichment(zscore, categories):
    """Heatmap of the neighborhood-enrichment z-score matrix (cross-corr. style)."""
    fig, ax = plt.subplots(figsize=(7, 6))
    vmax = np.nanmax(np.abs(zscore))
    im = ax.imshow(zscore, cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                  aspect="auto", origin="lower", interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Enrichment z-score")
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, rotation=90, fontsize=8)
    ax.set_yticks(range(len(categories)))
    ax.set_yticklabels(categories, fontsize=8)
    ax.set_title("Spatial Neighborhood Enrichment", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig
