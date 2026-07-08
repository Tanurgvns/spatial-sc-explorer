"""
pca_report.py
A 2x2 "PCA Report" figure for single-cell/spatial data, styled after the
free-energy-landscape / cross-correlation / variance / KDE layout used in
quick_pca.py for MD trajectories — adapted here to cell-state space:

  Top-left     – Cell-State Landscape (PC1 vs PC2 density, Boltzmann-style
                 inversion of the point density), coloured by cluster
  Top-right    – Top-loading-gene correlation matrix
  Bottom-left  – Explained-variance bar chart + cumulative curve
  Bottom-right – PC1 / PC2 projection histograms + KDE
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde


def _kbt_landscape(pc1, pc2, n_bins=50, sigma=1.0, temperature=300.0):
    """Boltzmann inversion of a 2-D point-density histogram: F = -kT ln(rho)."""
    kBT = 0.008314462 * temperature
    pad_x = (pc1.max() - pc1.min()) * 0.20 + 1e-9
    pad_y = (pc2.max() - pc2.min()) * 0.20 + 1e-9
    rng = [[pc1.min() - pad_x, pc1.max() + pad_x],
           [pc2.min() - pad_y, pc2.max() + pad_y]]

    hist, xe, ye = np.histogram2d(pc1, pc2, bins=n_bins, range=rng, density=True)
    hist_s = gaussian_filter(hist, sigma=sigma)

    with np.errstate(divide="ignore", invalid="ignore"):
        F = np.where(hist_s > 0, -kBT * np.log(hist_s), np.nan)
    F -= np.nanmin(F)

    xc = 0.5 * (xe[:-1] + xe[1:])
    yc = 0.5 * (ye[:-1] + ye[1:])
    return F, xc, yc, xe, ye


def top_loading_genes(adata, n_genes=40, pc_idx=(0, 1)):
    """Return names of the genes with the largest |loading| on the given PCs."""
    if "PCs" not in adata.varm:
        return []
    loadings = adata.varm["PCs"][:, list(pc_idx)]
    score = np.abs(loadings).sum(axis=1)
    var_names = adata.var_names[adata.var["highly_variable"]] if \
        "highly_variable" in adata.var and adata.varm["PCs"].shape[0] == \
        adata.var["highly_variable"].sum() else adata.var_names
    order = np.argsort(score)[::-1][:n_genes]
    return list(np.array(var_names)[order])


def gene_correlation_matrix(adata, genes):
    """Pearson correlation matrix of expression for the given gene list."""
    import scipy.sparse as sp
    genes = [g for g in genes if g in adata.var_names]
    if len(genes) < 2:
        return None, []
    X = adata[:, genes].X
    X = X.toarray() if sp.issparse(X) else np.asarray(X)
    corr = np.corrcoef(X.T)
    return corr, genes


def plot_pca_report(adata, cluster_key="leiden", n_bins=50, sigma=1.0,
                     temperature=300.0, n_top_genes=40):
    """Build the 2x2 PCA report figure. Returns a matplotlib Figure."""
    if "X_pca" not in adata.obsm:
        raise ValueError("Run PCA first (utils.qc.run_pca_neighbors_cluster).")

    proj = adata.obsm["X_pca"]
    evr = adata.uns["pca"]["variance_ratio"]
    nc = len(evr)
    pc1, pc2 = proj[:, 0], proj[:, 1]

    F, xc, yc, xe, ye = _kbt_landscape(pc1, pc2, n_bins, sigma, temperature)

    fig = plt.figure(figsize=(15, 13))
    fig.suptitle("Single-Cell PCA Report — Cell-State Landscape",
                 fontsize=15, fontweight="bold")
    gs = GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.35,
                  top=0.93, bottom=0.06, left=0.08, right=0.96)

    ax_fel = fig.add_subplot(gs[0, 0])
    ax_cc = fig.add_subplot(gs[0, 1])
    ax_bar = fig.add_subplot(gs[1, 0])
    ax_kde = fig.add_subplot(gs[1, 1])

    # ---- Panel 1: Cell-State Landscape ------------------------------------
    F_plot = np.where(np.isnan(F), np.nanmax(F), F)
    XX, YY = np.meshgrid(xc, yc)
    levels = np.linspace(0, np.nanpercentile(F, 97), 30)

    cf = ax_fel.contourf(XX, YY, F_plot.T, levels=levels, cmap="RdYlBu_r", extend="max")
    ax_fel.contour(XX, YY, F_plot.T, levels=levels[::5], colors="k",
                   linewidths=0.4, alpha=0.5)
    cbar = fig.colorbar(cf, ax=ax_fel, fraction=0.046, pad=0.04)
    cbar.set_label("Pseudo free-energy (kJ mol⁻¹, density-based)", fontsize=9)

    if cluster_key in adata.obs:
        clusters = adata.obs[cluster_key].astype("category")
        cmap = plt.get_cmap("tab20")
        for i, cat in enumerate(clusters.cat.categories):
            mask = (clusters == cat).values
            ax_fel.scatter(pc1[mask], pc2[mask], s=4, alpha=0.55,
                           color=cmap(i % 20), label=str(cat), linewidths=0)
        ax_fel.legend(fontsize=6, ncol=2, loc="upper right", frameon=True,
                      markerscale=2, title=cluster_key)
    else:
        ax_fel.scatter(pc1, pc2, s=3, color="navy", alpha=0.3)

    ax_fel.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)", fontsize=11, fontweight="bold")
    ax_fel.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)", fontsize=11, fontweight="bold")
    ax_fel.set_title("Cell-State Landscape (PC1 vs PC2)", fontsize=12, fontweight="bold")
    ax_fel.set_xlim(xe[0], xe[-1])
    ax_fel.set_ylim(ye[0], ye[-1])
    ax_fel.grid(True, color="white", alpha=0.15, linestyle="--", linewidth=0.5)

    # ---- Panel 2: Top-loading-gene correlation matrix ---------------------
    genes = top_loading_genes(adata, n_genes=n_top_genes)
    corr, used_genes = gene_correlation_matrix(adata, genes)
    if corr is not None:
        im = ax_cc.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1,
                          aspect="auto", origin="lower", interpolation="nearest")
        fig.colorbar(im, ax=ax_cc, fraction=0.046, pad=0.04, label="Correlation")
        step = max(1, len(used_genes) // 15)
        ax_cc.set_xticks(range(0, len(used_genes), step))
        ax_cc.set_xticklabels(used_genes[::step], rotation=90, fontsize=6)
        ax_cc.set_yticks(range(0, len(used_genes), step))
        ax_cc.set_yticklabels(used_genes[::step], fontsize=6)
    else:
        ax_cc.text(0.5, 0.5, "Not enough genes for correlation matrix",
                   ha="center", va="center")
    ax_cc.set_title(f"Top-{len(used_genes)} PC-Loading Gene Correlation",
                    fontsize=12, fontweight="bold")

    # ---- Panel 3: Explained variance ---------------------------------------
    n_show = min(nc, 10)
    x_ticks = range(1, n_show + 1)
    bars = ax_bar.bar(x_ticks, evr[:n_show] * 100, color="steelblue",
                      alpha=0.85, edgecolor="navy", linewidth=0.6)
    for bar, pct in zip(bars, evr[:n_show] * 100):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                   f"{pct:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax2 = ax_bar.twinx()
    ax2.plot(x_ticks, np.cumsum(evr[:n_show]) * 100, "o--", color="coral",
             lw=1.8, ms=5, label="Cumulative")
    ax2.set_ylabel("Cumulative Variance (%)", fontsize=10, color="coral")
    ax2.tick_params(axis="y", labelcolor="coral")
    ax2.set_ylim(0, 105)
    ax2.axhline(80, ls=":", color="gray", alpha=0.6, lw=1.0)
    ax2.axhline(90, ls=":", color="gray", alpha=0.6, lw=1.0)
    ax2.legend(loc="center right", fontsize=9)

    ax_bar.set_xlabel("Principal Component", fontsize=11, fontweight="bold")
    ax_bar.set_ylabel("Explained Variance (%)", fontsize=11, fontweight="bold")
    ax_bar.set_title(f"First {n_show} PCs — Explained Variance", fontsize=12, fontweight="bold")
    ax_bar.set_xticks(list(x_ticks))
    ax_bar.set_ylim(0, 105)
    ax_bar.grid(True, axis="y", color="skyblue", alpha=0.4, linestyle="--")
    ax_bar.set_axisbelow(True)

    # ---- Panel 4: PC1 & PC2 projection distributions -----------------------
    for comp, label, color in [(pc1, "PC1", "teal"), (pc2, "PC2", "darkorange")]:
        idx = 0 if label == "PC1" else 1
        pct = evr[idx] * 100
        ax_kde.hist(comp, bins=60, color=color, alpha=0.45, edgecolor="k",
                   linewidth=0.3, density=True, label=f"{label} ({pct:.1f}%)")
        xr = np.linspace(comp.min(), comp.max(), 300)
        try:
            ax_kde.plot(xr, gaussian_kde(comp)(xr), color=color, lw=2.0)
        except Exception:
            pass
        ax_kde.axvline(comp.mean(), color=color, ls="--", lw=1.2)

    ax_kde.set_xlabel("Projection value", fontsize=11, fontweight="bold")
    ax_kde.set_ylabel("Density", fontsize=11, fontweight="bold")
    ax_kde.set_title("PC1 & PC2 Projection Distributions", fontsize=12, fontweight="bold")
    ax_kde.legend(fontsize=9)
    ax_kde.grid(True, color="lightgray", alpha=0.5, linestyle="--")

    return fig
