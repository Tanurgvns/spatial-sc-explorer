"""
deconv_viz.py
Plots for cell-type deconvolution results: cluster x cell-type heatmap,
stacked composition bar chart, and spatial pie-glyph map.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.markers import MarkerStyle


def plot_proportion_heatmap(mean_props_df):
    fig, ax = plt.subplots(figsize=(7, max(3, 0.4 * len(mean_props_df))))
    im = ax.imshow(mean_props_df.values, cmap="magma", aspect="auto",
                  vmin=0, vmax=mean_props_df.values.max())
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Mean proportion")
    ax.set_xticks(range(len(mean_props_df.columns)))
    ax.set_xticklabels(mean_props_df.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(mean_props_df.index)))
    ax.set_yticklabels(mean_props_df.index, fontsize=8)
    ax.set_title("Mean Cell-Type Proportion per Cluster", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_stacked_composition(mean_props_df):
    fig, ax = plt.subplots(figsize=(8, max(3, 0.5 * len(mean_props_df))))
    bottom = np.zeros(len(mean_props_df))
    cmap = plt.get_cmap("tab20")
    y_pos = np.arange(len(mean_props_df))
    for i, ct in enumerate(mean_props_df.columns):
        ax.barh(y_pos, mean_props_df[ct].values, left=bottom,
               color=cmap(i % 20), label=ct, edgecolor="white", linewidth=0.3)
        bottom += mean_props_df[ct].values
    ax.set_yticks(y_pos)
    ax.set_yticklabels(mean_props_df.index, fontsize=9)
    ax.set_xlabel("Proportion", fontsize=11, fontweight="bold")
    ax.set_title("Cell-Type Composition by Cluster", fontsize=12, fontweight="bold")
    ax.legend(fontsize=7, ncol=2, bbox_to_anchor=(1.02, 1.0), loc="upper left")
    ax.set_xlim(0, 1)
    fig.tight_layout()
    return fig


def _pie_marker(fractions):
    """Build a list of matplotlib markers (wedge Paths) for one pie glyph."""
    markers = []
    start = 0.0
    for frac in fractions:
        if frac <= 0:
            markers.append(None)
            continue
        end = start + frac
        theta = np.linspace(2 * np.pi * start, 2 * np.pi * end, 40)
        verts = np.column_stack([[0, *np.cos(theta)], [0, *np.sin(theta)]])
        markers.append(Path(verts, closed=True))
        start = end
    return markers


def plot_spatial_piecharts(coords, props_df, max_points=250, radius=1.0):
    """
    Draw small pie-chart glyphs at (subsampled) spatial coordinates,
    one wedge per cell type, sized uniformly.
    """
    n = coords.shape[0]
    idx = np.arange(n)
    if n > max_points:
        idx = np.random.choice(n, max_points, replace=False)

    cell_types = list(props_df.columns)
    cmap = plt.get_cmap("tab20")
    colors = {ct: cmap(i % 20) for i, ct in enumerate(cell_types)}

    fig, ax = plt.subplots(figsize=(8, 8))
    for i in idx:
        fractions = props_df.iloc[i].values
        x, y = coords[i, 0], coords[i, 1]
        markers = _pie_marker(fractions)
        for ct, marker in zip(cell_types, markers):
            if marker is None:
                continue
            ax.scatter(x, y, marker=marker, s=300, color=colors[ct],
                      linewidths=0, alpha=0.9)

    handles = [plt.Line2D([0], [0], marker="o", color="w",
                          markerfacecolor=colors[ct], markersize=8, label=ct)
               for ct in cell_types]
    ax.legend(handles=handles, fontsize=7, ncol=2, loc="upper right",
             bbox_to_anchor=(1.35, 1.0), title="Cell type")
    ax.set_title(f"Spatial Cell-Type Composition ({len(idx)} spots shown)",
                fontsize=12, fontweight="bold")
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    return fig
