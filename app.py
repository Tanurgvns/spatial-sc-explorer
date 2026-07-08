"""
Single-Cell + Spatial Integration Explorer
===========================================
A Streamlit app for exploratory analysis of 10x Genomics Visium / Xenium
data: QC, normalization, PCA / clustering, an MD-style "PCA Report" panel,
spatial visualization, neighborhood enrichment, and reference-based
cell-type deconvolution of spots.

Run with:  streamlit run app.py
"""

import io
import traceback

import numpy as np
import pandas as pd
import scanpy as sc
import streamlit as st

from utils import io_utils, qc, pca_report, spatial_viz, deconvolution, deconv_viz

st.set_page_config(page_title="SC + Spatial Explorer", layout="wide",
                   page_icon="🧬")

# --------------------------------------------------------------------------- #
# Session state helpers
# --------------------------------------------------------------------------- #

DEFAULTS = dict(
    adata=None, workdir=None, data_format=None,
    ref_adata=None, ref_workdir=None,
    props_df=None, marker_genes=None,
    stage="loaded",   # loaded -> qc'd -> normalized -> clustered
)
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_session():
    for k in ("adata", "workdir", "data_format", "props_df", "marker_genes"):
        st.session_state[k] = None
    st.session_state["stage"] = "loaded"


# --------------------------------------------------------------------------- #
# Sidebar — data loading
# --------------------------------------------------------------------------- #

st.sidebar.title("🧬 SC + Spatial Explorer")
st.sidebar.markdown("**1. Load spatial sample**")

fmt_choice = st.sidebar.selectbox(
    "Data format", ["Auto-detect", "Visium", "Xenium", "h5ad"]
)
uploaded = st.sidebar.file_uploader(
    "Upload a .zip of the sample's output folder (SpaceRanger 'outs' for "
    "Visium, or the Xenium output folder), or a .h5ad file",
    type=["zip", "h5ad"]
)

if uploaded is not None and st.sidebar.button("Load / Reload data"):
    reset_session()
    forced = None if fmt_choice == "Auto-detect" else fmt_choice.lower()
    with st.spinner("Reading data…"):
        try:
            adata, fmt, workdir = io_utils.load_any(uploaded, forced_format=forced)
            st.session_state["adata"] = adata
            st.session_state["data_format"] = fmt
            st.session_state["workdir"] = workdir
            st.sidebar.success(f"Loaded {fmt.upper()} data: "
                              f"{adata.n_obs} cells/spots × {adata.n_vars} genes")
        except Exception as e:
            st.sidebar.error(f"Failed to load data:\n{e}")
            st.sidebar.code(traceback.format_exc())

st.sidebar.markdown("---")
st.sidebar.markdown("**2. QC & filtering**")
min_genes = st.sidebar.slider("Min genes per cell/spot", 0, 1000, 200, step=10)
min_cells = st.sidebar.slider("Min cells expressing a gene", 0, 50, 3, step=1)
max_pct_mt = st.sidebar.slider("Max % mitochondrial counts", 0, 100, 20, step=1)

st.sidebar.markdown("**3. Normalization / HVG**")
n_top_genes = st.sidebar.slider("Number of highly variable genes", 200, 5000, 2000, step=100)

st.sidebar.markdown("**4. PCA / Clustering**")
n_pcs = st.sidebar.slider("Number of PCs", 5, 50, 30, step=1)
n_neighbors = st.sidebar.slider("Neighbors (kNN graph)", 5, 50, 15, step=1)
resolution = st.sidebar.slider("Leiden resolution", 0.1, 2.0, 1.0, step=0.1)

run_pipeline = st.sidebar.button("▶ Run full pipeline", type="primary",
                                 disabled=st.session_state["adata"] is None)

st.sidebar.markdown("---")
st.sidebar.markdown("**5. Reference for deconvolution (optional)**")
ref_uploaded = st.sidebar.file_uploader(
    "Upload a reference single-cell .h5ad with cell-type labels in `.obs`",
    type=["h5ad"], key="ref_uploader"
)
if ref_uploaded is not None and st.sidebar.button("Load reference"):
    try:
        st.session_state["ref_adata"] = sc.read_h5ad(ref_uploaded)
        st.sidebar.success(
            f"Reference loaded: {st.session_state['ref_adata'].n_obs} cells"
        )
    except Exception as e:
        st.sidebar.error(f"Failed to load reference: {e}")


# --------------------------------------------------------------------------- #
# Pipeline execution
# --------------------------------------------------------------------------- #

if run_pipeline and st.session_state["adata"] is not None:
    adata = st.session_state["adata"]
    try:
        with st.spinner("Computing QC metrics…"):
            adata, mito_prefix = qc.compute_qc_metrics(adata)

        with st.spinner("Filtering cells/genes…"):
            adata, n_before, n_after = qc.filter_cells_genes(
                adata, min_genes=min_genes, min_cells=min_cells,
                max_pct_mt=max_pct_mt
            )

        with st.spinner("Normalizing and selecting HVGs…"):
            adata = qc.normalize_and_hvg(adata, n_top_genes=n_top_genes)

        with st.spinner("Running PCA, clustering and UMAP… (this can take a while)"):
            adata = qc.run_pca_neighbors_cluster(
                adata, n_pcs=n_pcs, n_neighbors=n_neighbors, resolution=resolution
            )

        st.session_state["adata"] = adata
        st.session_state["stage"] = "clustered"
        st.session_state["n_before"], st.session_state["n_after"] = n_before, n_after
        st.session_state["mito_prefix"] = mito_prefix
        st.sidebar.success("Pipeline complete ✅")
    except Exception as e:
        st.sidebar.error(f"Pipeline failed: {e}")
        st.sidebar.code(traceback.format_exc())


# --------------------------------------------------------------------------- #
# Main area
# --------------------------------------------------------------------------- #

st.title("Single-Cell + Spatial Integration Explorer")

if st.session_state["adata"] is None:
    st.info(
        "👋 Upload a Visium or Xenium sample (zipped output folder) or a "
        ".h5ad file in the sidebar, then click **Load / Reload data**."
    )
    st.stop()

adata = st.session_state["adata"]
fmt = st.session_state["data_format"]
clustered = st.session_state["stage"] == "clustered"

tabs = st.tabs([
    "📋 Overview", "🧪 QC", "🌀 PCA Report", "🧩 Clustering / UMAP",
    "🗺️ Spatial", "🕸️ Neighborhood Enrichment", "🧬 Deconvolution"
])

# ---- Overview -------------------------------------------------------------- #
with tabs[0]:
    c1, c2, c3 = st.columns(3)
    c1.metric("Format", fmt.upper() if fmt else "—")
    c2.metric("Cells / spots", f"{adata.n_obs:,}")
    c3.metric("Genes", f"{adata.n_vars:,}")
    st.markdown("**`adata.obs` preview**")
    st.dataframe(adata.obs.head(20))
    if not clustered:
        st.warning("Run the pipeline from the sidebar to unlock QC plots, "
                  "PCA report, clustering, and downstream tabs.")

# ---- QC --------------------------------------------------------------------- #
with tabs[1]:
    if "pct_counts_mt" not in adata.obs:
        st.info("Run the pipeline to compute QC metrics.")
    else:
        mito_prefix = st.session_state.get("mito_prefix")
        st.caption(f"Mitochondrial gene prefix detected: `{mito_prefix or 'none found'}`")
        if clustered:
            nb, na = st.session_state["n_before"], st.session_state["n_after"]
            st.caption(f"Filtering kept {na:,} / {nb:,} cells "
                      f"({na / nb * 100:.1f}%).")
        fig = qc.qc_violin_figure(adata)
        st.pyplot(fig)

# ---- PCA Report --------------------------------------------------------------- #
with tabs[2]:
    if not clustered:
        st.info("Run the pipeline to generate the PCA report.")
    else:
        with st.spinner("Rendering PCA report…"):
            fig = pca_report.plot_pca_report(adata, cluster_key="leiden")
        st.pyplot(fig)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
        st.download_button("Download PCA report (PNG)", buf.getvalue(),
                          file_name="pca_report.png", mime="image/png")

# ---- Clustering / UMAP --------------------------------------------------------- #
with tabs[3]:
    if not clustered:
        st.info("Run the pipeline to compute clusters and UMAP.")
    else:
        import matplotlib.pyplot as plt
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(6, 6))
            emb = adata.obsm["X_umap"]
            cats = adata.obs["leiden"].astype("category")
            cmap = plt.get_cmap("tab20")
            for i, cat in enumerate(cats.cat.categories):
                m = (cats == cat).values
                ax.scatter(emb[m, 0], emb[m, 1], s=4, color=cmap(i % 20),
                          label=str(cat), linewidths=0)
            ax.legend(fontsize=6, ncol=2, markerscale=2, loc="best")
            ax.set_title("UMAP — Leiden clusters", fontsize=12, fontweight="bold")
            ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
            st.pyplot(fig)
        with col2:
            gene = st.selectbox("Colour UMAP by gene expression",
                               options=sorted(adata.var_names.tolist()))
            if gene:
                import scipy.sparse as sp
                X = adata[:, gene].X
                vals = X.toarray().ravel() if sp.issparse(X) else np.asarray(X).ravel()
                fig2, ax2 = plt.subplots(figsize=(6, 6))
                sca = ax2.scatter(emb[:, 0], emb[:, 1], c=vals, s=4, cmap="viridis", linewidths=0)
                fig2.colorbar(sca, ax=ax2, fraction=0.046, pad=0.04, label=gene)
                ax2.set_title(f"UMAP — {gene} expression", fontsize=12, fontweight="bold")
                ax2.set_xlabel("UMAP1"); ax2.set_ylabel("UMAP2")
                st.pyplot(fig2)

        st.markdown("**Cluster sizes**")
        st.bar_chart(adata.obs["leiden"].value_counts().sort_index())

# ---- Spatial ------------------------------------------------------------------ #
with tabs[4]:
    if "spatial" not in adata.obsm:
        st.warning("No spatial coordinates found in this dataset.")
    elif not clustered:
        st.info("Run the pipeline first to colour spots by cluster.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            fig = spatial_viz.plot_spatial_categorical(adata, "leiden")
            st.pyplot(fig)
        with col2:
            gene = st.selectbox("Gene to display spatially",
                               options=sorted(adata.var_names.tolist()),
                               key="spatial_gene")
            if gene:
                fig2 = spatial_viz.plot_spatial_continuous(adata, gene)
                st.pyplot(fig2)

# ---- Neighborhood enrichment ---------------------------------------------------- #
with tabs[5]:
    if "spatial" not in adata.obsm:
        st.warning("No spatial coordinates found in this dataset.")
    elif not clustered:
        st.info("Run the pipeline first.")
    else:
        n_neighs = st.slider("k (spatial neighbors)", 3, 30, 6)
        n_perms = st.slider("Permutations", 50, 1000, 100, step=50)
        if st.button("Compute neighborhood enrichment"):
            try:
                with st.spinner("Computing neighborhood enrichment…"):
                    zscore, categories = spatial_viz.neighborhood_enrichment(
                        adata, cluster_key="leiden", n_neighs=n_neighs, n_perms=n_perms
                    )
                fig = spatial_viz.plot_neighborhood_enrichment(zscore, categories)
                st.pyplot(fig)
            except ImportError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Failed: {e}")
                st.code(traceback.format_exc())

# ---- Deconvolution --------------------------------------------------------------- #
with tabs[6]:
    if not clustered:
        st.info("Run the pipeline first.")
    elif st.session_state["ref_adata"] is None:
        st.info("Upload a reference single-cell .h5ad (with cell-type labels) "
               "in the sidebar to enable deconvolution.")
    else:
        ref_adata = st.session_state["ref_adata"]
        obs_cols = ref_adata.obs.columns.tolist()
        cell_type_key = st.selectbox("Cell-type column in reference `.obs`", obs_cols)
        n_marker_genes = st.slider("Marker genes per cell type", 10, 200, 50, step=10)

        if st.button("Run deconvolution"):
            try:
                with st.spinner("Building signature matrix…"):
                    sig, markers = deconvolution.build_signature_matrix(
                        ref_adata, cell_type_key, n_marker_genes=n_marker_genes
                    )
                with st.spinner("Solving NNLS per spot…"):
                    props_df, used_genes = deconvolution.deconvolve_spots(adata, sig)
                st.session_state["props_df"] = props_df
                st.session_state["marker_genes"] = used_genes
                st.success(f"Deconvolved using {len(used_genes)} shared marker genes "
                          f"across {len(sig.columns)} cell types.")
            except Exception as e:
                st.error(f"Deconvolution failed: {e}")
                st.code(traceback.format_exc())

        if st.session_state["props_df"] is not None:
            props_df = st.session_state["props_df"]
            mean_props = deconvolution.mean_proportion_by_cluster(
                props_df, adata.obs["leiden"]
            )

            col1, col2 = st.columns(2)
            with col1:
                st.pyplot(deconv_viz.plot_proportion_heatmap(mean_props))
            with col2:
                st.pyplot(deconv_viz.plot_stacked_composition(mean_props))

            if "spatial" in adata.obsm:
                st.markdown("**Spatial cell-type composition (subsampled pie glyphs)**")
                max_pts = st.slider("Max spots to display", 50, 1000, 250, step=50)
                fig = deconv_viz.plot_spatial_piecharts(
                    adata.obsm["spatial"], props_df, max_points=max_pts
                )
                st.pyplot(fig)

            st.markdown("**Per-spot proportions (table)**")
            st.dataframe(props_df.head(50))
            st.download_button(
                "Download proportions (CSV)",
                props_df.to_csv().encode(),
                file_name="celltype_proportions.csv", mime="text/csv"
            )

# --------------------------------------------------------------------------- #
# Downloads
# --------------------------------------------------------------------------- #

st.sidebar.markdown("---")
if clustered and st.sidebar.button("💾 Prepare processed .h5ad for download"):
    buf = io.BytesIO()
    adata.write_h5ad(buf)
    st.sidebar.download_button("Download processed_adata.h5ad", buf.getvalue(),
                              file_name="processed_adata.h5ad")
