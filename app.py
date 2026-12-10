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
import os
import tempfile
import traceback

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import streamlit as st

from utils import io_utils, qc, pca_report, spatial_viz, deconvolution, deconv_viz

APP_VERSION = "1.1.0"
APP_URL = "https://spatial-sc-explorer.streamlit.app/"

st.set_page_config(
    page_title="SC + Spatial Explorer",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": f"Single-Cell + Spatial Integration Explorer v{APP_VERSION}"},
)

# --------------------------------------------------------------------------- #
# Global styling
# --------------------------------------------------------------------------- #

PRIMARY = "#0D9488"   # teal-600
INK = "#0F172A"       # slate-900
MUTED = "#64748B"     # slate-500

# Cleaner, publication-style defaults for every matplotlib figure in the app
matplotlib.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "semibold",
    "axes.labelcolor": "#334155",
    "axes.edgecolor": "#CBD5E1",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "legend.frameon": False,
})

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"], .stMarkdown, .stText, button, input, select, textarea {{
        font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
    }}
    .block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px; }}
    [data-testid="stDecoration"] {{ display: none; }}
    footer {{ visibility: hidden; }}

    /* ---------- Hero ---------- */
    .hero {{
        background: linear-gradient(120deg, {INK} 0%, #134E4A 60%, {PRIMARY} 100%);
        border-radius: 16px; padding: 28px 34px; color: #F8FAFC; margin-bottom: 1.2rem;
        box-shadow: 0 10px 30px -12px rgba(15, 23, 42, .45);
    }}
    .hero h1 {{ font-size: 1.9rem; font-weight: 700; margin: 0 0 .35rem 0; color: #fff; letter-spacing: -.02em; }}
    .hero p  {{ font-size: 1rem; margin: 0; color: #CBD5E1; max-width: 820px; line-height: 1.55; }}
    .badge {{
        display: inline-block; font-size: .72rem; font-weight: 600; letter-spacing: .04em;
        padding: 3px 10px; border-radius: 999px; margin: 14px 6px 0 0;
        background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.22); color: #E2E8F0;
    }}

    /* ---------- Pipeline stepper ---------- */
    .stepper {{ display: flex; gap: 10px; margin: .2rem 0 1.2rem 0; flex-wrap: wrap; }}
    .step {{
        flex: 1; min-width: 120px; padding: 10px 14px; border-radius: 10px;
        border: 1px solid #E2E8F0; background: #fff; font-size: .85rem; color: {MUTED};
    }}
    .step b {{ display: block; font-size: .7rem; letter-spacing: .06em; text-transform: uppercase; margin-bottom: 2px; }}
    .step.done {{ border-color: {PRIMARY}; background: #F0FDFA; color: #115E59; }}
    .step.done b::before {{ content: "✓ "; }}

    /* ---------- Cards ---------- */
    .card {{
        border: 1px solid #E2E8F0; border-radius: 14px; padding: 20px 22px; background: #fff;
        height: 100%; box-shadow: 0 1px 2px rgba(15,23,42,.04);
    }}
    .card h4 {{ margin: 0 0 .4rem 0; font-size: 1rem; font-weight: 600; color: {INK}; }}
    .card p  {{ margin: 0; font-size: .88rem; color: {MUTED}; line-height: 1.5; }}
    .card .icon {{ font-size: 1.5rem; margin-bottom: .5rem; }}

    [data-testid="stMetric"] {{
        border: 1px solid #E2E8F0; border-radius: 12px; padding: 14px 18px; background: #fff;
    }}
    [data-testid="stMetricLabel"] p {{ font-size: .78rem; text-transform: uppercase; letter-spacing: .05em; color: {MUTED}; }}

    /* ---------- Tabs ---------- */
    .stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid #E2E8F0; }}
    .stTabs [data-baseweb="tab"] {{ padding: 10px 16px; font-weight: 500; }}

    .section-title {{ font-size: 1.05rem; font-weight: 600; color: {INK}; margin: .4rem 0 .2rem 0; }}
    .section-sub   {{ font-size: .85rem; color: {MUTED}; margin-bottom: .8rem; }}

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] {{ border-right: 1px solid #E2E8F0; }}
    .sb-brand {{ font-weight: 700; font-size: 1.1rem; color: {INK}; margin-bottom: 0; }}
    .sb-sub   {{ font-size: .78rem; color: {MUTED}; margin-bottom: .6rem; }}

    .app-footer {{
        margin-top: 2.5rem; padding-top: 1rem; border-top: 1px solid #E2E8F0;
        font-size: .78rem; color: {MUTED}; text-align: center;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #

DEFAULTS = dict(
    adata=None, adata_raw=None, workdir=None, data_format=None, sample_name=None,
    ref_adata=None, ref_name=None,
    props_df=None, marker_genes=None, n_celltypes=None,
    nhood=None, h5ad_bytes=None,
    n_before=None, n_after=None, mito_prefix=None, params_used=None,
    stage="loaded",   # loaded -> clustered
)
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_session():
    """Clear everything tied to the current spatial sample (keeps the reference)."""
    for k in DEFAULTS:
        if k not in ("ref_adata", "ref_name"):
            st.session_state[k] = DEFAULTS[k]


def reset_downstream():
    """Results that become invalid whenever the pipeline is re-run."""
    for k in ("props_df", "marker_genes", "n_celltypes", "nhood", "h5ad_bytes"):
        st.session_state[k] = None


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def show_fig(fig):
    """Render a matplotlib figure and free its memory."""
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def fig_to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    return buf.getvalue()


def read_h5ad_upload(uploaded_file):
    """Read an uploaded .h5ad via a temp file (more robust than file-like objects)."""
    with tempfile.NamedTemporaryFile(suffix=".h5ad", delete=False) as tmp:
        tmp.write(uploaded_file.getbuffer())
        path = tmp.name
    try:
        return sc.read_h5ad(path)
    finally:
        os.remove(path)


def adata_to_h5ad_bytes(ad) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".h5ad", delete=False) as tmp:
        path = tmp.name
    try:
        ad.write_h5ad(path)
        with open(path, "rb") as fh:
            return fh.read()
    finally:
        os.remove(path)


def gene_choices(ad):
    """Sorted gene list plus a sensible default (top highly-variable gene)."""
    genes = sorted(ad.var_names.tolist())
    default_idx = 0
    var = ad.var
    if "highly_variable" in var and var["highly_variable"].any():
        hv = var[var["highly_variable"]]
        if "highly_variable_rank" in hv and hv["highly_variable_rank"].notna().any():
            top = hv["highly_variable_rank"].idxmin()
        elif "dispersions_norm" in hv:
            top = hv["dispersions_norm"].idxmax()
        else:
            top = hv.index[0]
        default_idx = genes.index(top) if top in genes else 0
    return genes, default_idx


def expression_vector(ad, gene):
    X = ad[:, gene].X
    return X.toarray().ravel() if sp.issparse(X) else np.asarray(X).ravel()


def guess_celltype_column(columns):
    candidates = ["cell_type", "celltype", "cell_types", "cell_type_major",
                  "annotation", "cell_annotation", "labels", "cluster_name"]
    lower = {c.lower(): i for i, c in enumerate(columns)}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return 0


def section(title, subtitle=None):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-sub">{subtitle}</div>', unsafe_allow_html=True)


def empty_state(message):
    st.info(message, icon="ℹ️")


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.markdown('<p class="sb-brand">🧬 SC + Spatial Explorer</p>'
                f'<p class="sb-sub">v{APP_VERSION} · Visium · Xenium · AnnData</p>',
                unsafe_allow_html=True)

    # ---- 1. Data ---------------------------------------------------------- #
    with st.expander("**1 · Load spatial sample**", expanded=st.session_state["adata"] is None):
        fmt_choice = st.selectbox("Data format", ["Auto-detect", "Visium", "Xenium", "h5ad"],
                                  help="Auto-detect inspects the uploaded folder structure.")
        uploaded = st.file_uploader(
            "Zipped output folder or .h5ad", type=["zip", "h5ad"],
            help="Visium: zip of the SpaceRanger `outs/` folder. "
                 "Xenium: zip of the Xenium output folder. Or a plain .h5ad file.",
        )
        load_clicked = st.button("Load data", width="stretch",
                                 disabled=uploaded is None)

        if load_clicked and uploaded is not None:
            reset_session()
            forced = None if fmt_choice == "Auto-detect" else fmt_choice.lower()
            with st.spinner("Reading data…"):
                try:
                    adata_loaded, fmt_loaded, workdir = io_utils.load_any(
                        uploaded, forced_format=forced)
                    adata_loaded.var_names_make_unique()
                    st.session_state.update(
                        adata=adata_loaded,
                        adata_raw=adata_loaded.copy(),   # pristine copy for re-runs
                        data_format=fmt_loaded,
                        workdir=workdir,
                        sample_name=uploaded.name,
                    )
                    st.success(f"Loaded {fmt_loaded.upper()}: {adata_loaded.n_obs:,} × "
                               f"{adata_loaded.n_vars:,}")
                except Exception as e:
                    st.error(f"Could not load data: {e}")
                    with st.expander("Technical details"):
                        st.code(traceback.format_exc())

    # ---- 2. Parameters (form = no rerun on every slider move) ------------- #
    with st.form("pipeline_params", border=False):
        with st.expander("**2 · QC & filtering**"):
            min_genes = st.slider("Min genes per cell/spot", 0, 1000, 200, step=10)
            min_cells = st.slider("Min cells expressing a gene", 0, 50, 3, step=1)
            max_pct_mt = st.slider("Max % mitochondrial counts", 0, 100, 20, step=1)
        with st.expander("**3 · Normalization & HVG**"):
            n_top_genes = st.slider("Highly variable genes", 200, 5000, 2000, step=100)
        with st.expander("**4 · PCA & clustering**"):
            n_pcs = st.slider("Principal components", 5, 50, 30, step=1)
            n_neighbors = st.slider("Neighbours (kNN graph)", 5, 50, 15, step=1)
            resolution = st.slider("Leiden resolution", 0.1, 2.0, 1.0, step=0.1,
                                   help="Higher values give more, smaller clusters.")
        run_pipeline = st.form_submit_button(
            "Run analysis pipeline", type="primary", width="stretch",
            disabled=st.session_state["adata"] is None,
        )

    # ---- 5. Reference ----------------------------------------------------- #
    with st.expander("**5 · Reference for deconvolution**"):
        st.caption("Optional single-cell .h5ad with cell-type labels in `.obs`.")
        ref_uploaded = st.file_uploader("Reference .h5ad", type=["h5ad"], key="ref_uploader",
                                        label_visibility="collapsed")
        if st.button("Load reference", width="stretch",
                     disabled=ref_uploaded is None):
            with st.spinner("Reading reference…"):
                try:
                    st.session_state["ref_adata"] = read_h5ad_upload(ref_uploaded)
                    st.session_state["ref_name"] = ref_uploaded.name
                    st.session_state["props_df"] = None
                except Exception as e:
                    st.error(f"Could not load reference: {e}")
        if st.session_state["ref_adata"] is not None:
            st.success(f"Reference: {st.session_state['ref_adata'].n_obs:,} cells")

    # ---- Export ----------------------------------------------------------- #
    if st.session_state["stage"] == "clustered":
        st.divider()
        if st.session_state["h5ad_bytes"] is None:
            if st.button("Prepare processed .h5ad", width="stretch"):
                with st.spinner("Serialising AnnData…"):
                    try:
                        st.session_state["h5ad_bytes"] = adata_to_h5ad_bytes(
                            st.session_state["adata"])
                    except Exception as e:
                        st.error(f"Export failed: {e}")
        if st.session_state["h5ad_bytes"] is not None:
            st.download_button("Download processed_adata.h5ad",
                               st.session_state["h5ad_bytes"],
                               file_name="processed_adata.h5ad",
                               width="stretch")


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #

st.markdown(
    """
    <div class="hero">
      <h1>Single-Cell + Spatial Integration Explorer</h1>
      <p>Interactive QC, clustering, spatial mapping, neighbourhood enrichment and
         reference-based cell-type deconvolution for 10x Genomics spatial transcriptomics.</p>
      <span class="badge">VISIUM</span><span class="badge">XENIUM</span>
      <span class="badge">ANNDATA .H5AD</span><span class="badge">SCANPY · SQUIDPY</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Pipeline execution (always starts from the untouched raw copy)
# --------------------------------------------------------------------------- #

if run_pipeline and st.session_state["adata_raw"] is not None:
    adata = st.session_state["adata_raw"].copy()
    with st.status("Running analysis pipeline…", expanded=True) as status:
        try:
            st.write("Computing QC metrics…")
            adata, mito_prefix = qc.compute_qc_metrics(adata)

            st.write("Filtering cells and genes…")
            adata, n_before, n_after = qc.filter_cells_genes(
                adata, min_genes=min_genes, min_cells=min_cells, max_pct_mt=max_pct_mt)
            if adata.n_obs == 0:
                raise ValueError("No cells/spots passed filtering — relax the QC thresholds.")

            st.write("Normalising and selecting highly variable genes…")
            adata = qc.normalize_and_hvg(adata, n_top_genes=n_top_genes)

            st.write("Running PCA, kNN graph, Leiden clustering and UMAP…")
            adata = qc.run_pca_neighbors_cluster(
                adata, n_pcs=n_pcs, n_neighbors=n_neighbors, resolution=resolution)

            reset_downstream()
            st.session_state.update(
                adata=adata, stage="clustered",
                n_before=n_before, n_after=n_after, mito_prefix=mito_prefix,
                params_used=dict(min_genes=min_genes, min_cells=min_cells,
                                 max_pct_mt=max_pct_mt, n_top_genes=n_top_genes,
                                 n_pcs=n_pcs, n_neighbors=n_neighbors,
                                 resolution=resolution),
            )
            n_clusters = adata.obs["leiden"].nunique()
            status.update(label=f"Pipeline complete — {adata.n_obs:,} cells/spots, "
                                f"{n_clusters} clusters", state="complete", expanded=False)
        except Exception as e:
            status.update(label="Pipeline failed", state="error", expanded=True)
            st.error(str(e))
            with st.expander("Technical details"):
                st.code(traceback.format_exc())

# --------------------------------------------------------------------------- #
# Landing page (no data yet)
# --------------------------------------------------------------------------- #

if st.session_state["adata"] is None:
    st.markdown("#### Get started")
    st.markdown('<div class="section-sub">Upload a sample in the sidebar and click '
                '<b>Load data</b>. Then tune parameters and run the pipeline.</div>',
                unsafe_allow_html=True)

    features = [
        ("🧪", "Quality control", "Automatic mitochondrial-gene detection (human & mouse), "
         "violin plots, and configurable cell/gene filtering."),
        ("🌀", "PCA report", "Density landscape, top-loading gene correlations, explained "
         "variance and projection KDEs in one exportable panel."),
        ("🗺️", "Spatial mapping", "Clusters and gene expression on tissue coordinates, plus "
         "permutation-based neighbourhood enrichment."),
        ("🧬", "Deconvolution", "Marker-gene signatures from a reference atlas and per-spot "
         "NNLS to estimate cell-type composition."),
    ]
    cols = st.columns(4, gap="medium")
    for col, (icon, title, text) in zip(cols, features):
        col.markdown(f'<div class="card"><div class="icon">{icon}</div><h4>{title}</h4>'
                     f'<p>{text}</p></div>', unsafe_allow_html=True)

    st.markdown("&nbsp;")
    c1, c2 = st.columns([1.1, 1], gap="large")
    with c1:
        section("Supported inputs")
        st.markdown(
            "| Format | Upload | Required contents |\n"
            "|---|---|---|\n"
            "| **Visium** | Zip of SpaceRanger `outs/` | `filtered_feature_bc_matrix.h5`, "
            "`spatial/` (scale factors, tissue positions, images) |\n"
            "| **Xenium** | Zip of Xenium output folder | `cell_feature_matrix.h5`, "
            "`cells.parquet` or `cells.csv.gz` |\n"
            "| **AnnData** | `.h5ad` file | Counts in `.X`; coordinates in "
            "`.obsm['spatial']` (optional) |"
        )
    with c2:
        section("Workflow")
        st.markdown(
            "1. **Load** a Visium, Xenium or .h5ad sample\n"
            "2. **Run the pipeline** — QC → normalisation → HVG → PCA → Leiden → UMAP\n"
            "3. **Explore** QC, PCA report, clusters and spatial maps\n"
            "4. **Deconvolve** spots with an optional single-cell reference\n"
            "5. **Export** the processed .h5ad, figures and proportion tables"
        )
    st.markdown(f'<div class="app-footer">SC + Spatial Explorer v{APP_VERSION} · '
                'Built with Scanpy, Squidpy and Streamlit</div>', unsafe_allow_html=True)
    st.stop()

# --------------------------------------------------------------------------- #
# Main workspace
# --------------------------------------------------------------------------- #

adata = st.session_state["adata"]
fmt = st.session_state["data_format"]
clustered = st.session_state["stage"] == "clustered"
has_spatial = "spatial" in adata.obsm

steps = [
    ("Load", "Sample loaded", True),
    ("QC", "Filtered", clustered),
    ("Normalise", "Log-normalised + HVG", clustered),
    ("Cluster", "PCA · Leiden · UMAP", clustered),
    ("Deconvolve", "Cell-type proportions", st.session_state["props_df"] is not None),
]
st.markdown(
    '<div class="stepper">' + "".join(
        f'<div class="step {"done" if done else ""}"><b>{name}</b>{desc}</div>'
        for name, desc, done in steps) + "</div>",
    unsafe_allow_html=True,
)

tabs = st.tabs(["Overview", "Quality control", "PCA report", "Clustering & UMAP",
                "Spatial", "Neighbourhood enrichment", "Deconvolution"])

# ---- Overview -------------------------------------------------------------- #
with tabs[0]:
    m = st.columns(5)
    m[0].metric("Format", fmt.upper() if fmt else "—")
    m[1].metric("Cells / spots", f"{adata.n_obs:,}")
    m[2].metric("Genes", f"{adata.n_vars:,}")
    m[3].metric("Clusters", adata.obs["leiden"].nunique() if clustered else "—")
    m[4].metric("Spatial coords", "Yes" if has_spatial else "No")

    if not clustered:
        st.warning("Data loaded. Set parameters in the sidebar and click "
                   "**Run analysis pipeline** to unlock the analysis tabs.", icon="⚙️")

    c1, c2 = st.columns([2, 1], gap="large")
    with c1:
        section("Cell / spot metadata", "First 20 rows of `adata.obs`")
        st.dataframe(adata.obs.head(20), width="stretch")
    with c2:
        section("Run details")
        details = {"Sample": st.session_state["sample_name"] or "—"}
        if st.session_state["params_used"]:
            p = st.session_state["params_used"]
            details.update({
                "Min genes / cell": p["min_genes"], "Min cells / gene": p["min_cells"],
                "Max % mito": p["max_pct_mt"], "HVGs": p["n_top_genes"],
                "PCs": p["n_pcs"], "Neighbours": p["n_neighbors"],
                "Leiden resolution": p["resolution"],
            })
        st.dataframe(pd.DataFrame(details.items(), columns=["Setting", "Value"]).astype(str),
                     hide_index=True, width="stretch")

# ---- QC --------------------------------------------------------------------- #
with tabs[1]:
    if "pct_counts_mt" not in adata.obs:
        empty_state("Run the pipeline to compute QC metrics.")
    else:
        nb, na = st.session_state["n_before"], st.session_state["n_after"]
        m = st.columns(4)
        m[0].metric("Before filtering", f"{nb:,}" if nb else "—")
        m[1].metric("After filtering", f"{na:,}" if na is not None else "—")
        m[2].metric("Retained", f"{na / nb * 100:.1f}%" if nb else "—")
        m[3].metric("Mito prefix", st.session_state["mito_prefix"] or "none")
        section("QC distributions", "Total counts, detected genes and % mitochondrial "
                "counts per cell/spot after filtering")
        show_fig(qc.qc_violin_figure(adata))

# ---- PCA Report ------------------------------------------------------------- #
with tabs[2]:
    if not clustered:
        empty_state("Run the pipeline to generate the PCA report.")
    else:
        section("PCA report", "Cell-state density landscape, top-loading gene correlations, "
                "explained variance and PC projections")
        with st.spinner("Rendering PCA report…"):
            fig = pca_report.plot_pca_report(adata, cluster_key="leiden")
            png = fig_to_png(fig)
        show_fig(fig)
        st.download_button("Download PCA report (PNG)", png,
                           file_name="pca_report.png", mime="image/png")

# ---- Clustering / UMAP ------------------------------------------------------ #
with tabs[3]:
    if not clustered:
        empty_state("Run the pipeline to compute clusters and UMAP.")
    else:
        emb = adata.obsm["X_umap"]
        genes, default_idx = gene_choices(adata)
        col1, col2 = st.columns(2, gap="large")
        with col1:
            section("Leiden clusters")
            fig, ax = plt.subplots(figsize=(6, 6))
            cats = adata.obs["leiden"].astype("category")
            cmap = plt.get_cmap("tab20")
            for i, cat in enumerate(cats.cat.categories):
                mask = (cats == cat).values
                ax.scatter(emb[mask, 0], emb[mask, 1], s=4, color=cmap(i % 20),
                           label=str(cat), linewidths=0, rasterized=True)
            ax.legend(fontsize=7, ncol=2, markerscale=3, loc="center left",
                      bbox_to_anchor=(1.0, 0.5), title="Cluster", title_fontsize=8)
            ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
            ax.set_xticks([]); ax.set_yticks([])
            show_fig(fig)
        with col2:
            section("Gene expression")
            gene = st.selectbox("Gene", genes, index=default_idx, key="umap_gene",
                                label_visibility="collapsed")
            if gene:
                vals = expression_vector(adata, gene)
                order = np.argsort(vals)   # draw high-expressing cells on top
                fig2, ax2 = plt.subplots(figsize=(6, 6))
                sca = ax2.scatter(emb[order, 0], emb[order, 1], c=vals[order], s=4,
                                  cmap="viridis", linewidths=0, rasterized=True)
                fig2.colorbar(sca, ax=ax2, fraction=0.046, pad=0.04, label=gene)
                ax2.set_xlabel("UMAP1"); ax2.set_ylabel("UMAP2")
                ax2.set_xticks([]); ax2.set_yticks([])
                show_fig(fig2)

        section("Cluster sizes")
        st.bar_chart(adata.obs["leiden"].value_counts().sort_index(), color=PRIMARY)

# ---- Spatial ---------------------------------------------------------------- #
with tabs[4]:
    if not has_spatial:
        st.warning("No spatial coordinates (`adata.obsm['spatial']`) found in this dataset.")
    elif not clustered:
        empty_state("Run the pipeline first to colour spots by cluster.")
    else:
        genes, default_idx = gene_choices(adata)
        col1, col2 = st.columns(2, gap="large")
        with col1:
            section("Clusters in tissue space")
            show_fig(spatial_viz.plot_spatial_categorical(adata, "leiden"))
        with col2:
            section("Gene expression in tissue space")
            gene = st.selectbox("Gene", genes, index=default_idx, key="spatial_gene",
                                label_visibility="collapsed")
            if gene:
                show_fig(spatial_viz.plot_spatial_continuous(adata, gene))

# ---- Neighbourhood enrichment ---------------------------------------------- #
with tabs[5]:
    if not has_spatial:
        st.warning("No spatial coordinates found in this dataset.")
    elif not clustered:
        empty_state("Run the pipeline first.")
    else:
        section("Neighbourhood enrichment",
                "Permutation z-scores for how often cluster pairs are spatial neighbours. "
                "Positive = co-localised, negative = segregated.")
        with st.form("nhood_form", border=False):
            c1, c2, c3 = st.columns([1, 1, 1])
            n_neighs = c1.slider("k (spatial neighbours)", 3, 30, 6)
            n_perms = c2.slider("Permutations", 50, 1000, 100, step=50)
            c3.markdown("&nbsp;")
            go = c3.form_submit_button("Compute enrichment", type="primary",
                                       width="stretch")
        if go:
            try:
                with st.spinner("Computing neighbourhood enrichment…"):
                    zscore, categories = spatial_viz.neighborhood_enrichment(
                        adata, cluster_key="leiden", n_neighs=n_neighs, n_perms=n_perms)
                st.session_state["nhood"] = (zscore, categories, n_neighs, n_perms)
            except ImportError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Neighbourhood enrichment failed: {e}")
                with st.expander("Technical details"):
                    st.code(traceback.format_exc())

        if st.session_state["nhood"] is not None:
            zscore, categories, k_used, p_used = st.session_state["nhood"]
            st.caption(f"k = {k_used} neighbours · {p_used} permutations")
            fig = spatial_viz.plot_neighborhood_enrichment(zscore, categories)
            png = fig_to_png(fig)
            show_fig(fig)
            st.download_button("Download heatmap (PNG)", png,
                               file_name="neighborhood_enrichment.png", mime="image/png")

# ---- Deconvolution ---------------------------------------------------------- #
with tabs[6]:
    if not clustered:
        empty_state("Run the pipeline first.")
    elif st.session_state["ref_adata"] is None:
        empty_state("Upload a reference single-cell .h5ad (with cell-type labels) in the "
                    "sidebar, section **5 · Reference for deconvolution**.")
    else:
        ref_adata = st.session_state["ref_adata"]
        section("Reference-based deconvolution",
                f"Reference: {st.session_state['ref_name'] or 'uploaded'} · "
                f"{ref_adata.n_obs:,} cells. Marker-gene signatures + per-spot NNLS.")
        obs_cols = ref_adata.obs.columns.tolist()
        if not obs_cols:
            st.error("The reference has no `.obs` columns — cell-type labels are required.")
        else:
            with st.form("deconv_form", border=False):
                c1, c2, c3 = st.columns([1.2, 1, 0.8])
                cell_type_key = c1.selectbox("Cell-type column in reference `.obs`", obs_cols,
                                             index=guess_celltype_column(obs_cols))
                n_marker_genes = c2.slider("Marker genes per cell type", 10, 200, 50, step=10)
                c3.markdown("&nbsp;")
                run_deconv = c3.form_submit_button("Run deconvolution", type="primary",
                                                   width="stretch")
            if run_deconv:
                try:
                    with st.spinner("Building signature matrix…"):
                        sig, markers = deconvolution.build_signature_matrix(
                            ref_adata, cell_type_key, n_marker_genes=n_marker_genes)
                    with st.spinner("Solving NNLS per spot…"):
                        props_df, used_genes = deconvolution.deconvolve_spots(adata, sig)
                    st.session_state.update(props_df=props_df, marker_genes=used_genes,
                                            n_celltypes=len(sig.columns))
                    st.rerun()   # refresh the stepper at the top
                except Exception as e:
                    st.error(f"Deconvolution failed: {e}")
                    with st.expander("Technical details"):
                        st.code(traceback.format_exc())

        if st.session_state["props_df"] is not None:
            props_df = st.session_state["props_df"]
            m = st.columns(3)
            m[0].metric("Shared marker genes", f"{len(st.session_state['marker_genes']):,}")
            m[1].metric("Cell types", st.session_state["n_celltypes"])
            m[2].metric("Spots deconvolved", f"{len(props_df):,}")

            mean_props = deconvolution.mean_proportion_by_cluster(props_df, adata.obs["leiden"])
            col1, col2 = st.columns(2, gap="large")
            with col1:
                section("Mean proportion by cluster")
                show_fig(deconv_viz.plot_proportion_heatmap(mean_props))
            with col2:
                section("Cluster composition")
                show_fig(deconv_viz.plot_stacked_composition(mean_props))

            if has_spatial:
                section("Spatial cell-type composition",
                        "Pie glyphs on a random subsample of spots")
                max_pts = st.slider("Max spots to display", 50, 1000, 250, step=50)
                show_fig(deconv_viz.plot_spatial_piecharts(
                    adata.obsm["spatial"], props_df, max_points=max_pts))

            section("Per-spot proportions")
            st.dataframe(props_df.head(50).round(3), width="stretch")
            st.download_button("Download proportions (CSV)", props_df.to_csv().encode(),
                               file_name="celltype_proportions.csv", mime="text/csv")

st.markdown(f'<div class="app-footer">SC + Spatial Explorer v{APP_VERSION} · '
            'Built with Scanpy, Squidpy and Streamlit · '
            'Lightweight NNLS deconvolution is for exploration — use cell2location / RCTD / '
            'Tangram for publication analyses.</div>', unsafe_allow_html=True)
