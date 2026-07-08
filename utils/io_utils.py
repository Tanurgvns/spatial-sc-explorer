"""
io_utils.py
Loaders for 10x Genomics Visium / Xenium output folders (zipped) and plain
.h5ad AnnData files, plus small helpers for locating the "real" sample
directory inside an arbitrarily-nested zip upload.
"""

import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import anndata as ad
import scanpy as sc

try:
    import squidpy as sq
except ImportError:  # squidpy is optional at import time, checked later
    sq = None


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #

def new_workdir(prefix="scspatial_"):
    """Create a fresh temp directory for this session's extracted data."""
    return tempfile.mkdtemp(prefix=prefix)


def extract_zip(uploaded_file, dest_dir):
    """
    Extract a Streamlit UploadedFile (zip) into dest_dir.
    Returns dest_dir.
    """
    zpath = os.path.join(dest_dir, "upload.zip")
    with open(zpath, "wb") as f:
        f.write(uploaded_file.getbuffer())
    with zipfile.ZipFile(zpath, "r") as zf:
        zf.extractall(dest_dir)
    os.remove(zpath)
    return dest_dir


def _find_dir_containing(root, filename_predicates):
    """
    Walk `root` and return the first directory where any file name matches
    any of the given predicates (callables taking a filename, returning bool).
    Falls back to `root` itself if nothing matches.
    """
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            if any(pred(fn) for pred in filename_predicates):
                return dirpath
    return root


# --------------------------------------------------------------------------- #
# Format detection
# --------------------------------------------------------------------------- #

def detect_format(root):
    """
    Inspect an extracted upload and guess whether it's Visium, Xenium,
    or a plain AnnData export. Returns one of: 'visium', 'xenium', 'h5ad', None
    """
    names = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            names.append(fn.lower())

    if any(n.endswith(".h5ad") for n in names):
        return "h5ad"

    xenium_markers = ("cell_feature_matrix.h5", "cells.parquet", "cells.csv.gz",
                       "morphology.ome.tif", "morphology_mip.ome.tif")
    if any(n in xenium_markers for n in names) or any("cell_feature_matrix" in n for n in names):
        return "xenium"

    visium_markers = ("scalefactors_json.json", "tissue_positions.csv",
                       "tissue_positions_list.csv", "filtered_feature_bc_matrix.h5")
    if any(n in visium_markers for n in names):
        return "visium"

    return None


# --------------------------------------------------------------------------- #
# Visium
# --------------------------------------------------------------------------- #

def load_visium(root):
    """
    Load a 10x Visium sample. Expects (somewhere under `root`, possibly
    nested) the standard SpaceRanger 'outs' layout:
        filtered_feature_bc_matrix.h5
        spatial/tissue_positions.csv (or _list.csv)
        spatial/scalefactors_json.json
        spatial/tissue_hires_image.png, tissue_lowres_image.png
    """
    sample_dir = _find_dir_containing(
        root,
        [lambda fn: fn == "filtered_feature_bc_matrix.h5",
         lambda fn: fn.endswith(".h5") and "filtered" in fn]
    )

    # scanpy needs the 'spatial' subfolder alongside the matrix file
    h5_candidates = [f for f in os.listdir(sample_dir) if f.endswith(".h5")]
    if not h5_candidates:
        raise FileNotFoundError(
            "Could not find a filtered_feature_bc_matrix.h5 file. "
            "Please upload the standard SpaceRanger 'outs' folder as a zip."
        )
    count_file = h5_candidates[0]

    adata = sc.read_visium(sample_dir, count_file=count_file)
    adata.var_names_make_unique()
    return adata


# --------------------------------------------------------------------------- #
# Xenium
# --------------------------------------------------------------------------- #

def load_xenium(root):
    """
    Load a 10x Xenium sample using squidpy's reader when available.
    Falls back to a minimal manual reader (cell_feature_matrix.h5 + cells
    coordinates) if squidpy.read.xenium is unavailable or fails.
    """
    sample_dir = _find_dir_containing(
        root,
        [lambda fn: fn == "cell_feature_matrix.h5",
         lambda fn: "cell_feature_matrix" in fn]
    )

    if sq is not None:
        try:
            adata = sq.read.xenium(sample_dir)
            adata.var_names_make_unique()
            return adata
        except Exception:
            pass  # fall through to manual reader

    # ---- Manual fallback -------------------------------------------------- #
    import gzip
    import h5py
    import numpy as np
    import pandas as pd
    from scipy.sparse import csr_matrix

    h5_path = os.path.join(sample_dir, "cell_feature_matrix.h5")
    with h5py.File(h5_path, "r") as f:
        grp = f["matrix"]
        data = grp["data"][:]
        indices = grp["indices"][:]
        indptr = grp["indptr"][:]
        shape = grp["shape"][:]
        gene_names = [g.decode() if isinstance(g, bytes) else g
                      for g in grp["features"]["name"][:]]
        barcodes = [b.decode() if isinstance(b, bytes) else b
                    for b in grp["barcodes"][:]]

    mat = csr_matrix((data, indices, indptr), shape=shape).T.tocsr()  # cells x genes
    adata = ad.AnnData(X=mat)
    adata.var_names = gene_names
    adata.obs_names = barcodes
    adata.var_names_make_unique()

    # cell coordinates
    cells_csv = os.path.join(sample_dir, "cells.csv.gz")
    cells_parquet = os.path.join(sample_dir, "cells.parquet")
    if os.path.exists(cells_parquet):
        cells_df = pd.read_parquet(cells_parquet)
    elif os.path.exists(cells_csv):
        with gzip.open(cells_csv, "rt") as fh:
            cells_df = pd.read_csv(fh)
    else:
        cells_df = None

    if cells_df is not None:
        cells_df = cells_df.set_index("cell_id") if "cell_id" in cells_df.columns else cells_df
        cells_df = cells_df.reindex(adata.obs_names)
        x_col = "x_centroid" if "x_centroid" in cells_df.columns else cells_df.columns[0]
        y_col = "y_centroid" if "y_centroid" in cells_df.columns else cells_df.columns[1]
        adata.obsm["spatial"] = cells_df[[x_col, y_col]].to_numpy(dtype=float)

    return adata


# --------------------------------------------------------------------------- #
# Plain AnnData
# --------------------------------------------------------------------------- #

def load_h5ad(root_or_file):
    """Load a plain .h5ad file. `root_or_file` may be a directory (search for
    the first .h5ad) or a direct file path."""
    if os.path.isdir(root_or_file):
        for dirpath, _dirnames, filenames in os.walk(root_or_file):
            for fn in filenames:
                if fn.lower().endswith(".h5ad"):
                    return sc.read_h5ad(os.path.join(dirpath, fn))
        raise FileNotFoundError("No .h5ad file found in the upload.")
    return sc.read_h5ad(root_or_file)


# --------------------------------------------------------------------------- #
# Top-level dispatcher
# --------------------------------------------------------------------------- #

def load_any(uploaded_file, forced_format=None):
    """
    Given a Streamlit UploadedFile:
      - if it's a single .h5ad -> load directly
      - if it's a .zip -> extract, detect format (or use forced_format),
        and dispatch to the matching loader.
    Returns (adata, detected_format, workdir)
    """
    workdir = new_workdir()
    name = uploaded_file.name.lower()

    if name.endswith(".h5ad"):
        fpath = os.path.join(workdir, uploaded_file.name)
        with open(fpath, "wb") as f:
            f.write(uploaded_file.getbuffer())
        return load_h5ad(fpath), "h5ad", workdir

    if not name.endswith(".zip"):
        raise ValueError("Please upload a .zip of the sample folder, or a .h5ad file.")

    extract_zip(uploaded_file, workdir)
    fmt = forced_format or detect_format(workdir)

    if fmt == "visium":
        return load_visium(workdir), "visium", workdir
    if fmt == "xenium":
        return load_xenium(workdir), "xenium", workdir
    if fmt == "h5ad":
        return load_h5ad(workdir), "h5ad", workdir

    raise ValueError(
        "Could not auto-detect data format. Expected a SpaceRanger Visium "
        "'outs' folder, a Xenium output folder, or a .h5ad file — zipped."
    )


def cleanup(workdir):
    shutil.rmtree(workdir, ignore_errors=True)
