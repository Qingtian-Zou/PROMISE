"""Shared AnnData-contract helpers for the dataset → .h5ad converters.

The Visium / CITE-seq converters under ``scripts/`` all have to write the same
project AnnData contract (see CLAUDE.md): split Antibody Capture rows out of
``X``, attach a dense ``obsm["protein"]`` with unique ``uns["protein_names"]``,
record ``(col, row)`` full-res pixel coords, and stamp ``uns`` provenance keys.
Centralising those four operations here keeps the densify dtype, the coordinate
convention, the name-uniqueness rule, and the ``uns`` schema defined in exactly
one place instead of drifting across each converter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata.utils import make_index_unique

from triomics.data._vocab_util import require_aligned
from triomics.data.gene_ids import _is_missing_id


def split_antibody_capture(adata):
    """Split a 10x AnnData into RNA and (raw) Antibody Capture submatrices.

    ``var["gene_ids"]`` is already canonical — produced by the single reader of record
    (``read_10x_mtx_ensembl``), which gates each feature per modality and drops the
    non-resolving rows. This **trusts** those ids: no re-canonicalization against
    STPath's set and no name re-gating (control identity is decided once, at bake time);
    it only drops an Antibody Capture column whose id is missing, so a stray empty / NaN
    never leaks into ``protein_ids``.

    Returns ``(rna_adata, protein_X, protein_names, protein_ids)`` where ``rna_adata``
    is the Gene-Expression-only copy, ``protein_X`` is the (possibly sparse, possibly
    zero-column) Antibody Capture slice, and ``protein_names`` / ``protein_ids`` are its
    var names / Ensembl ids (used to unify proteins across samples). Feed all three
    straight into :func:`set_protein`. An empty ``protein_names`` means no Antibody
    Capture rows. ``protein_ids`` is ``None`` when the var frame has no ``gene_ids`` column.
    """
    feature_types = adata.var["feature_types"].astype(str)
    rna_mask = (feature_types == "Gene Expression").to_numpy()
    prot_mask = (feature_types == "Antibody Capture").to_numpy()
    if "gene_ids" in adata.var.columns:
        ids = adata.var["gene_ids"].to_list()
        valid_id_mask = np.array([not _is_missing_id(x) for x in ids], dtype=bool)
        prot_mask = prot_mask & valid_id_mask
    else:
        ids = None
    protein_X = adata.X[:, prot_mask]
    protein_names = adata.var_names[prot_mask].to_list()
    protein_ids = (
        [str(ids[i]) for i in np.flatnonzero(prot_mask)] if ids is not None else None
    )
    rna_adata = adata[:, rna_mask].copy()
    return rna_adata, protein_X, protein_names, protein_ids


def set_protein(adata, protein_X, protein_names, protein_ids=None) -> None:
    """Attach a protein matrix + names (+ Ensembl ids) under the project contract.

    Densifies sparse input to ``float32`` ``obsm["protein"]`` and writes
    ``uns["protein_names"]`` after :func:`make_index_unique` so duplicate antibody
    labels (e.g. isotype controls that share a cleaned name) can't collide on
    name→column lookups downstream.

    When ``protein_ids`` is given it is written verbatim to ``uns["protein_ids"]``,
    aligned 1:1 to the protein columns — this is the Ensembl id the data loader
    unifies proteins on. It must match the column count; pass ``None`` (and no
    ``protein_ids`` key is written) for sources without an Ensembl mapping.
    """
    if sp.issparse(protein_X):
        protein_X = protein_X.toarray()
    adata.obsm["protein"] = np.asarray(protein_X, dtype=np.float32)
    adata.uns["protein_names"] = make_index_unique(
        pd.Index([str(n) for n in protein_names])
    ).to_list()
    if protein_ids is not None:
        protein_ids = [str(i) for i in protein_ids]
        require_aligned("protein_ids", protein_ids, adata.obsm["protein"].shape[1])
        adata.uns["protein_ids"] = protein_ids


def apply_tissue_positions(adata, pos: pd.DataFrame) -> None:
    """Write Visium spot metadata + spatial coords from a tissue-positions frame.

    ``pos`` must already be reindexed to ``adata.obs_names`` and carry the
    columns ``in_tissue``, ``array_row``, ``array_col``, ``pxl_row_in_fullres``,
    ``pxl_col_in_fullres``. Sets int64 ``obs[in_tissue, array_row, array_col]``
    and ``obsm["spatial"]`` as ``(col, row)`` full-res pixel coords (float64),
    matching the Visium data loader's convention.
    """
    adata.obs[["in_tissue", "array_row", "array_col"]] = pos[
        ["in_tissue", "array_row", "array_col"]
    ].astype("int64")
    adata.obsm["spatial"] = np.column_stack(
        [pos["pxl_col_in_fullres"].to_numpy(), pos["pxl_row_in_fullres"].to_numpy()]
    ).astype(np.float64)


def write_provenance(adata, *, library_id, sample_id=None, source_dir=None, **extra) -> None:
    """Stamp the project's ``uns`` provenance keys.

    ``sample_id`` defaults to ``library_id``. ``source_dir`` should already be
    relative (e.g. ``os.path.relpath(src, start=out_dir)``) and is omitted when
    None. Any extra keyword args (``dataset``, ``organism``, ``tissue``,
    ``assay``, ``has_image``, ...) are written verbatim into ``uns``.
    """
    adata.uns["library_id"] = library_id
    adata.uns["sample_id"] = sample_id if sample_id is not None else library_id
    if source_dir is not None:
        adata.uns["source_dir"] = source_dir
    for key, value in extra.items():
        adata.uns[key] = value
