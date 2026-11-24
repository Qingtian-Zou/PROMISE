"""AnnData I/O for raw per-sample h5ad + the joint embedding sidecar."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np

from .protein import _sample_protein_columns, protein_presence_mask, slice_protein
from .rna import _sample_ensembl_columns, gene_presence_mask, slice_rna_counts
from .gene_ids import get_stpath_ensembl_set, get_symbol2ensembl


def read_sample(
    h5ad_path: Path,
    joint_cache_path: Path | None = None,
    gene_vocab: list[str] | None = None,
    protein_vocab: list[str] | None = None,
    require_joint: bool = True,
    require_protein: bool = True,
    symbol2ensembl_path: Path | str | None = None,
) -> dict:
    """Load one sample's raw h5ad plus the joint-embedding sidecar.

    The raw h5ad is the output of ``scripts/convert_to_h5ad.py`` — RNA in
    ``X``, protein in ``obsm['protein']``, spatial info in ``obsm['spatial']``
    and ``uns['spatial']``. When ``require_joint`` is True, the joint sidecar
    ``joint.npz`` (written by ``scripts/compute_joint_embeddings.py``) supplies
    the (n_kept, n_joint) STPath embedding plus the aligned barcodes. The raw
    h5ad is then subset to those barcodes, in the cache's order, so every
    array returned shares one row index.

    Returned keys (every key is always present; values may be ``None``):
      library_id : str
      barcodes   : np.ndarray[str], shape (n,)
      joint      : np.ndarray[float32], shape (n, n_joint), or ``None`` when
                   ``require_joint`` is False
      protein    : np.ndarray[float32], shape (n, n_protein) — from
                   obsm["protein"], or ``None`` when ``require_protein`` is False.
                   When ``protein_vocab`` is given, the raw columns are scattered
                   into that Ensembl vocabulary (width ``len(protein_vocab)``);
                   otherwise the raw obsm matrix is returned as-is (legacy panel).
      protein_present: np.ndarray[bool], shape (len(protein_vocab),) — which vocab
                   Ensembl ids this sample measured (the per-protein presence mask),
                   or ``None`` when ``protein_vocab`` is ``None`` or protein is
                   not read.
      rna        : np.ndarray[int32], shape (n, len(gene_vocab)), or ``None``
                   when ``gene_vocab`` is ``None``
      rna_present: np.ndarray[bool], shape (len(gene_vocab),) — which vocab genes
                   this sample actually measured (the per-gene presence mask), or
                   ``None`` when ``gene_vocab`` is ``None``

    When ``gene_vocab`` is ``None``, the ``rna`` / ``rna_present`` values are
    ``None`` (the stats-computation path doesn't need them). The keys are always
    present so callers can use a uniform ``rec["rna"] is not None`` check; the
    same holds for ``protein`` / ``protein_present`` vs ``protein_vocab``.

    When ``require_joint`` is False, the joint sidecar is not read and every
    raw-h5ad spot is returned; ``joint`` is ``None``. Likewise, when
    ``require_protein`` is False (a test sample with no Antibody Capture),
    ``obsm['protein']`` is not read and ``protein`` is ``None``. In both cases
    the caller (Dataset / stats) is responsible for inserting a zero
    placeholder and the matching ``has_joint`` / ``has_protein`` flag.
    """
    adata = ad.read_h5ad(h5ad_path)
    adata.var_names_make_unique()
    obs_names_raw = adata.obs_names.to_numpy().astype(str)
    # Duplicate obs_names would silently mis-align rows downstream: the
    # cache-barcode → raw-row dict below keeps only the last occurrence of any
    # duplicate, so an `adata[order].copy()` reorder would repeat one raw row
    # to fill every collision. Refuse to load such an h5ad rather than
    # corrupting the per-spot alignment.
    if len(set(obs_names_raw)) != len(obs_names_raw):
        raise ValueError(
            f"{h5ad_path}: adata.obs_names contains duplicates — per-spot "
            "alignment between RNA, protein, and the joint cache cannot be "
            "guaranteed. Fix the upstream h5ad."
        )
    library_id = str(adata.uns.get("library_id", Path(h5ad_path).stem))

    if require_joint:
        if joint_cache_path is None:
            raise ValueError(
                f"{h5ad_path}: require_joint=True but no joint_cache_path provided."
            )
        cache_path = Path(joint_cache_path)
        if not cache_path.exists():
            raise FileNotFoundError(
                f"{h5ad_path}: missing joint embedding cache at {cache_path}. "
                "Run scripts/compute_joint_embeddings.py to populate it."
            )
        with np.load(cache_path, allow_pickle=False) as z:
            joint = z["embeddings"].astype(np.float32)
            cache_barcodes = z["barcodes"].astype(str)
        raw_index = {b: i for i, b in enumerate(obs_names_raw)}
        missing = [b for b in cache_barcodes if b not in raw_index]
        if missing:
            raise ValueError(
                f"{cache_path}: {len(missing)} cached barcode(s) absent from "
                f"{h5ad_path} (e.g. {missing[:3]}). Cache is stale — recompute "
                "via scripts/compute_joint_embeddings.py --force."
            )
        order = np.array([raw_index[b] for b in cache_barcodes], dtype=np.int64)
        adata = adata[order].copy()
        barcodes = cache_barcodes
    else:
        joint = None
        barcodes = obs_names_raw

    if require_protein:
        if protein_vocab is not None:
            # Resolve antibody Ensembl-id → columns once, shared by the scatter
            # and the presence mask (avoids resolving twice).
            col_map = _sample_protein_columns(adata)
            protein = slice_protein(adata, protein_vocab, col_map=col_map)
            protein_present = protein_presence_mask(adata, protein_vocab, col_map=col_map)
        else:
            protein = np.asarray(adata.obsm["protein"], dtype=np.float32)
            protein_present = None
    else:
        protein = None
        protein_present = None

    out: dict = {
        "library_id": library_id,
        "barcodes": barcodes,
        "joint": joint,
        "protein": protein,
        "protein_present": protein_present,
    }
    if gene_vocab is not None:
        # Resolve var_names → ENSG columns once, shared by the scatter and the
        # presence mask (avoids canonicalizing ~20k symbols twice).
        mapping = get_symbol2ensembl(symbol2ensembl_path)
        ensembl_set = get_stpath_ensembl_set(symbol2ensembl_path)
        col_map = _sample_ensembl_columns(adata, mapping, ensembl_set=ensembl_set)
        out["rna"] = slice_rna_counts(adata, gene_vocab, col_map=col_map)
        out["rna_present"] = gene_presence_mask(adata, gene_vocab, col_map=col_map)
    else:
        out["rna"] = None
        out["rna_present"] = None
    return out
