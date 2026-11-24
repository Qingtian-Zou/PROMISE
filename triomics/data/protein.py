"""Protein vocabulary (Ensembl ids) for the Dec_P NB reconstruction head.

The vocabulary is the **union** of Ensembl ids seen across the training samples,
fixed at stats-computation time and frozen into ``PreprocStats.protein_vocab``.
Each sample stores a per-antibody Ensembl id in ``adata.uns['protein_ids']``
(the gene encoding the antibody target, aligned to the columns of
``adata.obsm['protein']``), written by the converters from the 10x feature table
where every Antibody Capture row carries an Ensembl id (isotype controls have an
empty id and are dropped at conversion). A sample that never measured a vocab id
simply contributes an all-zero column for it. ``slice_protein`` scatters a
sample's columns into this vocabulary; ``protein_presence_mask`` reports which
vocab ids the sample actually measured, so the encoder and the NB loss can ignore
the unobserved (masked) ones rather than treat their zero placeholder as a real
zero.

This mirrors ``triomics.data.rna`` for the protein modality; the only structural
differences are that the canonical id is read straight from ``uns['protein_ids']``
(no symbol→id lookup) and validated only as a well-formed human ENSG
(``canonicalize_protein_id``) — decoupled from STPath's RNA panel, since DecP/EncP
train from scratch; antibody names are cosmetic/diagnostic, not used to decide
identity. The values are float intensities (not int counts), and there is no
HVG-selection step (antibody panels are tiny).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import anndata as ad
import numpy as np

from ._vocab_util import (
    presence_mask,
    require_aligned,
    resolve_columns,
    scatter_sum,
    union_preserve_order,
)
# _is_control_protein_name is re-exported here for the converters (scripts/_visium_io.py).
from .gene_ids import _is_control_protein_name, canonicalize_protein_id


def _protein_ids(adata: ad.AnnData) -> list[str]:
    """Return the per-antibody Ensembl ids aligned to ``obsm['protein']`` columns.

    A sample with a protein matrix but no ``uns['protein_ids']`` cannot be
    scattered into the Ensembl vocabulary — refuse it loudly rather than guess.
    This is the guard for an out-of-scope sample (one whose proteins have no
    Ensembl source, e.g. a DNA-tag CITE-seq panel) being used for the protein flow.
    """
    if "protein" not in adata.obsm:
        return []
    ids = adata.uns.get("protein_ids")
    if ids is None:
        raise ValueError(
            "adata has obsm['protein'] but no uns['protein_ids'] — the protein "
            "Ensembl vocabulary cannot be built without per-antibody Ensembl ids. "
            "Re-convert the sample with scripts/convert_to_h5ad.py (which sets "
            "protein_ids from the 10x feature table)."
        )
    n_cols = np.asarray(adata.obsm["protein"]).shape[1]
    ids = [str(x) for x in ids]
    require_aligned("uns['protein_ids']", ids, n_cols)
    return ids


def _protein_names(adata: ad.AnnData) -> list[str]:
    if "protein" not in adata.obsm:
        return []
    names = adata.uns.get("protein_names")
    n_cols = np.asarray(adata.obsm["protein"]).shape[1]
    if names is None:
        return [""] * n_cols
    names = [str(x) for x in names]
    require_aligned("uns['protein_names']", names, n_cols)
    return names


def _sample_protein_columns(
    adata: ad.AnnData,
    *,
    diagnostics: dict | None = None,
) -> dict[str, list[int]]:
    """Map each antibody-target Ensembl id reachable from ``adata`` to its column(s).

    Identity is the baked ``uns['protein_ids']`` (the authoritative layer), validated
    only as a well-formed human ENSG via ``canonicalize_protein_id`` — decoupled from
    STPath's RNA panel (EncP/DecP train from scratch). An empty / non-human id drops
    that column. Several antibodies may share one id (clone variants, the ``PTPRC-1``
    / ``PTPRC-2`` pair); all such columns are collected so their counts sum into one
    vocab column. Pass ``diagnostics`` to receive ``n_total`` / ``n_dropped`` and any
    control-named-but-kept antibodies (a bake-time control-filter miss).
    """
    names = _protein_names(adata)
    ids = _protein_ids(adata)
    resolved: list[str | None] = [canonicalize_protein_id(pid) for pid in ids]
    if diagnostics is not None:
        controls_with_id = [
            name
            for name, r in zip(names, resolved)
            if r is not None and _is_control_protein_name(name)
        ]
        diagnostics.update(
            n_total=len(ids),
            n_dropped=sum(1 for r in resolved if r is None),
            controls_with_id=controls_with_id,
        )
    return resolve_columns(resolved, lambda e: e)


def build_protein_vocab(h5ad_paths: list[Path]) -> list[str]:
    """Build the fixed protein vocabulary as the union of Ensembl ids.

    Take the **union** of every sample's ``uns['protein_ids']`` across all
    ``h5ad_paths`` (first-seen order), validated as well-formed human ENSGs and
    decoupled from STPath's RNA panel. Unlike the RNA path there is no HVG step —
    antibody panels are small enough to keep whole. Warns (mirroring
    ``build_gene_vocab``) when a sample drops antibodies, or carries a control-named
    antibody with a valid id (a bake-time control-filter miss).
    """
    if not h5ad_paths:
        raise ValueError("h5ad_paths is empty — cannot build protein vocab.")

    per_sample_ids: list[list[str]] = []
    for p in h5ad_paths:
        a = ad.read_h5ad(p)
        diag: dict = {}
        cols = _sample_protein_columns(a, diagnostics=diag)
        per_sample_ids.append(list(cols))
        n_total, n_dropped = diag["n_total"], diag["n_dropped"]
        if n_dropped:
            warnings.warn(
                f"{p.name}: {n_dropped}/{n_total} antibodies had no well-formed human "
                f"ENSG target id and were dropped from the protein vocabulary "
                f"({len(cols)} unique ENSG kept). Controls carry an empty id by design; "
                f"an unexpectedly high fraction means the protein_ids weren't baked by "
                f"the current converter.",
                stacklevel=2,
            )
        if diag["controls_with_id"]:
            warnings.warn(
                f"{p.name}: {len(diag['controls_with_id'])} antibody name(s) look like "
                f"controls but carry a valid id and were KEPT (identity is the baked id, "
                f"not the name): e.g. {diag['controls_with_id'][:5]}. If these are real "
                f"controls, re-bake so they get an empty id.",
                stacklevel=2,
            )
    union = union_preserve_order(per_sample_ids)
    if not union:
        raise ValueError(
            "Union of uns['protein_ids'] is empty — check that the samples carry "
            "well-formed human ENSG ids in uns['protein_ids'] (re-convert with "
            "scripts/convert_to_h5ad.py)."
        )
    return union


def slice_protein(
    adata: ad.AnnData,
    protein_vocab: list[str],
    col_map: dict[str, list[int]] | None = None,
) -> np.ndarray:
    """Return a dense ``(n_obs, len(protein_vocab))`` float32 protein matrix.

    ``protein_vocab`` is a list of Ensembl ids. Each sample antibody carries its
    Ensembl id in ``uns['protein_ids']``; values of every source column sharing one
    id are **summed** into that vocab column. Vocab ids the sample never measured
    get all-zero columns. Pass a precomputed ``col_map`` (from
    ``_sample_protein_columns``) to reuse one resolution across this and
    ``protein_presence_mask``.
    """
    if col_map is None:
        col_map = _sample_protein_columns(adata)
    return scatter_sum(
        np.asarray(adata.obsm["protein"], dtype=np.float32),
        col_map,
        protein_vocab,
        dtype=np.float32,
    )


def protein_presence_mask(
    adata: ad.AnnData,
    protein_vocab: list[str],
    col_map: dict[str, list[int]] | None = None,
) -> np.ndarray:
    """Return a ``(len(protein_vocab),)`` bool mask of ids this sample measured.

    ``mask[j]`` is True iff vocab id ``j`` is reachable from one of the sample's
    antibodies (i.e. the sample's panel includes it). A measured-but-zero id stays
    True (a real zero); an id absent from the panel is False (unobserved) so the
    encoder / NB loss can skip it. Pass a precomputed ``col_map`` to share
    resolution with ``slice_protein``.
    """
    if col_map is None:
        col_map = _sample_protein_columns(adata)
    return presence_mask(col_map, protein_vocab)
