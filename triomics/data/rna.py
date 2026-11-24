"""RNA gene vocabulary + HVG selection for the Dec_R NB reconstruction head.

The vocabulary is the **union** of human ENSEMBL gene IDs seen across the
training samples, fixed at stats-computation time and frozen into
``PreprocStats.gene_vocab`` and anchored to STPath's gene space. Each sample gene
is resolved in two levels (see ``_sample_ensembl_columns``): first by its
authoritative ``var['gene_ids']`` value (kept iff it is a human ``ENSG`` in
STPath's id set), then — failing that — by looking the symbol up in
``symbol2ensembl.json``. Mouse / pig / out-of-vocab / unmapped genes are dropped,
so a sample that never measured a vocab gene simply contributes an all-zero column
for it. ``slice_rna_counts`` scatters a sample's counts into this vocabulary;
``gene_presence_mask`` reports which vocab genes the sample actually measured, so
the encoder and the NB loss can ignore the unobserved (masked) ones rather than
treat their zero placeholder as a real zero.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import anndata as ad
import numpy as np

from ._vocab_util import presence_mask, resolve_columns, scatter_sum, union_preserve_order
from .gene_ids import (
    canonicalize_gene,
    canonicalize_gene_id,
    get_stpath_ensembl_set,
    get_symbol2ensembl,
)


def _sample_ensembl_columns(
    adata: ad.AnnData,
    mapping: dict[str, str] | None = None,
    *,
    ensembl_set: frozenset[str] | None = None,
    diagnostics: dict | None = None,
) -> dict[str, list[int]]:
    """Map each human ENSG id reachable from ``adata`` to its source column(s).

    Resolution is two-level, anchored to STPath's gene space:
      1. the authoritative ``var['gene_ids']`` value (kept iff it is a human
         ``ENSG`` present in ``ensembl_set``); else
      2. the symbol looked up in ``symbol2ensembl.json`` (``mapping``).
    When ``var['gene_ids']`` is absent (legacy / synthetic fixtures) only the
    symbol path runs. A sample can carry several columns (an alias, a versioned
    id, a ``GRCh38__``-prefixed form) that resolve to the same ENSG; all such
    columns are collected so their counts can be summed into one vocab column.
    ``mapping`` / ``ensembl_set`` default to the cached repo
    ``symbol2ensembl.json`` and its derived id set. Pass a ``diagnostics`` dict to
    receive ``{n_total, n_dropped, dropped, mismatches}`` (``dropped`` is the list
    of source ``var_names`` that resolved to nothing; ``mismatches`` is a list of
    ``(symbol, symbol_ensg, gene_id_ensg)`` where the symbol disagreed with the
    honored ``gene_ids``) — used to warn once per sample at vocab-build time.
    """
    if mapping is None:
        mapping = get_symbol2ensembl()
    if ensembl_set is None:
        ensembl_set = get_stpath_ensembl_set()
    symbols = list(adata.var_names)
    has_gids = "gene_ids" in adata.var.columns
    gene_ids = [str(g) for g in adata.var["gene_ids"]] if has_gids else [None] * len(symbols)

    resolved: list[str | None] = []
    dropped: list[str] = []
    mismatches: list[tuple[str, str, str]] = []
    for g, s in zip(gene_ids, symbols):
        gid = canonicalize_gene_id(g, ensembl_set)  # level 1: authoritative gene_id
        sym = canonicalize_gene(
            s, mapping, ensembl_set=ensembl_set
        )  # level 2: symbol map (already in-set or None)
        if gid is not None:
            resolved.append(gid)
            if sym is not None and sym != gid:
                mismatches.append((str(s), sym, gid))  # honor gid, warn
        elif sym is not None:
            resolved.append(sym)
        else:
            resolved.append(None)
            dropped.append(str(s))
    if diagnostics is not None:
        diagnostics.update(
            n_total=len(symbols),
            n_dropped=len(dropped),
            dropped=dropped,
            mismatches=mismatches,
        )
    return resolve_columns(resolved, lambda e: e)


def build_gene_vocab(
    h5ad_paths: list[Path],
    symbol2ensembl_path: Path | str | None = None,
    n_hvg: int | None = 2000,
) -> list[str]:
    """Build the fixed RNA gene vocabulary as human ENSEMBL ids.

    Pipeline:
      1. Resolve every sample's genes to human ``ENSG`` ids anchored to STPath's
         id set — by the authoritative ``var['gene_ids']`` first, then the symbol
         map (``_sample_ensembl_columns``; mouse / pig / out-of-vocab dropped) —
         and take their **union** across all ``h5ad_paths`` (first-seen order).
      2. If ``n_hvg`` is not ``None``, restrict to the top-``n_hvg`` genes by
         log1p variance over the concatenation of all provided samples (raw
         counts), computed on the scattered ENSG matrix so a gene absent in a
         sample contributes its zero placeholder consistently.

    Returns the ordered ENSEMBL-id list.
    """
    if not h5ad_paths:
        raise ValueError("h5ad_paths is empty — cannot build vocab.")
    mapping = get_symbol2ensembl(symbol2ensembl_path)
    ensembl_set = get_stpath_ensembl_set(symbol2ensembl_path)

    # Read + resolve each sample once; keep the AnnData and its col_map so the
    # HVG pass below doesn't re-open the files or re-run var_names_make_unique /
    # the two-level resolution a second time.
    loaded: list[tuple[ad.AnnData, dict[str, list[int]]]] = []
    per_sample_ensg: list[list[str]] = []
    for p in h5ad_paths:
        a = ad.read_h5ad(p)
        a.var_names_make_unique()
        diag: dict = {}
        col_map = _sample_ensembl_columns(
            a, mapping, ensembl_set=ensembl_set, diagnostics=diag
        )

        n_total = diag["n_total"]
        n_dropped = diag["n_dropped"]
        if n_dropped:
            warnings.warn(
                f"{p.name}: {n_dropped}/{n_total} genes "
                f"({n_dropped / n_total:.1%}) had no STPath-known ENSEMBL id "
                f"(neither an in-vocab gene_id nor a mappable symbol) and were "
                f"dropped from the RNA vocabulary ({len(col_map)} unique ENSG kept). "
                f"An unexpectedly high fraction means the sample isn't human or "
                f"carries genes STPath was not trained with, which might be "
                f"out-of-scope for this project.",
                stacklevel=2,
            )
        mismatches = diag["mismatches"]
        if mismatches:
            examples = ", ".join(
                f"{s} (symbol→{se} vs gene_id→{ge})" for s, se, ge in mismatches[:5]
            )
            warnings.warn(
                f"{p.name}: {len(mismatches)} gene(s) whose symbol maps to a "
                f"different ENSEMBL id than the authoritative gene_ids; honored "
                f"gene_ids. e.g. {examples}.",
                stacklevel=2,
            )
        loaded.append((a, col_map))
        per_sample_ensg.append(list(col_map))
    union = union_preserve_order(per_sample_ensg)
    if not union:
        raise ValueError(
            "Union of genes resolved to STPath ENSEMBL ids is empty — check that "
            "the samples carry human gene_ids / symbols present in symbol2ensembl.json."
        )
    if n_hvg is None or n_hvg >= len(union):
        return union

    # Rank genes by log1p variance, computed **presence-weighted**: a gene only
    # accumulates from samples that actually measured it (mirroring the
    # presence-weighted standardization stats), so a gene absent from a sample's
    # panel doesn't get its variance diluted by forced-zero placeholder rows.
    sums = np.zeros(len(union), dtype=np.float64)
    sumsq = np.zeros(len(union), dtype=np.float64)
    n_g = np.zeros(len(union), dtype=np.float64)  # per-gene observed-row count
    for a, col_map in loaded:
        X = slice_rna_counts(a, union, col_map=col_map)
        present = gene_presence_mask(a, union, col_map=col_map)
        Xl = np.log1p(X.astype(np.float64))
        sums[present] += Xl[:, present].sum(axis=0)
        sumsq[present] += (Xl[:, present] * Xl[:, present]).sum(axis=0)
        n_g[present] += Xl.shape[0]
    n_safe = np.maximum(n_g, 1.0)
    mean = sums / n_safe
    var = sumsq / n_safe - mean * mean
    order = np.argsort(-var)[:n_hvg]
    keep = sorted(int(i) for i in order)
    return [union[i] for i in keep]


def slice_rna_counts(
    adata: ad.AnnData,
    gene_vocab: list[str],
    mapping: dict[str, str] | None = None,
    col_map: dict[str, list[int]] | None = None,
) -> np.ndarray:
    """Return a dense ``(n_obs, len(gene_vocab))`` int32 RNA-count matrix.

    ``gene_vocab`` is a list of human ENSEMBL ids. Each sample gene is resolved to
    its ENSG (gene_id-first, symbol fallback); counts of every source column
    sharing one ENSG are **summed** into that vocab column. Vocab genes the sample
    never measured get all-zero columns. ``mapping`` defaults to the cached repo
    ``symbol2ensembl.json``; pass a precomputed ``col_map`` (from
    ``_sample_ensembl_columns``) to reuse one resolution across this and
    ``gene_presence_mask`` (skips ``mapping``).
    """
    if col_map is None:
        col_map = _sample_ensembl_columns(adata, mapping)
    return scatter_sum(adata.X, col_map, gene_vocab, dtype=np.int32)


def gene_presence_mask(
    adata: ad.AnnData,
    gene_vocab: list[str],
    mapping: dict[str, str] | None = None,
    col_map: dict[str, list[int]] | None = None,
) -> np.ndarray:
    """Return a ``(len(gene_vocab),)`` bool mask of genes this sample measured.

    ``mask[j]`` is True iff vocab ENSG ``j`` is reachable from one of the
    sample's genes (i.e. the sample's panel includes it). A measured-but-zero
    gene stays True (a real zero); a gene absent from the panel is False
    (unobserved) so the encoder / NB loss can skip it. Pass a precomputed
    ``col_map`` to share name resolution with ``slice_rna_counts``.
    """
    if col_map is None:
        col_map = _sample_ensembl_columns(adata, mapping)
    return presence_mask(col_map, gene_vocab)
