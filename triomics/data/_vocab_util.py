"""Shared vocabulary scatter/presence helpers for the RNA and protein modalities.

Both modalities follow one algorithm: resolve each source column name to a
canonical id (human ``ENSG`` for both RNA and protein), collect the
source column indices that share each id, then scatter-sum a sample's columns into
a fixed vocabulary and report which vocab entries the sample actually measured.
``triomics.data.rna`` and ``triomics.data.protein`` are thin wrappers that supply
the canonicalizer, the source matrix, and the output dtype — keeping the
scatter / presence / union logic in one place so a fix can't silently drift
between the two modalities.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import numpy as np
import scipy.sparse


def union_preserve_order(lists: Iterable[Iterable[str]]) -> list[str]:
    """Union of several iterables of strings, preserving first-seen order."""
    seen: dict[str, None] = {}
    for lst in lists:
        for item in lst:
            if item not in seen:
                seen[item] = None
    return list(seen)


def resolve_columns(
    names: Sequence[str], canonicalize: Callable[[str], str | None]
) -> dict[str, list[int]]:
    """Map each canonical id reachable from ``names`` to its source column(s).

    Several source columns (aliases, clone variants, versioned / prefixed forms)
    can resolve to the same canonical id; all such indices are collected so their
    values can be summed into one vocab column. ``canonicalize`` returns ``None``
    to drop a column (non-human, control, unmapped).
    """
    col_map: dict[str, list[int]] = {}
    for j, name in enumerate(names):
        cid = canonicalize(name)
        if cid is not None:
            col_map.setdefault(cid, []).append(j)
    return col_map


def scatter_sum(
    source,
    col_map: dict[str, list[int]],
    vocab: Sequence[str],
    *,
    dtype,
) -> np.ndarray:
    """Scatter-sum a sample's source columns into a fixed ``vocab``.

    Returns a dense ``(n_obs, len(vocab))`` array of ``dtype``; vocab entries the
    sample never measured get all-zero columns.

    The whole scatter is a single matrix product ``source @ S``, where ``S`` is a
    ``(n_src_cols, len(vocab))`` 0/1 sparse matrix with ``S[j, v] = 1`` for every
    source column ``j`` that ``col_map`` routes to vocab entry ``v`` (multiple
    source columns sharing one id sum into that vocab column, exactly as the
    per-entry loop did). This replaces ~``len(vocab)`` (≈20k) sparse column
    slices + ``toarray`` calls per sample with one CSR×CSC product.
    """
    n_obs, n_src = source.shape
    n_vocab = len(vocab)
    vocab_index = {key: v for v, key in enumerate(vocab)}

    rows: list[int] = []
    cols: list[int] = []
    for key, src_cols in col_map.items():
        v = vocab_index.get(key)
        if v is None:
            continue
        for j in src_cols:
            rows.append(j)
            cols.append(v)
    scatter = scipy.sparse.csc_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(n_src, n_vocab),
    )

    if scipy.sparse.issparse(source):
        out = np.asarray((source.tocsr() @ scatter).todense())
    else:
        # dense (n_obs, n_src) @ sparse (n_src, n_vocab): route through the sparse
        # operand's matmul so we never densify the (n_src, n_vocab) scatter.
        out = np.asarray((scatter.T @ np.asarray(source).T).T)
    return out.astype(dtype, copy=False)


def presence_mask(col_map: dict[str, list[int]], vocab: Sequence[str]) -> np.ndarray:
    """Return a ``(len(vocab),)`` bool mask of which vocab entries the sample measured."""
    present = col_map.keys()
    return np.fromiter((k in present for k in vocab), dtype=bool, count=len(vocab))


def require_aligned(label: str, values: Sequence, n_cols: int) -> None:
    """Raise if an ``obsm['protein']``-aligned vector's length != the column count.

    One place for the invariant shared by ``uns['protein_ids']`` /
    ``uns['protein_names']`` (read side) and ``set_protein`` (write side).
    """
    if len(values) != n_cols:
        raise ValueError(
            f"{label} has {len(values)} entries but obsm['protein'] has "
            f"{n_cols} columns — they must align."
        )
