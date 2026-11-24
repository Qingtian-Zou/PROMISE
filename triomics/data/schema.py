"""Dataclasses and the per-spot batch dtype contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

MODALITY_JOINT = "joint"
MODALITY_PROTEIN = "protein"
MODALITY_RNA = "rna"
ALL_MODALITIES: frozenset[str] = frozenset({MODALITY_JOINT, MODALITY_PROTEIN, MODALITY_RNA})


@dataclass(frozen=True)
class SampleSpec:
    """Where to find a sample's raw h5ad + its joint-embedding cache.

    ``h5ad_path`` is the per-sample file written by ``scripts/convert_to_h5ad.py``
    and is always required. ``joint_cache_path`` is the ``joint.npz`` sidecar
    written by ``scripts/compute_joint_embeddings.py``; it is consulted only
    when ``MODALITY_JOINT`` is in ``modalities``.
    """

    library_id: str
    h5ad_path: Path
    joint_cache_path: Path
    modalities: frozenset[str] = field(default_factory=lambda: ALL_MODALITIES)


def make_batch_fields(
    n_joint: int, n_protein: int, n_genes: int
) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Per-spot batch dtype contract, parameterized by the run's dimensions.

    RNA carries only raw counts (``rna_raw``) plus its presence mask; the model
    standardizes on device (``TriOmicsFM.compute_step``), so there is no
    dataset-emitted ``rna_std`` field — unlike protein, whose small ``protein_std``
    is still precomputed.
    """
    return {
        "barcode":     ("str",     ()),
        "joint_emb":   ("float32", (n_joint,)),
        "has_joint":   ("bool",    ()),
        "protein_raw": ("float32", (n_protein,)),
        "protein_std": ("float32", (n_protein,)),
        "protein_feat_mask": ("bool", (n_protein,)),
        "has_protein": ("bool",    ()),
        "rna_raw":      ("float32", (n_genes,)),
        "rna_feat_mask": ("bool",   (n_genes,)),
        "has_rna":      ("bool",    ()),
        "sample_id":    ("int64",   ()),
    }
