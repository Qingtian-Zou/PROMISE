"""Tri-omics data pipeline (Phase 3)."""

from .dataset import (
    SpotDataset,
    build_split,
    detect_modalities,
    discover_sample_specs,
    discover_train_test_specs,
    h5ad_has_image,
    resolve_sample_specs,
)
from .io import read_sample
from .preprocess import (
    PreprocStats,
    apply_standardize_joint,
    apply_standardize_protein,
    apply_standardize_rna,
    compute_stats,
)
from .schema import (
    ALL_MODALITIES,
    MODALITY_JOINT,
    MODALITY_PROTEIN,
    MODALITY_RNA,
    SampleSpec,
    make_batch_fields,
)
from .splits import make_train_val_mask

__all__ = [
    "ALL_MODALITIES",
    "MODALITY_JOINT",
    "MODALITY_PROTEIN",
    "MODALITY_RNA",
    "PreprocStats",
    "SampleSpec",
    "SpotDataset",
    "apply_standardize_joint",
    "apply_standardize_protein",
    "apply_standardize_rna",
    "build_split",
    "compute_stats",
    "detect_modalities",
    "discover_sample_specs",
    "discover_train_test_specs",
    "h5ad_has_image",
    "make_batch_fields",
    "make_train_val_mask",
    "read_sample",
    "resolve_sample_specs",
]
