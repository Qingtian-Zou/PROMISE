"""Pytest fixtures for the tri-omics data-pipeline test suite."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from triomics.data import (  # noqa: E402
    PreprocStats,
    compute_stats,
    resolve_sample_specs,
)
from triomics.data.protein import build_protein_vocab  # noqa: E402
from triomics.data.rna import build_gene_vocab  # noqa: E402

# Bundled samples under data/h5ad/ (each with a matching data/embeddings/<id>/joint.npz);
# Tonsil is the held-out test sample.
TRAIN_LIBRARY_IDS: list[str] = [
    "Human_Breast_Cancer_Visium_RNA-Protein-IF",
    "Human_Glioblastoma_Visium_RNA-Protein-IF",
]
TEST_LIBRARY_IDS: list[str] = [
    "Human_Tonsil_RNA-Protein-HE",
]


@pytest.fixture(scope="session")
def h5ad_root() -> Path:
    root = _REPO_ROOT / "data" / "h5ad"
    missing = [
        lib
        for lib in TRAIN_LIBRARY_IDS + TEST_LIBRARY_IDS
        if not (root / f"{lib}.h5ad").exists()
    ]
    if missing:
        pytest.skip(f"missing raw h5ad for samples: {missing}")
    return root


@pytest.fixture(scope="session")
def cache_root(h5ad_root: Path) -> Path:
    root = _REPO_ROOT / "data" / "embeddings"
    missing = [
        lib
        for lib in TRAIN_LIBRARY_IDS + TEST_LIBRARY_IDS
        if not (root / lib / "joint.npz").exists()
    ]
    if missing:
        pytest.skip(f"missing joint.npz for samples: {missing}")
    return root


@pytest.fixture(scope="session")
def train_library_ids() -> list[str]:
    return list(TRAIN_LIBRARY_IDS)


@pytest.fixture(scope="session")
def test_library_ids() -> list[str]:
    return list(TEST_LIBRARY_IDS)


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


@pytest.fixture(scope="session")
def train_folder(h5ad_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Isolated folder of just the bundled train samples (data/h5ad/ is shared
    with many other datasets, so folder-discovery tests need a clean dir)."""
    d = tmp_path_factory.mktemp("train_h5ad")
    for lib in TRAIN_LIBRARY_IDS:
        _link_or_copy(h5ad_root / f"{lib}.h5ad", d / f"{lib}.h5ad")
    return d


@pytest.fixture(scope="session")
def test_folder(h5ad_root: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Isolated folder of just the bundled held-out test sample(s)."""
    d = tmp_path_factory.mktemp("test_h5ad")
    for lib in TEST_LIBRARY_IDS:
        _link_or_copy(h5ad_root / f"{lib}.h5ad", d / f"{lib}.h5ad")
    return d


@pytest.fixture(scope="session")
def train_specs(h5ad_root: Path, cache_root: Path):
    return resolve_sample_specs(h5ad_root, cache_root, TRAIN_LIBRARY_IDS)


@pytest.fixture(scope="session")
def test_specs(h5ad_root: Path, cache_root: Path):
    return resolve_sample_specs(h5ad_root, cache_root, TEST_LIBRARY_IDS)


N_GENES_FIXTURE = 200


@pytest.fixture(scope="session")
def gene_vocab(train_specs) -> list[str]:
    """Small fixed vocab so the test suite stays fast. Pick the first ~200 genes
    in the train sample intersection ∩ STPath vocabulary."""
    symbol2ensembl = _REPO_ROOT / "model_weights" / "stpath" / "symbol2ensembl.json"
    if not symbol2ensembl.exists():
        pytest.skip(f"STPath vocab missing at {symbol2ensembl}")
    h5ad_paths = [s.h5ad_path for s in train_specs]
    return build_gene_vocab(
        h5ad_paths=h5ad_paths,
        symbol2ensembl_path=symbol2ensembl,
        n_hvg=N_GENES_FIXTURE,
    )


@pytest.fixture(scope="session")
def protein_vocab(train_specs) -> list[str]:
    """Union of Ensembl ids over the train samples' antibody panels.

    No data-contents skip: ``build_protein_vocab`` raises loudly if a train sample
    lacks ``uns['protein_ids']``, so a real regression in the protein path surfaces as
    a failure rather than a silently-green skip that cascades through ``stats`` and
    every dependent test. Only genuinely environmental gaps (missing h5ad / joint.npz /
    STPath vocab) skip — via ``h5ad_root`` / ``cache_root`` / ``gene_vocab``.
    """
    return build_protein_vocab(h5ad_paths=[s.h5ad_path for s in train_specs])


@pytest.fixture(scope="session")
def stats(train_specs, test_specs, gene_vocab, protein_vocab) -> PreprocStats:
    return compute_stats(
        train_specs,
        gene_vocab=gene_vocab,
        protein_vocab=protein_vocab,
        seed=1337,
        val_frac=0.10,
        test_specs=test_specs,
        sample_order=TRAIN_LIBRARY_IDS + TEST_LIBRARY_IDS,
    )
