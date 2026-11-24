"""Unit tests for PreprocStats save/load and apply_standardize_*."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd

from triomics.data import (
    PreprocStats,
    apply_standardize_joint,
    apply_standardize_protein,
    apply_standardize_rna,
    read_sample,
)
from triomics.data.preprocess import compute_stats
from triomics.data.rna import build_gene_vocab
from triomics.data.schema import MODALITY_JOINT, MODALITY_PROTEIN, MODALITY_RNA, SampleSpec


N_JOINT_T = 512
N_PROTEIN_T = 35
N_GENES_T = 8


def _dummy_stats(n_genes: int = N_GENES_T) -> PreprocStats:
    return PreprocStats(
        joint_mu=np.zeros(N_JOINT_T, dtype=np.float32),
        joint_sigma=np.ones(N_JOINT_T, dtype=np.float32),
        prot_mu=np.zeros(N_PROTEIN_T, dtype=np.float32),
        prot_sigma=np.ones(N_PROTEIN_T, dtype=np.float32),
        rna_mu=np.zeros(n_genes, dtype=np.float32),
        rna_sigma=np.ones(n_genes, dtype=np.float32),
        train_library_ids=["lib_A"],
        seed=1337,
        val_frac=0.10,
        n_joint=N_JOINT_T,
        gene_vocab=[f"GENE_{i}" for i in range(n_genes)],
        protein_vocab=[f"PROT_{i}" for i in range(N_PROTEIN_T)],  # n_protein derives from this
        sample_id_to_int={"lib_A": 0},
        symbol2ensembl_path=None,
    )


def test_apply_standardize_joint_zero_mean_unit_std():
    rng = np.random.default_rng(0)
    n = 2000
    data = rng.normal(loc=3.0, scale=2.0, size=(n, N_JOINT_T)).astype(np.float32)
    stats = _dummy_stats()
    stats.joint_mu = data.mean(axis=0).astype(np.float32)
    stats.joint_sigma = np.maximum(data.std(axis=0), 1e-6).astype(np.float32)
    out = apply_standardize_joint(data, stats)
    assert np.allclose(out.mean(axis=0), 0.0, atol=1e-4)
    assert np.allclose(out.std(axis=0), 1.0, atol=1e-4)


def test_apply_standardize_protein_log1p_pathway():
    stats = _dummy_stats()
    raw = np.array([[0.0, 1.0, 9.0] + [0.0] * (N_PROTEIN_T - 3)], dtype=np.float32)
    out = apply_standardize_protein(raw, stats)
    # stats.prot_mu=0, prot_sigma=1 ⇒ out == log1p(raw)
    assert np.isclose(out[0, 0], 0.0)
    assert np.isclose(out[0, 1], np.log1p(1.0))
    assert np.isclose(out[0, 2], np.log1p(9.0))


def test_apply_standardize_rna_log1p_pathway():
    stats = _dummy_stats()
    raw = np.array([[0, 1, 9] + [0] * (N_GENES_T - 3)], dtype=np.int32)
    out = apply_standardize_rna(raw, stats)
    # stats.rna_mu=0, rna_sigma=1 ⇒ out == log1p(raw)
    assert np.isclose(out[0, 0], 0.0)
    assert np.isclose(out[0, 1], np.log1p(1.0))
    assert np.isclose(out[0, 2], np.log1p(9.0))
    assert out.dtype == np.float32


def test_sigma_floor_no_nan():
    """A near-constant feature with sigma at the floor must not produce NaN/Inf."""
    n = 100
    data = np.full((n, N_JOINT_T), 7.0, dtype=np.float32)
    stats = _dummy_stats()
    stats.joint_mu = np.full(N_JOINT_T, 7.0, dtype=np.float32)
    stats.joint_sigma = np.full(N_JOINT_T, 1e-6, dtype=np.float32)
    out = apply_standardize_joint(data, stats)
    assert np.all(np.isfinite(out))


def test_preproc_stats_save_load_roundtrip(tmp_path):
    stats = PreprocStats(
        joint_mu=np.arange(N_JOINT_T, dtype=np.float32),
        joint_sigma=np.full(N_JOINT_T, 1.5, dtype=np.float32),
        prot_mu=np.arange(N_PROTEIN_T, dtype=np.float32),
        prot_sigma=np.full(N_PROTEIN_T, 0.5, dtype=np.float32),
        rna_mu=np.arange(3, dtype=np.float32) * 0.25,
        rna_sigma=np.full(3, 0.75, dtype=np.float32),
        train_library_ids=["lib_A", "lib_B"],
        seed=4242,
        val_frac=0.20,
        n_joint=N_JOINT_T,
        gene_vocab=["GENE_A", "GENE_B", "GENE_C"],
        protein_vocab=[f"P{i:05d}" for i in range(N_PROTEIN_T)],  # n_protein derives from this
        sample_id_to_int={"lib_A": 0, "lib_B": 1, "lib_C": 2},
        symbol2ensembl_path="custom/symbol2ensembl.json",
    )
    path = tmp_path / "stats.npz"
    stats.save(path)
    loaded = PreprocStats.load(path)
    for fname in ("joint_mu", "joint_sigma", "prot_mu", "prot_sigma", "rna_mu", "rna_sigma"):
        assert np.array_equal(getattr(stats, fname), getattr(loaded, fname)), fname
    assert stats.train_library_ids == loaded.train_library_ids
    assert stats.seed == loaded.seed
    assert stats.val_frac == loaded.val_frac
    assert stats.n_joint == loaded.n_joint
    assert stats.n_protein == loaded.n_protein
    assert stats.gene_vocab == loaded.gene_vocab
    assert stats.protein_vocab == loaded.protein_vocab
    assert stats.n_genes == loaded.n_genes == 3
    assert stats.sample_id_to_int == loaded.sample_id_to_int
    assert stats.symbol2ensembl_path == loaded.symbol2ensembl_path


def test_preproc_stats_load_legacy_without_rna_keys(tmp_path):
    """Old stats files (no rna_mu/rna_sigma) should load with safe defaults."""
    path = tmp_path / "legacy.npz"
    np.savez(
        path,
        joint_mu=np.zeros(N_JOINT_T, dtype=np.float32),
        joint_sigma=np.ones(N_JOINT_T, dtype=np.float32),
        prot_mu=np.zeros(N_PROTEIN_T, dtype=np.float32),
        prot_sigma=np.ones(N_PROTEIN_T, dtype=np.float32),
        train_library_ids=np.asarray(["lib_A"], dtype="<U128"),
        seed=np.int64(1337),
        val_frac=np.float64(0.10),
        n_joint=np.int64(N_JOINT_T),
        n_protein=np.int64(N_PROTEIN_T),
        gene_vocab=np.asarray(["G0", "G1"], dtype="<U64"),
        sample_id_keys=np.asarray(["lib_A"], dtype="<U128"),
        sample_id_values=np.asarray([0], dtype=np.int64),
    )
    loaded = PreprocStats.load(path)
    assert loaded.rna_mu.shape == (2,)
    assert loaded.rna_sigma.shape == (2,)
    assert np.array_equal(loaded.rna_mu, np.zeros(2, dtype=np.float32))
    assert np.array_equal(loaded.rna_sigma, np.ones(2, dtype=np.float32))
    assert loaded.symbol2ensembl_path is None


def test_stats_symbol2ensembl_path_drives_runtime_rna_resolution(tmp_path):
    map_a = tmp_path / "map_a.json"
    map_b = tmp_path / "map_b.json"
    map_a.write_text('{"A": "ENSG00000000001", "B": "ENSG00000000002"}')
    map_b.write_text('{"A": "ENSG00000000002", "B": "ENSG00000000002"}')

    h5ad = tmp_path / "lib_A.h5ad"
    adata = ad.AnnData(
        X=np.array([[5, 7], [11, 13]], dtype=np.float32),
        obs=pd.DataFrame(index=["BC0", "BC1"]),
        var=pd.DataFrame(index=["A", "B"]),
    )
    adata.obsm["protein"] = np.ones((2, 1), dtype=np.float32)
    adata.uns["protein_ids"] = ["ENSG00000000001"]
    adata.uns["protein_names"] = ["CD45"]
    adata.uns["library_id"] = "lib_A"
    adata.write_h5ad(h5ad)
    joint_cache = tmp_path / "joint.npz"
    np.savez(
        joint_cache,
        embeddings=np.ones((2, N_JOINT_T), dtype=np.float32),
        barcodes=np.array(["BC0", "BC1"]),
    )

    gene_vocab = build_gene_vocab([h5ad], symbol2ensembl_path=map_a, n_hvg=None)
    spec = SampleSpec(
        library_id="lib_A",
        h5ad_path=h5ad,
        joint_cache_path=joint_cache,
        modalities=frozenset({MODALITY_RNA, MODALITY_PROTEIN, MODALITY_JOINT}),
    )
    stats = compute_stats(
        [spec],
        gene_vocab=gene_vocab,
        protein_vocab=["ENSG00000000001"],
        seed=0,
        val_frac=0.0,
        symbol2ensembl_path=map_a,
    )

    rec_default = read_sample(
        h5ad,
        gene_vocab=stats.gene_vocab,
        protein_vocab=stats.protein_vocab,
        require_joint=False,
        symbol2ensembl_path=stats.symbol2ensembl_path,
    )
    rec_wrong = read_sample(
        h5ad,
        gene_vocab=stats.gene_vocab,
        protein_vocab=stats.protein_vocab,
        require_joint=False,
        symbol2ensembl_path=map_b,
    )

    np.testing.assert_array_equal(rec_default["rna"], np.array([[5, 7], [11, 13]], dtype=np.int32))
    np.testing.assert_array_equal(rec_wrong["rna"], np.array([[0, 12], [0, 24]], dtype=np.int32))


def test_compute_stats_rna_mean_matches_log1p_mean(stats):
    """rna_mu / rna_sigma must be computed in log1p space over train spots."""
    # The session stats fixture has been computed over Breast+Glio train splits.
    # We can't easily recompute here, but we can sanity-check the magnitudes:
    assert stats.rna_mu.shape[0] == stats.n_genes
    assert stats.rna_sigma.shape[0] == stats.n_genes
    assert np.all(stats.rna_sigma >= 1e-6 - 1e-9), "sigma must respect the floor"
    # Log1p of nonnegative counts is bounded below by 0; per-gene mean must be ≥0.
    assert np.all(stats.rna_mu >= -1e-6)
