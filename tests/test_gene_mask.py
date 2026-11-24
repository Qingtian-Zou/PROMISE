"""Unit tests for the union gene-vocabulary + per-gene masking RNA path."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch

from triomics.data.gene_ids import (
    canonicalize_gene,
    canonicalize_gene_id,
    get_stpath_ensembl_set,
    get_symbol2ensembl,
)
from triomics.data.rna import _sample_ensembl_columns, gene_presence_mask, slice_rna_counts
from triomics.losses import nb_neg_log_likelihood_per_spot
from triomics.models.encoders import EncR


# --- canonicalization --------------------------------------------------------


def test_canonicalize_gene_human_versioned_mouse_junk():
    m = get_symbol2ensembl()
    assert canonicalize_gene("VAV3", m) == "ENSG00000134215"
    # A versioned / already-ENSG form collapses to the clean human id.
    assert canonicalize_gene("ENSG00000163873.9", m) == "ENSG00000163873"
    # A versioned ENSG outside STPath's known gene set must not pass through.
    assert canonicalize_gene("ENSG99999999999.3", m) is None
    # Mouse symbol and pure junk both drop.
    assert canonicalize_gene("Cd4", m) is None
    assert canonicalize_gene("NOT_A_GENE_XYZ", m) is None


def test_canonicalize_gene_id_anchors_to_stpath_set():
    ens = get_stpath_ensembl_set()
    e_vav3 = canonicalize_gene("VAV3", get_symbol2ensembl())
    assert e_vav3 in ens
    # An in-set authoritative id is kept (version stripped); out-of-vocab / empty drop.
    assert canonicalize_gene_id(e_vav3, ens) == e_vav3
    assert canonicalize_gene_id(f"{e_vav3}.7", ens) == e_vav3
    assert canonicalize_gene_id("ENSG99999999999", ens) is None
    assert canonicalize_gene_id("ENSMUSG00000000001", ens) is None
    assert canonicalize_gene_id("", ens) is None


def test_gene_id_anchor_recovers_dropped_symbol_and_overrides_mismatch():
    m = get_symbol2ensembl()
    ens = get_stpath_ensembl_set()
    e_a = canonicalize_gene("VAV3", m)
    e_b = canonicalize_gene("GAPDH", m)
    assert e_a in ens and e_b in ens and e_a != e_b
    junk = "ENSG99999999999"
    assert junk not in ens

    # Row 0: symbol unmapped, but authoritative gene_id (e_a) is in-set.
    # Row 1: symbol VAV3 maps to e_a, but gene_id is e_b -> mismatch, honor gene_id.
    # Row 2: neither gene_id (out-of-vocab) nor symbol resolves -> dropped.
    var = pd.DataFrame(
        {"gene_ids": [e_a, e_b, junk]},
        index=["NOT_A_GENE_XYZ", "VAV3", "JUNK_SYM"],
    )
    adata = ad.AnnData(
        X=np.zeros((2, 3), dtype=np.float32),
        obs=pd.DataFrame(index=["BC0", "BC1"]),
        var=var,
    )
    diag: dict = {}
    col_map = _sample_ensembl_columns(adata, m, ensembl_set=ens, diagnostics=diag)

    assert col_map.get(e_a) == [0]  # recovered via gene_id
    assert col_map.get(e_b) == [1]  # honored gene_id over the symbol
    assert junk not in col_map  # dropped
    assert diag["n_dropped"] == 1
    assert ("VAV3", e_a, e_b) in diag["mismatches"]


def test_gene_id_absent_falls_back_to_symbol():
    """An h5ad with no gene_ids column (legacy / synthetic) uses the symbol path."""
    m = get_symbol2ensembl()
    e_vav3 = canonicalize_gene("VAV3", m)
    var = pd.DataFrame(index=["VAV3", "NOT_A_GENE_XYZ"])  # no gene_ids column
    adata = ad.AnnData(
        X=np.zeros((1, 2), dtype=np.float32),
        obs=pd.DataFrame(index=["BC0"]),
        var=var,
    )
    diag: dict = {}
    col_map = _sample_ensembl_columns(adata, m, diagnostics=diag)
    assert col_map.get(e_vav3) == [0]
    assert diag["n_dropped"] == 1
    assert diag["mismatches"] == []


def _colliding_symbol_pair(mapping: dict[str, str]) -> tuple[str, str, str]:
    """Find two symbol keys that resolve to the same human ENSG (for sum test)."""
    by_ensg: dict[str, list[str]] = {}
    for sym, ens in mapping.items():
        if str(ens).startswith("ENSG"):
            by_ensg.setdefault(str(ens), []).append(sym)
            if len(by_ensg[str(ens)]) >= 2:
                a, b = by_ensg[str(ens)][:2]
                return a, b, str(ens)
    pytest.skip("no two symbols share an ENSG in the mapping")


# --- scatter + presence mask -------------------------------------------------


def test_slice_and_mask_zero_fill_and_sum():
    m = get_symbol2ensembl()
    sym_a, sym_b, shared_ensg = _colliding_symbol_pair(m)
    other_ensg = canonicalize_gene("VAV3", m)
    assert other_ensg is not None and other_ensg != shared_ensg

    # var: two symbols collapsing to ``shared_ensg`` + VAV3 + a junk gene.
    var = pd.DataFrame(index=[sym_a, sym_b, "VAV3", "JUNK_GENE_X"])
    n = 3
    X = np.array(
        [[1, 2, 7, 99],
         [3, 4, 8, 99],
         [5, 6, 9, 99]],
        dtype=np.float32,
    )
    obs = pd.DataFrame(index=[f"BC_{i}" for i in range(n)])
    adata = ad.AnnData(X=X, obs=obs, var=var)

    # Vocab: shared ENSG, VAV3's ENSG, plus one ENSG the sample never measured.
    absent = "ENSG00000000000"
    vocab = [shared_ensg, other_ensg, absent]

    counts = slice_rna_counts(adata, vocab, mapping=m)
    present = gene_presence_mask(adata, vocab, mapping=m)

    assert counts.shape == (n, 3)
    # shared ENSG sums the two colliding columns (cols 0 and 1).
    np.testing.assert_array_equal(counts[:, 0], (X[:, 0] + X[:, 1]).astype(np.int32))
    # VAV3 column (index 2 in X).
    np.testing.assert_array_equal(counts[:, 1], X[:, 2].astype(np.int32))
    # absent gene zero-filled.
    np.testing.assert_array_equal(counts[:, 2], np.zeros(n, dtype=np.int32))
    np.testing.assert_array_equal(present, np.array([True, True, False]))


# --- masked NB ---------------------------------------------------------------


def test_masked_nb_matches_observed_subvector_and_ignores_masked():
    torch.manual_seed(0)
    B, C = 5, 6
    y = torch.randint(0, 30, (B, C)).float()
    mu = torch.rand(B, C) + 0.1
    theta = torch.rand(B, C) + 0.1
    lib = y.sum(dim=-1)
    mask = torch.tensor([1, 1, 1, 0, 0, 0], dtype=torch.bool).expand(B, C).contiguous()

    masked = nb_neg_log_likelihood_per_spot(y, mu, theta, lib, feat_mask=mask)
    # Equivalent to running the unmasked loss on just the observed sub-columns.
    sub = nb_neg_log_likelihood_per_spot(
        y[:, :3], mu[:, :3], theta[:, :3], lib
    )
    assert torch.allclose(masked, sub, atol=1e-5)

    # Stuffing arbitrary values into the masked-out columns must not change it.
    y2 = y.clone(); y2[:, 3:] = 999.0
    mu2 = mu.clone(); mu2[:, 3:] = 5.0
    masked2 = nb_neg_log_likelihood_per_spot(y2, mu2, theta, lib, feat_mask=mask)
    assert torch.allclose(masked, masked2, atol=1e-5)


def test_masked_nb_none_is_plain_mean():
    torch.manual_seed(1)
    B, C = 4, 5
    y = torch.randint(0, 20, (B, C)).float()
    mu = torch.rand(B, C) + 0.1
    theta = torch.rand(B, C) + 0.1
    lib = y.sum(dim=-1)
    none_mask = nb_neg_log_likelihood_per_spot(y, mu, theta, lib, feat_mask=None)
    all_ones = nb_neg_log_likelihood_per_spot(
        y, mu, theta, lib, feat_mask=torch.ones(B, C, dtype=torch.bool)
    )
    assert torch.allclose(none_mask, all_ones, atol=1e-6)


# --- encoder mask channel ----------------------------------------------------


def test_encr_invariant_to_masked_column_values():
    torch.manual_seed(0)
    enc = EncR(D=32, n_genes=8)
    enc.eval()
    B, G = 4, 8
    x = torch.randn(B, G)
    mask = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.bool).expand(B, G).contiguous()
    with torch.no_grad():
        z1, zh1 = enc(x, mask)
        x2 = x.clone()
        x2[:, 4:] = 123.0  # garbage in the unobserved columns
        z2, zh2 = enc(x2, mask)
    assert torch.allclose(z1, z2, atol=1e-6)
    assert torch.allclose(zh1, zh2, atol=1e-6)


def test_encr_input_width_is_doubled():
    enc = EncR(D=16, n_genes=10)
    first = enc.backbone[0]
    assert first.in_features == 20  # 2 * n_genes (values ‖ mask)
