"""Unit tests for the union protein-vocabulary + per-protein masking path.

Mirrors ``tests/test_gene_mask.py`` for the protein modality. Proteins are unified
on the per-antibody Ensembl id stored in ``uns['protein_ids']`` (written by the
converters), so these tests build adata with that field directly — hermetic, no
network, no symbol→id map.
"""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import torch

from triomics.data.gene_ids import canonicalize_protein_id
from triomics.data.protein import build_protein_vocab, protein_presence_mask, slice_protein
from triomics.models.encoders import EncP


# --- protein id validity (decoupled from STPath's RNA panel) -----------------


def test_canonicalize_protein_id_admits_wellformed_human_ensg_decoupled_from_panel():
    # A well-formed human ENSG is kept even if STPath's RNA vocab would drop it
    # (contrast canonicalize_gene_id, which gates on RNA-panel membership). Version
    # suffix is stripped.
    assert canonicalize_protein_id("ENSG99999999999") == "ENSG99999999999"
    assert canonicalize_protein_id("ENSG00000177575.7") == "ENSG00000177575"


def test_canonicalize_protein_id_rejects_nonhuman_malformed_and_sentinels():
    assert canonicalize_protein_id("ENSMUSG00000000001") is None  # mouse
    assert canonicalize_protein_id("ENSSSCG00000000001") is None  # pig
    assert canonicalize_protein_id("ENSG") is None                # no digits
    assert canonicalize_protein_id("ENSGABC123") is None          # non-digit body
    assert canonicalize_protein_id("NOT_AN_ENSG") is None
    for sentinel in ("", "nan", "NA", "none", "null", None):
        assert canonicalize_protein_id(sentinel) is None


# --- scatter + presence mask -------------------------------------------------


def test_slice_and_mask_zero_fill_and_sum():
    # Two antibodies sharing one Ensembl id (a clone pair) + a distinct target +
    # a control whose empty id must be ignored entirely.
    protein_ids = ["ENSG00000081237", "ENSG00000081237", "ENSG00000177575", ""]
    n = 3
    P = np.array(
        [[1.0, 2.0, 7.0, 99.0],
         [3.0, 4.0, 8.0, 99.0],
         [5.0, 6.0, 9.0, 99.0]],
        dtype=np.float32,
    )
    obs = pd.DataFrame(index=[f"BC_{i}" for i in range(n)])
    adata = ad.AnnData(
        X=np.zeros((n, 1), dtype=np.float32),
        obs=obs,
        var=pd.DataFrame(index=["g0"]),
    )
    adata.obsm["protein"] = P
    adata.uns["protein_names"] = ["PTPRC-1", "PTPRC-2", "CD163-1", "mouse_IgG2a"]
    adata.uns["protein_ids"] = protein_ids

    # Vocab: PTPRC's id, CD163's id, plus one never measured.
    absent = "ENSG00000000000"
    vocab = ["ENSG00000081237", "ENSG00000177575", absent]

    counts = slice_protein(adata, vocab)
    present = protein_presence_mask(adata, vocab)

    assert counts.shape == (n, 3)
    assert counts.dtype == np.float32
    # PTPRC id sums the two colliding columns (0 and 1).
    np.testing.assert_array_equal(counts[:, 0], (P[:, 0] + P[:, 1]))
    # CD163 column (index 2 in P).
    np.testing.assert_array_equal(counts[:, 1], P[:, 2])
    # Absent id zero-filled (the empty-id control column never leaks in).
    np.testing.assert_array_equal(counts[:, 2], np.zeros(n, dtype=np.float32))
    np.testing.assert_array_equal(present, np.array([True, True, False]))


def test_protein_runtime_drops_empty_and_malformed_ids(tmp_path):
    """Identity is the baked id. Controls carry an EMPTY id (dropped at the id layer);
    a malformed / non-human id is dropped; a well-formed human ENSG is kept — no name
    re-gating and no STPath-RNA-panel membership check at load."""
    n = 2
    valid_a = "ENSG00000081237"  # PTPRC
    valid_b = "ENSG00000177575"  # CD163
    adata = ad.AnnData(
        X=np.zeros((n, 1), dtype=np.float32),
        obs=pd.DataFrame(index=[f"BC_{i}" for i in range(n)]),
        var=pd.DataFrame(index=["g0"]),
    )
    adata.obsm["protein"] = np.array(
        [[1.0, 99.0, 88.0, 77.0, 2.0, 66.0],
         [3.0, 99.0, 88.0, 77.0, 4.0, 66.0]],
        dtype=np.float32,
    )
    adata.uns["protein_names"] = [
        "CD45",
        "Mouse_IgG1",    # control → empty id at bake time
        "NG_control",    # control → empty id at bake time
        "CD3",
        "CD163",
        "nan_sentinel",
    ]
    adata.uns["protein_ids"] = [
        valid_a,
        "",                     # control: empty id drops it (not its name)
        "",                     # control: empty id drops it
        "ENSMUSG00000000001",   # mouse: not a well-formed human ENSG → dropped
        valid_b,
        "nan",                  # sentinel → dropped
    ]
    h5ad = tmp_path / "sample.h5ad"
    adata.write_h5ad(h5ad)

    assert build_protein_vocab([h5ad]) == [valid_a, valid_b]
    vocab = [valid_a, valid_b, "ENSG00000000000"]
    counts = slice_protein(adata, vocab)
    present = protein_presence_mask(adata, vocab)

    np.testing.assert_array_equal(counts[:, 0], adata.obsm["protein"][:, 0])
    np.testing.assert_array_equal(counts[:, 1], adata.obsm["protein"][:, 4])
    np.testing.assert_array_equal(counts[:, 2], np.zeros(n, dtype=np.float32))
    np.testing.assert_array_equal(present, np.array([True, True, False]))


def test_protein_identity_decoupled_from_rna_panel_and_names(tmp_path):
    """Identity is the baked uns['protein_ids'], decoupled from STPath's RNA panel.

    EncP/DecP train from scratch, so any well-formed human ENSG is a valid target —
    including one the RNA vocabulary drops (F5). A control is dropped by its EMPTY
    baked id, not by re-reading its name; a valid non-empty id is trusted even when
    the name looks control-ish (F7).
    """
    out_of_panel = "ENSG99999999999"  # well-formed human ENSG, NOT in STPath's RNA set
    in_panel = "ENSG00000177575"      # CD163, in STPath's set
    adata = ad.AnnData(
        X=np.zeros((2, 1), dtype=np.float32),
        obs=pd.DataFrame(index=["BC0", "BC1"]),
        var=pd.DataFrame(index=["g0"]),
    )
    adata.obsm["protein"] = np.arange(8, dtype=np.float32).reshape(2, 4)
    # col0 out-of-panel target (ADMITTED); col1 control name + EMPTY id (dropped at
    # the id layer); col2 control-ish name + VALID id (id wins, KEPT); col3 in-panel.
    adata.uns["protein_names"] = ["NETO2", "Mouse_IgG1", "IgG_clone_CD163", "CD163"]
    adata.uns["protein_ids"] = [out_of_panel, "", in_panel, in_panel]
    h5ad = tmp_path / "decoupled.h5ad"
    adata.write_h5ad(h5ad)

    vocab = build_protein_vocab([h5ad])
    assert out_of_panel in vocab          # F5: not gated by STPath's RNA panel
    assert in_panel in vocab
    assert vocab.count(in_panel) == 1     # col2 (id wins) + col3 collapse onto one id
    assert "" not in vocab                # empty-id control dropped at the id layer
    assert len(vocab) == 2


# --- encoder mask channel ----------------------------------------------------


def test_encp_invariant_to_masked_column_values():
    torch.manual_seed(0)
    enc = EncP(D=32, n_protein=8)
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


def test_encp_input_width_is_doubled():
    enc = EncP(D=16, n_protein=10)
    first = enc.backbone[0]
    assert first.in_features == 20  # 2 * n_protein (values ‖ mask)
