"""Tests for ``scripts/_synth_data.py`` (the synthetic benchmark dataset builder).

``_synth_data`` is an importable module (not a CLI), so it is imported directly
after putting ``scripts/`` on the path — mirroring ``benchmark_pipeline.py``'s
``import _synth_data``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _synth_data  # noqa: E402

from triomics.data.protein import build_protein_vocab  # noqa: E402

# Big enough that the symbol->ENSG map's heavy non-injectivity (≈3.6 symbols per
# ENSG) makes a collision near-certain across seeds — so the pre-fix panel is
# reliably narrower than n.
_N_PROTEINS = 200


def test_pick_proteins_panel_carries_n_distinct_target_ensg():
    """``pick_proteins(n)`` must yield a panel of exactly ``n`` DISTINCT ENSGs.

    Proteins are unified on the target gene's Ensembl id (``uns['protein_ids']``),
    so the protein vocab — and the trained ``DecP``/``EncP`` width — is the number
    of *distinct* ids in the panel. Sampling ``n`` distinct antibody *symbols* does
    not guarantee that, because two symbols can share one ENSG.
    """
    rng = np.random.default_rng(0)
    names, ids = _synth_data.pick_proteins(_N_PROTEINS, rng)

    assert len(names) == _N_PROTEINS
    assert len(ids) == _N_PROTEINS
    # The invariant that actually governs vocab / decoder width:
    assert len(set(ids)) == _N_PROTEINS, (
        f"panel carries only {len(set(ids))} distinct target ENSGs for "
        f"n_proteins={_N_PROTEINS} — vocab would be narrower than reported"
    )
    # Names align 1:1 with ids and stay distinct labels.
    assert len(set(names)) == _N_PROTEINS


def test_synthesize_protein_vocab_width_equals_reported_n(tmp_path: Path):
    """End-to-end: the built ``protein_vocab`` width equals the manifest ``n_proteins``.

    Rebuild the union vocab exactly as the stats step does and check it matches the
    reported panel width. Pre-fix the vocab is narrower, so width-sensitive
    benchmark assertions (and the trained ``DecP``/``EncP`` dims) silently disagree
    with the reported ``n_proteins``.
    """
    manifest = _synth_data.synthesize(
        tmp_path,
        n_samples=2,
        n_spots=4,
        n_genes=10,
        n_proteins=_N_PROTEINS,
        rna_density=0.5,
        seed=0,
        embeddings_mode="synthetic",
        base_config_path=_REPO_ROOT / "configs" / "human.yaml",
        epochs=1,
        batch_size=2,
        num_workers=0,
        device="cpu",
    )

    assert manifest["n_proteins"] == _N_PROTEINS

    train_paths = [
        tmp_path / "h5ad" / "train" / f"{lib}.h5ad"
        for lib in manifest["train_library_ids"]
    ]
    vocab = build_protein_vocab(h5ad_paths=train_paths)
    assert len(vocab) == _N_PROTEINS, (
        f"protein_vocab has {len(vocab)} ids but the panel reported "
        f"{_N_PROTEINS} proteins — decoder width would not match"
    )
