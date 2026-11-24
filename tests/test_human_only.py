"""The data layer must reject non-human samples at discovery."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from triomics.data.dataset import discover_sample_specs


def _write_min_sample(folder: Path, name: str, organism: str | None) -> None:
    """Write a tiny rna+protein h5ad (no image) with an optional organism stamp."""
    folder.mkdir(parents=True, exist_ok=True)
    n = 3
    X = np.arange(n * 2, dtype=np.float32).reshape(n, 2)
    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame(index=[f"BC_{i}" for i in range(n)]),
        var=pd.DataFrame(index=["VAV3", "NFATC4"]),
    )
    adata.obsm["protein"] = np.ones((n, 2), dtype=np.float32)
    adata.uns["protein_names"] = ["P1", "P2"]
    if organism is not None:
        adata.uns["organism"] = organism
    adata.write_h5ad(folder / f"{name}.h5ad")


def test_mouse_sample_rejected_at_discovery(tmp_path: Path):
    h5ad_root = tmp_path / "h5ad"
    cache_root = tmp_path / "cache"
    _write_min_sample(h5ad_root, "mouse_one", organism="mouse")
    with pytest.raises(ValueError, match="not human"):
        discover_sample_specs(h5ad_root, cache_root, role="test")


@pytest.mark.parametrize("organism", ["human", "Homo sapiens", "", None])
def test_human_or_unspecified_sample_passes(tmp_path: Path, organism):
    h5ad_root = tmp_path / "h5ad"
    cache_root = tmp_path / "cache"
    _write_min_sample(h5ad_root, "sample", organism=organism)
    specs = discover_sample_specs(h5ad_root, cache_root, role="test")
    assert "sample" in specs
