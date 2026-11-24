"""Guard: the gene-vocab audit resolves genes the same way the stats build does.

The audit previously called ``canonicalize_gene`` on ``var_names`` only (symbol
map), while ``build_gene_vocab`` is ``gene_ids``-first. For a gene whose symbol
is unmapped but whose authoritative ``gene_ids`` value is in STPath's set, the
symbol-only path under-reports coverage and over-reports drops. This test locks
the audit onto the real two-level resolver.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parent.parent

from triomics.data.gene_ids import (  # noqa: E402
    canonicalize_gene,
    get_stpath_ensembl_set,
    get_symbol2ensembl,
)


def _load_audit_module():
    name = "audit_gene_vocab"
    if name in sys.modules:
        return sys.modules[name]
    path = _REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        try:
            sys.path.remove(str(path.parent))
        except ValueError:
            pass
    return mod


def test_audit_resolves_gene_id_first_like_the_stats_build():
    """A gene with an unmapped symbol but in-set gene_id must count as resolved.

    Non-vacuous: a symbol-only resolver (the old audit) drops this gene, so the
    assertion below would fail under the bug it guards against.
    """
    audit = _load_audit_module()
    mapping = get_symbol2ensembl()
    ensembl_set = get_stpath_ensembl_set()

    e_in_set = canonicalize_gene("VAV3", mapping)  # a known in-set human ENSG
    assert e_in_set in ensembl_set
    bad_symbol = "NOT_A_GENE_XYZ"
    assert canonicalize_gene(bad_symbol, mapping) is None  # symbol map misses it

    var = pd.DataFrame({"gene_ids": [e_in_set]}, index=[bad_symbol])
    adata = ad.AnnData(
        X=np.zeros((1, 1), dtype=np.float32),
        obs=pd.DataFrame(index=["BC0"]),
        var=var,
    )

    resolved, dropped, mismatches = audit.resolve_sample(adata, mapping, ensembl_set)

    assert e_in_set in resolved  # recovered via gene_ids, not dropped
    assert dropped == []
    assert mismatches == []
