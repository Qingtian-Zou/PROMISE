"""Protein identity: antibody name → UniProt accession via a cached JSON map.

The protein vocabulary the model reconstructs is keyed by **UniProt accessions**
(e.g. ``P08575``), not raw antibody labels — mirroring how the RNA vocabulary is
keyed by human ENSEMBL ids rather than gene symbols. This module is the single
resolver from a sample's antibody name (as stored in ``adata.uns['protein_names']``)
to that accession:

  1. control antibodies (``IgG`` / ``NG_`` isotype/negative controls) resolve to
     ``None`` and are dropped;
  2. the name is cleaned of its trailing ``-N`` / ``_N`` antibody-clone suffix
     (``CD163-1`` → ``CD163``, ``PTPRC-1`` / ``PTPRC-2`` → ``PTPRC``);
  3. the cleaned symbol is looked up in ``symbol2uniprot.json``; an unmapped
     symbol resolves to ``None`` and is dropped (strict, human-only).

Unlike genes — where the organism is visible in the id prefix (``ENSG`` vs
``ENSMUSG``) — a UniProt accession carries no organism tag, so the human-only
constraint is enforced at **map-build time** (``scripts/build_protein_uniprot_map.py``
queries ``organism_id:9606``), not here. The mapping file ships in the repo
(``model_weights/protein``) and is read by the stats step (which builds the vocab)
and the train/infer steps (which scatter each sample's columns into that vocab),
so the loader is cached per path.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

# triomics/data/protein_ids.py -> repo root is parents[2].
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SYMBOL2UNIPROT_PATH = _REPO_ROOT / "model_weights" / "protein" / "symbol2uniprot.json"

# Isotype / negative-control filter, applied to the *raw* antibody name before
# cleaning. Derived from the notebook's ``str.contains("IgG|NG_")`` but tightened
# to reduce false positives: ``IgG`` stays a substring match (real target
# antibodies are never named with it, while controls vary: ``IgG1`` / ``Rat
# IgG2b``), whereas ``NG_`` is anchored to the start so it can't swallow a real
# antibody that merely contains those three characters mid-name.
_CONTROL_RE = re.compile(r"IgG|^NG_")
# Strips a trailing antibody-clone suffix (``-1`` / ``_2``); mirrors the
# notebook's ``re.sub(r'[-_]\d+$', '', x)``.
_CLONE_SUFFIX_RE = re.compile(r"[-_]\d+$")


def clean_protein_name(name: str) -> str:
    """Strip a trailing ``-N`` / ``_N`` antibody-clone suffix from a name."""
    return _CLONE_SUFFIX_RE.sub("", str(name))


def load_symbol2uniprot(path: Path | str) -> dict[str, str]:
    """Read the ``symbol → UniProt`` JSON map (uncached)."""
    with open(path) as fh:
        return json.load(fh)


@lru_cache(maxsize=4)
def _cached_symbol2uniprot(path_str: str) -> dict[str, str]:
    return load_symbol2uniprot(path_str)


def get_symbol2uniprot(path: Path | str | None = None) -> dict[str, str]:
    """Return the cached ``symbol → UniProt`` map for ``path`` (default repo file)."""
    p = Path(path) if path is not None else DEFAULT_SYMBOL2UNIPROT_PATH
    return _cached_symbol2uniprot(str(p))


def canonicalize_protein(
    name: str, mapping: dict[str, str] | None = None
) -> str | None:
    """Resolve an antibody name to its UniProt accession, or ``None`` if dropped.

    Returns ``None`` for control antibodies (``IgG`` / ``NG_``) and for symbols
    absent from ``mapping``. ``mapping`` defaults to the cached repo
    ``symbol2uniprot.json``.

    The raw name is tried against ``mapping`` **before** the clone-suffix strip,
    so a biological hyphen-number that is itself a valid key (``PD-1``, ``IL-2``,
    ``Tim-3``) is preserved; only when the raw name misses do we fall back to the
    clone-stripped form (``CD8A-1`` → ``CD8A``).
    """
    raw = str(name)
    if _CONTROL_RE.search(raw):
        return None
    if mapping is None:
        mapping = get_symbol2uniprot()
    acc = mapping.get(raw)
    if acc is None:
        acc = mapping.get(clean_protein_name(raw))
    return str(acc) if acc is not None else None
