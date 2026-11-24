"""Human gene identity: anchor each sample gene to STPath's ENSEMBL (``ENSG``) set.

The RNA gene vocabulary the model reconstructs is keyed by **human ENSEMBL gene
IDs**, not raw symbols, and is anchored to the gene space STPath knows — the set
of ENSEMBL ids that appear in ``symbol2ensembl.json`` (its values plus any
ENSG-typed keys). The h5ad now carries an authoritative ENSEMBL id per feature in
``adata.var['gene_ids']``, so the loader resolves each gene in two levels:

  1. ``canonicalize_gene_id`` — keep the authoritative ``gene_ids`` value (version
     stripped) iff it is a human ``ENSG`` present in STPath's id set;
  2. ``canonicalize_gene`` — otherwise fall back to looking the **symbol** up in
     ``symbol2ensembl.json`` (which only ever yields an in-set id).

Mouse (``ENSMUSG``), pig (``ENSSSC``), out-of-vocab, and unmapped genes resolve to
``None`` and are dropped — so the vocabulary stays human-only and ⊆ STPath's set,
and alias / ``GRCh38__``-prefixed / version-suffixed forms that share one ENSG
collapse onto a single vocab entry.

The mapping file is part of the repo (``model_weights/stpath``) and is read by
both the stats step (which builds the vocab) and the train/infer steps (which
must scatter each sample's counts into that same vocab), so the loader and the
derived id set are cached per path.
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path

# triomics/data/gene_ids.py -> repo root is parents[2].
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SYMBOL2ENSEMBL_PATH = _REPO_ROOT / "model_weights" / "stpath" / "symbol2ensembl.json"

_HUMAN_ENSEMBL_PREFIX = "ENSG"
# A human ENSEMBL gene id with a release-version suffix (``ENSG00000163873.12``).
# The map keys one fixed version per ENSG, so a different release misses an exact
# lookup; we strip ``.N`` to the bare id (itself the canonical human ENSG) to
# recover it.
_VERSIONED_ENSG_RE = re.compile(r"^(ENSG\d+)\.\d+$")


def load_symbol2ensembl(path: Path | str) -> dict[str, str]:
    """Read the ``symbol → ENSEMBL`` JSON map (uncached)."""
    with open(path) as fh:
        return json.load(fh)


@lru_cache(maxsize=4)
def _cached_symbol2ensembl(path_str: str) -> dict[str, str]:
    return load_symbol2ensembl(path_str)


def get_symbol2ensembl(path: Path | str | None = None) -> dict[str, str]:
    """Return the cached ``symbol → ENSEMBL`` map for ``path`` (default repo file)."""
    p = Path(path) if path is not None else DEFAULT_SYMBOL2ENSEMBL_PATH
    return _cached_symbol2ensembl(str(p))


def _bare_ensembl(ens: str) -> str:
    """Strip a release-version suffix (``ENSG…​.N`` → ``ENSG…``); pass others through."""
    m = _VERSIONED_ENSG_RE.match(ens)
    return m.group(1) if m else ens


def _is_missing_id(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    text = str(value).strip()
    return text == "" or text.lower() in {"na", "nan", "none", "null"}


def ensembl_set_from_mapping(mapping: dict[str, str]) -> frozenset[str]:
    """Return STPath-known human ENSG ids implied by a symbol→ENSEMBL map."""
    out: set[str] = set()
    for k, v in mapping.items():
        for e in (str(k), str(v)):
            e = _bare_ensembl(e.strip())
            if e.startswith(_HUMAN_ENSEMBL_PREFIX):
                out.add(e)
    return frozenset(out)


@lru_cache(maxsize=4)
def _cached_stpath_ensembl_set(path_str: str) -> frozenset[str]:
    mapping = load_symbol2ensembl(path_str)
    return ensembl_set_from_mapping(mapping)


def get_stpath_ensembl_set(path: Path | str | None = None) -> frozenset[str]:
    """Return the cached set of human ``ENSG`` ids STPath knows (default repo file)."""
    p = Path(path) if path is not None else DEFAULT_SYMBOL2ENSEMBL_PATH
    return _cached_stpath_ensembl_set(str(p))


def canonicalize_gene_id(gene_id: str | None, ensembl_set: frozenset[str]) -> str | None:
    """Canonicalize an authoritative ENSEMBL ``gene_ids`` value to a vocab id.

    Strip a release-version suffix and keep the id only when it is a human ``ENSG``
    present in STPath's ``ensembl_set`` (``get_stpath_ensembl_set``). Empty ids,
    mouse ``ENSMUSG`` / pig ``ENSSSC``, and human ids STPath wasn't trained with
    all yield ``None`` — the caller then falls back to symbol resolution.
    """
    if _is_missing_id(gene_id):
        return None
    g = _bare_ensembl(str(gene_id).strip())
    return g if (g.startswith(_HUMAN_ENSEMBL_PREFIX) and g in ensembl_set) else None


# --- Protein identity --------------------------------------------------------
# Control / non-target antibodies (isotype controls, IgG/Fc fragments, negative
# controls, TCR complexes) have no single steady-state transcript target. They are
# identified by NAME — this is the one authoritative control predicate, applied at
# bake time (tools/features_to_ensembl.py) to give them an empty id. Downstream
# layers trust the id, not the name.
_CONTROL_RE = re.compile(r"(?:^|[\W_])(?:iso(?:type)?|igg|ng|tcr)(?:[\W_\d]|$)", re.IGNORECASE)

# A well-formed human ENSG with no version suffix (``ENSG`` + digits).
_BARE_HUMAN_ENSG_RE = re.compile(r"^ENSG\d+$")


def _is_control_protein_name(name: object) -> bool:
    """True if an antibody label denotes a control / non-target reagent."""
    return bool(_CONTROL_RE.search(str(name).strip()))


def canonicalize_protein_id(gene_id: str | None) -> str | None:
    r"""Canonicalize an antibody-target Ensembl id, decoupled from STPath's RNA panel.

    Unlike :func:`canonicalize_gene_id` (which requires membership in STPath's RNA
    gene set), the protein head trains from scratch and accepts **any** well-formed
    human ``ENSG`` — including a real target STPath's RNA vocabulary never saw. Strip
    a release-version suffix and keep the id iff it matches ``^ENSG\d+``. Empty /
    sentinel ids and non-human ids (mouse ``ENSMUSG``, pig ``ENSSSC``) yield ``None``.
    """
    if _is_missing_id(gene_id):
        return None
    g = _bare_ensembl(str(gene_id).strip())
    return g if _BARE_HUMAN_ENSG_RE.match(g) else None


def canonicalize_gene(
    symbol: str,
    mapping: dict[str, str] | None = None,
    *,
    ensembl_set: frozenset[str] | None = None,
) -> str | None:
    """Resolve a gene symbol to its human ``ENSG`` id, or ``None`` if not human.

    ``mapping`` defaults to the cached repo ``symbol2ensembl.json``. Returns the
    ENSEMBL id only when it starts with ``ENSG`` (human); mouse ``ENSMUSG``, pig
    ``ENSSSC``, and symbols that survive normalization but stay unmapped yield
    ``None``.

    Resolution cascade (so alias / versioned / R-mangled forms collapse onto one
    vocab entry rather than being silently dropped):
      1. exact ``mapping.get(symbol)``;
      2. a versioned human ENSG (``ENSG…​.N``) that missed → strip ``.N`` to the
         bare ENSG (the canonical human id) and use that, even across releases;
      3. an R-mangled dotted symbol (``MIR1302.2HG``) that missed → retry with
         ``.`` → ``-`` (``MIR1302-2HG``), how the symbol is keyed.
    """
    if mapping is None:
        mapping = get_symbol2ensembl()
    if ensembl_set is None:
        ensembl_set = ensembl_set_from_mapping(mapping)
    s = str(symbol)
    ens = mapping.get(s)
    if ens is None:
        m = _VERSIONED_ENSG_RE.match(s)
        if m:
            # Bare ENSG is itself the canonical human id; fall back to it even if
            # this exact release isn't a map key.
            bare = m.group(1)
            ens = mapping.get(bare, bare)
        elif "." in s:
            ens = mapping.get(s.replace(".", "-"))
    if ens is None:
        return None
    ens = _bare_ensembl(str(ens).strip())
    return ens if (ens.startswith(_HUMAN_ENSEMBL_PREFIX) and ens in ensembl_set) else None
