"""Guard: tutorial.ipynb must not reference API deleted by the Ensembl migration.

Commit c40a032 ("revert UniProt mapping") removed the symbol->UniProt protein
pipeline: the module ``triomics.data.protein_ids``, the script
``scripts/build_protein_uniprot_map.py``, the ``symbol2uniprot`` map, and the
``symbol2uniprot_path`` argument to ``build_protein_vocab``. Proteins are now
unified on the per-antibody Ensembl id in ``uns['protein_ids']``. The tutorial
must track that contract — a stale reference makes the documented end-to-end run
crash on import.
"""

from __future__ import annotations

import json
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TUTORIAL = _REPO_ROOT / "tutorial.ipynb"

# Tokens that only existed in the deleted UniProt-based protein pipeline.
_FORBIDDEN = [
    "triomics.data.protein_ids",   # deleted module
    "build_protein_uniprot_map",   # deleted script
    "symbol2uniprot",              # deleted map (covers *_path / DEFAULT_* / file)
    "clean_protein_name",          # helper from the deleted module
    "UNIPROT_MAP_PATH",            # notebook-local handle for the deleted map
]


def _as_text(value) -> str:
    return "".join(value) if isinstance(value, list) else str(value)


def _notebook_text() -> str:
    """All human-visible text: cell sources AND saved outputs (stale outputs from
    the old UniProt run would otherwise keep the deleted API in the file)."""
    nb = json.loads(_TUTORIAL.read_text())
    parts: list[str] = []
    for cell in nb["cells"]:
        parts.append(_as_text(cell.get("source", [])))
        for out in cell.get("outputs", []):
            parts.append(_as_text(out.get("text", "")))
            parts.extend(_as_text(v) for v in out.get("data", {}).values())
            parts.append(_as_text(out.get("evalue", "")))
    return "\n".join(parts)


def test_tutorial_has_no_deleted_uniprot_api():
    assert _TUTORIAL.exists(), f"tutorial not found at {_TUTORIAL}"
    text = _notebook_text().lower()  # case-insensitive: also catches DEFAULT_SYMBOL2UNIPROT_PATH
    hits = sorted({tok for tok in _FORBIDDEN if tok.lower() in text})
    assert not hits, (
        f"tutorial.ipynb still references deleted UniProt-era API: {hits}. "
        "Proteins are unified on uns['protein_ids'] (Ensembl ids) — see "
        "triomics/data/protein.py and tools/features_to_ensembl.py."
    )
