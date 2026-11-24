"""Build the antibody-symbol → UniProt accession map used by the protein vocab.

This is the *one* networked step in the protein pipeline (everything downstream
reads the cached JSON, mirroring how the RNA path ships a static
``symbol2ensembl.json``). It walks every ``uns['protein_names']`` under
``data.train_folder`` (and ``data.test_folder`` if set), cleans each antibody
label, drops controls (``IgG`` / ``NG_``), and resolves the remaining symbols to
human UniProt accessions via the UniProt REST API (``organism_id:9606``). The
result is written to ``model_weights/protein/symbol2uniprot.json`` (sorted keys
for deterministic diffs), and a per-sample audit is printed.

Resolution logic is ported from ``prot_to_uniprot`` in ``Data_Process.ipynb``.

Usage:
    pyenv exec python scripts/build_protein_uniprot_map.py --config configs/triomics_v1.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anndata as ad
import requests

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from triomics.data.protein_ids import (  # noqa: E402
    DEFAULT_SYMBOL2UNIPROT_PATH,
    _CONTROL_RE,
    clean_protein_name,
)
from triomics.train import load_config  # noqa: E402

_UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/search"
_SPECIES_ID = {"human": 9606, "mouse": 10090, "rat": 10116}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    p.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_SYMBOL2UNIPROT_PATH,
        help=f"Output JSON path (default: {DEFAULT_SYMBOL2UNIPROT_PATH}).",
    )
    p.add_argument("--species", choices=tuple(_SPECIES_ID), default="human")
    p.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of concurrent UniProt requests (default: 8).",
    )
    return p.parse_args()


def _h5ad_paths(folder: Path | None) -> list[Path]:
    if folder is None or not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix == ".h5ad")


def query_uniprot_loose(gene: str, species: str = "human") -> str | None:
    """Return the top human UniProt accession for ``gene``, or None.

    Ported from ``Data_Process.ipynb`` (``query_uniprot_loose``).
    """
    query = f"(gene:{gene} OR gene_exact:{gene}) AND organism_id:{_SPECIES_ID[species]}"
    r = requests.get(
        _UNIPROT_URL,
        params={"query": query, "fields": "accession", "format": "json", "size": 3},
        timeout=30,
    )
    r.raise_for_status()
    results = r.json().get("results", [])
    if results:
        return str(results[0]["primaryAccession"])
    return None


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data_cfg = cfg["data"]

    paths = _h5ad_paths(Path(data_cfg["train_folder"]))
    if data_cfg.get("test_folder"):
        paths += _h5ad_paths(Path(data_cfg["test_folder"]))

    symbols: dict[str, None] = {}  # ordered set of cleaned, non-control symbols
    for path in paths:
        a = ad.read_h5ad(path, backed="r")
        names = [str(x) for x in a.uns.get("protein_names", [])]
        controls = [n for n in names if _CONTROL_RE.search(n)]
        cleaned = [clean_protein_name(n) for n in names if not _CONTROL_RE.search(n)]
        for s in cleaned:
            symbols.setdefault(s, None)
        print(
            f"{path.stem}: antibodies={len(names)}  controls_dropped={len(controls)}  "
            f"unique_symbols={len(set(cleaned))}"
        )

    print(
        f"\nResolving {len(symbols)} unique symbols against UniProt "
        f"({args.species}, {args.workers} workers)…"
    )
    mapping: dict[str, str] = {}
    unmapped: list[str] = []
    symbol_list = list(symbols)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(lambda s: query_uniprot_loose(s, args.species), symbol_list)
        for s, acc in zip(symbol_list, results):
            if acc is None:
                unmapped.append(s)
            else:
                mapping[s] = acc
                print(f"  {s} → {acc}")
    if unmapped:
        print(f"\nUNMAPPED (dropped from vocab): {unmapped}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(dict(sorted(mapping.items())), fh, indent=2)
        fh.write("\n")
    print(f"\nWrote {len(mapping)} mappings → {args.out}")


if __name__ == "__main__":
    main()
