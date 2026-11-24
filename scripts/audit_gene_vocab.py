"""Audit how each sample's genes resolve into the human ENSEMBL vocab.

Reads every ``*.h5ad`` under ``data.train_folder`` (and ``data.test_folder`` if
set), resolves each sample's genes to human ``ENSG`` ids via
``triomics.data.rna._sample_ensembl_columns`` — the exact two-level,
``gene_ids``-first resolver ``build_gene_vocab`` uses for the stats build (the
authoritative ``var['gene_ids']`` first, the symbol map as fallback) — and
reports per sample:

  - organism stamp (``uns['organism']`` or "—" when absent → treated as human),
  - genes total / resolved to ENSG / dropped (non-human or unmapped),
  - coverage of the train-derived union vocabulary,

plus the union size and a few example dropped symbols. Use it to sanity-check the
mapping before committing to a stats build.

Usage:
    pyenv exec python scripts/audit_gene_vocab.py --config configs/triomics_v1.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import anndata as ad

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from triomics.data.gene_ids import (  # noqa: E402
    DEFAULT_SYMBOL2ENSEMBL_PATH,
    get_stpath_ensembl_set,
    load_symbol2ensembl,
)
from triomics.data.rna import _sample_ensembl_columns  # noqa: E402
from triomics.train import load_config  # noqa: E402


def resolve_sample(
    adata: ad.AnnData,
    mapping: dict[str, str],
    ensembl_set: frozenset[str],
) -> tuple[set[str], list[str], list[tuple[str, str, str]]]:
    """Resolve a sample's genes exactly as ``build_gene_vocab`` does.

    Returns ``(resolved_ensg, dropped_symbols, mismatches)`` using the two-level,
    ``gene_ids``-first resolver, so the audit's coverage/drop counts match the
    real stats build rather than a symbol-only approximation.
    """
    diag: dict = {}
    col_map = _sample_ensembl_columns(adata, mapping, ensembl_set=ensembl_set, diagnostics=diag)
    return set(col_map), diag["dropped"], diag["mismatches"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    p.add_argument(
        "--symbol2ensembl",
        type=Path,
        default=None,
        help=f"Override path to symbol2ensembl.json (default: {DEFAULT_SYMBOL2ENSEMBL_PATH}).",
    )
    p.add_argument(
        "--n-examples", type=int, default=8, help="How many dropped symbols to print per sample."
    )
    return p.parse_args()


def _h5ad_paths(folder: Path | None) -> list[Path]:
    if folder is None or not folder.exists():
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix == ".h5ad")


def _organism(adata: ad.AnnData) -> str:
    org = adata.uns.get("organism")
    return str(org) if org not in (None, "") else "—"


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    mapping_path = args.symbol2ensembl or DEFAULT_SYMBOL2ENSEMBL_PATH
    mapping = load_symbol2ensembl(mapping_path)
    ensembl_set = get_stpath_ensembl_set(mapping_path)
    print(f"symbol2ensembl: {mapping_path}  ({len(mapping)} keys)")

    train_paths = _h5ad_paths(Path(data_cfg["train_folder"]))
    test_paths = _h5ad_paths(Path(data_cfg["test_folder"])) if data_cfg.get("test_folder") else []

    per_sample: dict[str, set[str]] = {}
    union_order: list[str] = []
    union_seen: set[str] = set()

    def _scan(paths: list[Path], role: str) -> None:
        for path in paths:
            adata = ad.read_h5ad(path, backed="r")
            n_genes = len(adata.var_names)
            resolved, dropped, mismatches = resolve_sample(adata, mapping, ensembl_set)
            per_sample[path.stem] = resolved
            if role == "train":
                for ensg in resolved:
                    if ensg not in union_seen:
                        union_seen.add(ensg)
                        union_order.append(ensg)
            ex = ", ".join(dropped[: args.n_examples])
            print(
                f"[{role}] {path.stem}: organism={_organism(adata)}  "
                f"genes={n_genes}  resolved={len(resolved)}  dropped={len(dropped)}"
                + (f"  mismatches={len(mismatches)}" if mismatches else "")
                + (f"  e.g. dropped: {ex}" if dropped else "")
            )

    _scan(train_paths, "train")
    _scan(test_paths, "test")

    union = set(union_order)
    print(f"\nTrain-derived union vocabulary: {len(union)} human ENSG ids")
    print("Coverage of the union per sample:")
    for stem, resolved in per_sample.items():
        covered = len(resolved & union)
        pct = 100.0 * covered / max(len(union), 1)
        only = len(resolved - union)
        print(
            f"  {stem}: covers {covered}/{len(union)} ({pct:.1f}%)"
            + (f"  [+{only} genes not in train union]" if only else "")
        )


if __name__ == "__main__":
    main()
