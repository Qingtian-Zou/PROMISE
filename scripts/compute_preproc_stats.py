"""Compute preprocessing stats on the train split, including the RNA gene vocab.

Discovers the training samples (every ``.h5ad`` under ``data.train_folder``) and
reads ``data.val_frac``, ``data.embeddings_cache_root``, ``data.stats_path``,
``data.rna_hvg_n``, ``data.modality_overrides``, ``stpath.weights_dir`` and
``train.seed`` from the YAML config so the stats file and the trainer agree on
which samples are "train", which seed governs the per-sample val split, and
which RNA genes Dec_R will reconstruct.

Each sample's modalities are auto-detected (see ``discover_train_test_specs``).
Train samples always have rna + protein; a sample whose joint embedding cache is
missing simply contributes to the protein and RNA stats but not the joint stats.

Usage:
    pyenv exec python scripts/compute_preproc_stats.py --config configs/triomics_v1.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from triomics.data import (  # noqa: E402
    MODALITY_JOINT,
    PreprocStats,
    compute_stats,
    discover_train_test_specs,
)
from triomics.data.protein import build_protein_vocab  # noqa: E402
from triomics.data.rna import build_gene_vocab  # noqa: E402
from triomics.train import load_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    return p.parse_args()


def _resolve_symbol2ensembl_path(stpath_cfg: dict) -> Path | None:
    """Resolve the symbol2ensembl.json path to persist in stats.npz.

    Returns ``None`` when no ``stpath.weights_dir`` is configured, so the load side
    (``preprocess.py`` → ``get_symbol2ensembl``/``get_stpath_ensembl_set``) falls back to
    the absolute, ``__file__``-derived ``DEFAULT_SYMBOL2ENSEMBL_PATH`` — cwd- and
    relocation-independent. An explicit ``weights_dir`` is resolved to an absolute path
    before persisting, never a cwd-relative one.
    """
    weights_dir = stpath_cfg.get("weights_dir")
    if weights_dir is None:
        return None
    return Path(weights_dir).resolve() / "symbol2ensembl.json"


def _summarize(stats: PreprocStats) -> None:
    print(f"train_library_ids: {stats.train_library_ids}")
    print(f"seed={stats.seed}  val_frac={stats.val_frac}")
    print(f"n_joint={stats.n_joint}  n_protein={stats.n_protein}  n_genes={stats.n_genes}")
    print(f"sample_id_to_int: {stats.sample_id_to_int}")
    print(
        f"joint_mu:   min={stats.joint_mu.min():.4f}  "
        f"max={stats.joint_mu.max():.4f}  "
        f"mean={stats.joint_mu.mean():.4f}"
    )
    print(
        f"joint_sigma:min={stats.joint_sigma.min():.4f}  "
        f"max={stats.joint_sigma.max():.4f}  "
        f"mean={stats.joint_sigma.mean():.4f}"
    )
    print(
        f"prot_mu (log1p):    min={stats.prot_mu.min():.4f}  "
        f"max={stats.prot_mu.max():.4f}"
    )
    print(
        f"prot_sigma (log1p): min={stats.prot_sigma.min():.4f}  "
        f"max={stats.prot_sigma.max():.4f}"
    )
    print(
        f"rna_mu (log1p):    min={stats.rna_mu.min():.4f}  "
        f"max={stats.rna_mu.max():.4f}"
    )
    print(
        f"rna_sigma (log1p): min={stats.rna_sigma.min():.4f}  "
        f"max={stats.rna_sigma.max():.4f}"
    )
    print(f"gene_vocab[:5]: {stats.gene_vocab[:5]}  …  [-5:]: {stats.gene_vocab[-5:]}")
    print(f"protein_vocab ({len(stats.protein_vocab)}): {stats.protein_vocab[:8]} …")


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    stpath_cfg = cfg.get("stpath", {}) or {}

    cache_root = Path(data_cfg["embeddings_cache_root"])
    train_folder = Path(data_cfg["train_folder"])
    test_folder = Path(data_cfg["test_folder"]) if data_cfg.get("test_folder") else None
    modality_overrides = data_cfg.get("modality_overrides") or {}
    val_frac = float(data_cfg["val_frac"])
    seed = int(train_cfg["seed"])
    out = Path(data_cfg["stats_path"])
    rna_hvg_n = data_cfg.get("rna_hvg_n", 2000)
    if rna_hvg_n is not None:
        rna_hvg_n = int(rna_hvg_n)
    symbol2ensembl = _resolve_symbol2ensembl_path(stpath_cfg)

    train_specs, test_specs = discover_train_test_specs(
        train_folder, test_folder, cache_root, modality_overrides
    )
    train_lib_ids = [s.library_id for s in train_specs]
    test_lib_ids = [s.library_id for s in test_specs]

    print(f"Computing stats over {len(train_specs)} train sample(s):")
    for s in train_specs:
        has_j = MODALITY_JOINT in s.modalities
        print(
            f"  - {s.library_id}  ({s.h5ad_path} + {s.joint_cache_path})  "
            f"modalities={sorted(s.modalities)}  has_joint={has_j}"
        )
    if test_specs:
        print(
            "Held out (dim-checked only): "
            + ", ".join(f"{s.library_id} {sorted(s.modalities)}" for s in test_specs)
        )
    print(f"seed={seed}  val_frac={val_frac}  rna_hvg_n={rna_hvg_n}")

    train_h5ads = [s.h5ad_path for s in train_specs]

    print("Building RNA gene vocabulary (union of human ENSG ids ∩ HVG)…")
    gene_vocab = build_gene_vocab(
        h5ad_paths=train_h5ads,
        symbol2ensembl_path=symbol2ensembl,
        n_hvg=rna_hvg_n,
    )
    print(f"  → {len(gene_vocab)} genes")

    print("Building protein vocabulary (union of Ensembl ids from uns['protein_ids'])…")
    protein_vocab = build_protein_vocab(h5ad_paths=train_h5ads)
    print(f"  → {len(protein_vocab)} proteins")

    stats = compute_stats(
        train_specs,
        gene_vocab=gene_vocab,
        protein_vocab=protein_vocab,
        seed=seed,
        val_frac=val_frac,
        test_specs=test_specs,
        sample_order=train_lib_ids + test_lib_ids,
        symbol2ensembl_path=symbol2ensembl,
    )
    stats.save(out)
    print(f"\nSaved → {out}")
    print()
    _summarize(stats)


if __name__ == "__main__":
    main()
