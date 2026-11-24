"""Synthesize a self-contained tri-omics dataset for benchmarking.

Produces, under a chosen root, the exact on-disk layout the pipeline expects —
raw per-sample ``.h5ad`` (matching ``scripts/convert_to_h5ad.py``'s output),
optional synthetic H&E images, the joint-embedding cache, and a temp
``config.yaml`` with ``data.*`` repointed at the root. **No real patient data,
no network**: gene symbols and antibody names are sampled from the project's own
``symbol2ensembl.json`` so the RNA/protein vocabularies build non-empty (proteins
carry their target gene's Ensembl id in ``uns['protein_ids']``, mirroring the
converters), and the joint cache can be written directly (``synthetic`` mode)
so the gated Gigapath/STPath weights are never needed.

Used by ``scripts/benchmark_pipeline.py``; importable as a module.
"""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import scipy.sparse as sp
import yaml
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parent.parent

# Reuse the project's own resolvers so the synthesized names canonicalize the
# same way the stats step will resolve them (keeps the vocab non-empty + honest).
import sys

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from triomics.data.gene_ids import (  # noqa: E402
    DEFAULT_SYMBOL2ENSEMBL_PATH,
    canonicalize_gene,
    canonicalize_protein_id,
)

# Pixel geometry for the synthetic Visium grid (only matters for `real` mode,
# which tiles the H&E image; downstream training reads the cached embeddings).
_SPOT_PITCH_PX = 100
_SPOT_DIAMETER_FULLRES = 80.0


def pick_gene_symbols(n: int, rng: np.random.Generator) -> list[str]:
    """Sample ``n`` distinct gene symbols that canonicalize to a human ENSG."""
    with open(DEFAULT_SYMBOL2ENSEMBL_PATH) as fh:
        mapping = json.load(fh)
    usable = [s for s, e in mapping.items() if str(e).startswith("ENSG")]
    if len(usable) < n:
        raise ValueError(f"only {len(usable)} mappable gene symbols; need {n}")
    idx = rng.choice(len(usable), size=n, replace=False)
    picked = [usable[i] for i in idx]
    # Defensive: keep only those the real resolver also accepts.
    return [s for s in picked if canonicalize_gene(s, mapping) is not None]


def pick_proteins(n: int, rng: np.random.Generator) -> tuple[list[str], list[str]]:
    """Sample ``n`` distinct antibodies as ``(names, ensembl_ids)``.

    Proteins are unified on the target gene's Ensembl id (``uns['protein_ids']``),
    so reuse the gene map: the antibody name is the gene symbol and its id is the
    matching human ENSG, keeping the synthetic protein vocab non-empty + honest.

    Sample over **distinct target ENSGs**, not over symbols: the map is heavily
    many-to-one (several symbols share one ENSG), so sampling ``n`` distinct
    symbols would yield a union ``protein_vocab`` — and trained ``DecP``/``EncP``
    width — narrower than ``n``. One representative symbol per ENSG guarantees the
    panel carries exactly ``n`` distinct ids (and ``n`` distinct names, since each
    symbol maps to a single ENSG).
    """
    with open(DEFAULT_SYMBOL2ENSEMBL_PATH) as fh:
        mapping = json.load(fh)
    ensg_to_name: dict[str, str] = {}
    for symbol, ens in mapping.items():
        cid = canonicalize_protein_id(str(ens))
        if cid is not None:
            ensg_to_name.setdefault(cid, symbol)
    ensembl_ids = list(ensg_to_name)
    if len(ensembl_ids) < n:
        raise ValueError(f"only {len(ensembl_ids)} distinct target ENSGs; need {n}")
    idx = rng.choice(len(ensembl_ids), size=n, replace=False)
    ids = [ensembl_ids[i] for i in idx]
    names = [ensg_to_name[e] for e in ids]
    return names, ids


def _grid_coords(n_spots: int) -> np.ndarray:
    """Square-ish pixel grid of spot centers, shape (n_spots, 2) as (col, row)."""
    side = int(np.ceil(np.sqrt(n_spots)))
    rows, cols = np.divmod(np.arange(n_spots), side)
    x = (cols + 1) * _SPOT_PITCH_PX  # pixel_col
    y = (rows + 1) * _SPOT_PITCH_PX  # pixel_row
    return np.stack([x, y], axis=1).astype(np.float64)


def _scalefactors() -> dict:
    return {
        "spot_diameter_fullres": _SPOT_DIAMETER_FULLRES,
        "tissue_hires_scalef": 0.1,
        "tissue_lowres_scalef": 0.03,
        "fiducial_diameter_fullres": _SPOT_DIAMETER_FULLRES * 1.5,
    }


def make_sample_h5ad(
    h5ad_path: Path,
    *,
    library_id: str,
    n_spots: int,
    gene_symbols: list[str],
    protein_names: list[str],
    protein_ids: list[str],
    rna_density: float,
    rng: np.random.Generator,
    fullres_image_path: Path | None,
) -> np.ndarray:
    """Write one synthetic sample h5ad; return its barcodes (obs_names)."""
    n_genes = len(gene_symbols)
    n_prot = len(protein_names)

    # Sparse Poisson-ish RNA counts.
    X = sp.random(
        n_spots, n_genes, density=rna_density, format="csr", random_state=rng,
        data_rvs=lambda k: rng.integers(1, 50, size=k),
    ).astype(np.float32)

    protein = rng.integers(0, 60, size=(n_spots, n_prot)).astype(np.float32)
    spatial = _grid_coords(n_spots)
    barcodes = np.array([f"{library_id}_BC{i:06d}-1" for i in range(n_spots)], dtype=object)

    adata = ad.AnnData(X=X)
    adata.obs_names = barcodes.astype(str)
    adata.var_names = list(gene_symbols)
    adata.obsm["protein"] = protein
    adata.obsm["spatial"] = spatial
    adata.obs["in_tissue"] = np.ones(n_spots, dtype=np.int64)
    side = int(np.ceil(np.sqrt(n_spots)))
    adata.obs["array_row"] = (np.arange(n_spots) // side).astype(np.int64)
    adata.obs["array_col"] = (np.arange(n_spots) % side).astype(np.int64)

    # Tiny in-h5ad images keep the file small; the fullres image (for `real`
    # mode tiling) lives on disk and is referenced from the gigapath config.
    images = {
        "hires": (rng.random((32, 32, 3)) * 255).astype(np.uint8),
        "lowres": (rng.random((16, 16, 3)) * 255).astype(np.uint8),
    }
    metadata = {}
    if fullres_image_path is not None:
        _write_fullres_image(fullres_image_path, spatial)
        # Mirror convert_to_h5ad: store path relative to the h5ad's folder.
        metadata["source_image_path"] = str(
            Path(fullres_image_path).resolve().relative_to(
                h5ad_path.parent.resolve(), walk_up=True
            )
        )

    adata.uns["spatial"] = {
        library_id: {
            "images": images,
            "scalefactors": _scalefactors(),
            "metadata": metadata,
        }
    }
    adata.uns["protein_names"] = list(protein_names)
    adata.uns["protein_ids"] = list(protein_ids)
    adata.uns["library_id"] = library_id
    adata.uns["sample_id"] = library_id
    adata.uns["organism"] = "human"

    h5ad_path.parent.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(h5ad_path, compression="gzip")
    return barcodes.astype(str)


def _write_fullres_image(path: Path, spatial: np.ndarray) -> None:
    """Random uint8 RGB TIFF sized to bound every spot + its crop window."""
    pad = int(_SPOT_DIAMETER_FULLRES)
    w = int(spatial[:, 0].max()) + pad
    h = int(spatial[:, 1].max()) + pad
    arr = (np.random.default_rng(0).random((h, w, 3)) * 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def write_synthetic_cache(
    cache_root: Path,
    library_id: str,
    barcodes: np.ndarray,
    spatial: np.ndarray | None,
    *,
    n_joint: int,
    n_gigapath: int,
    rng: np.random.Generator,
) -> None:
    """Write joint.npz (+ matching gigapath_features.h5) directly — skips the FM.

    Mirrors the schema produced by ``scripts/compute_joint_embeddings.py``
    (joint.npz: ``embeddings (n,512) f32`` + ``barcodes (n,) str``) and
    ``save_gigapath_h5`` (``embeddings (n,1536)`` + ``barcodes`` + ``coords``),
    so the dataset/io layer consumes them unchanged.
    """
    out_dir = cache_root / library_id
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(barcodes)
    joint = rng.standard_normal((n, n_joint)).astype(np.float32)
    np.savez(out_dir / "joint.npz", embeddings=joint, barcodes=barcodes.astype(str))

    gp = rng.standard_normal((n, n_gigapath)).astype(np.float32)
    coords = spatial if spatial is not None else np.zeros((n, 2), dtype=np.float32)
    with h5py.File(out_dir / "gigapath_features.h5", "w") as f:
        f.create_dataset("embeddings", data=gp, dtype=np.float32,
                         compression="gzip", compression_opts=4)
        f.create_dataset("barcodes", data=np.asarray(list(barcodes), dtype=object),
                         dtype=h5py.string_dtype(encoding="utf-8"))
        f.create_dataset("coords", data=np.asarray(coords, dtype=np.float32),
                         dtype=np.float32)


def build_config(
    base_config_path: Path,
    out_path: Path,
    *,
    root: Path,
    library_ids: list[str],
    epochs: int,
    batch_size: int,
    num_workers: int,
    device: str,
    fullres_images: dict[str, str] | None,
) -> Path:
    """Derive a temp config from the base, repointing data.* at the synth root."""
    with open(base_config_path) as fh:
        cfg = yaml.safe_load(fh)

    root = root.resolve()
    cfg["data"]["train_folder"] = str(root / "h5ad" / "train")
    cfg["data"]["test_folder"] = str(root / "h5ad" / "test")
    cfg["data"]["embeddings_cache_root"] = str(root / "embeddings")
    cfg["data"]["stats_path"] = str(root / "stats" / "preproc_stats.npz")
    cfg["train"]["epochs"] = int(epochs)
    cfg["train"]["batch_size"] = int(batch_size)
    cfg["train"]["num_workers"] = int(num_workers)
    cfg["train"]["device"] = device
    cfg.setdefault("run", {})["out_dir"] = str(root / "runs" / "bench")
    if fullres_images:
        cfg.setdefault("gigapath", {})["fullres_images"] = fullres_images

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    return out_path


def synthesize(
    root: Path,
    *,
    n_samples: int,
    n_spots: int,
    n_genes: int,
    n_proteins: int,
    rna_density: float,
    seed: int,
    embeddings_mode: str,
    base_config_path: Path,
    epochs: int,
    batch_size: int,
    num_workers: int,
    device: str,
) -> dict:
    """Build the whole synthetic dataset + config; return a manifest dict.

    Layout under ``root``: ``h5ad/{train,test}/<lib>.h5ad``, ``images/<lib>/...``,
    ``embeddings/<lib>/{joint.npz,gigapath_features.h5}`` (synthetic mode only),
    and ``config.yaml``.

    ``embeddings_mode``: ``synthetic`` writes the cache directly (offline);
    ``real`` leaves it for ``compute_joint_embeddings.py`` and wires up on-disk
    fullres images so that script can tile them.
    """
    root = Path(root).resolve()
    rng = np.random.default_rng(seed)
    train_dir = root / "h5ad" / "train"
    test_dir = root / "h5ad" / "test"
    cache_root = root / "embeddings"
    image_root = root / "images"

    # One shared panel keeps the union vocab predictable across samples.
    gene_symbols = pick_gene_symbols(n_genes, rng)
    protein_names, protein_ids = pick_proteins(n_proteins, rng)

    want_images = embeddings_mode != "synthetic"
    fullres_images: dict[str, str] = {}
    library_ids: list[str] = []

    # n_samples train samples + 1 held-out test sample.
    specs = [(f"synth_train_{i}", train_dir) for i in range(n_samples)]
    specs.append(("synth_test_0", test_dir))

    for lib, folder in specs:
        library_ids.append(lib)
        h5ad_path = folder / f"{lib}.h5ad"
        fullres = (image_root / lib / "tissue_fullres_image.tiff") if want_images else None
        barcodes = make_sample_h5ad(
            h5ad_path,
            library_id=lib,
            n_spots=n_spots,
            gene_symbols=gene_symbols,
            protein_names=protein_names,
            protein_ids=protein_ids,
            rna_density=rna_density,
            rng=rng,
            fullres_image_path=fullres,
        )
        if want_images:
            fullres_images[lib] = str(fullres.resolve())
        if embeddings_mode == "synthetic":
            spatial = _grid_coords(n_spots)
            write_synthetic_cache(
                cache_root, lib, barcodes, spatial,
                n_joint=512, n_gigapath=1536, rng=rng,
            )

    config_path = build_config(
        base_config_path,
        root / "config.yaml",
        root=root,
        library_ids=library_ids,
        epochs=epochs,
        batch_size=batch_size,
        num_workers=num_workers,
        device=device,
        fullres_images=fullres_images or None,
    )

    return {
        "root": str(root),
        "config_path": str(config_path),
        "train_library_ids": library_ids[:-1],
        "test_library_id": library_ids[-1],
        "embeddings_mode": embeddings_mode,
        "n_genes": len(gene_symbols),
        "n_proteins": len(protein_names),
    }
