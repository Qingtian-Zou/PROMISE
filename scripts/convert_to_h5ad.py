"""Convert 10x Visium (RNA + Antibody Capture) sample folders to per-sample .h5ad.

Each immediate subdirectory of --data-dir that contains a
`filtered_feature_bc_matrix/` is treated as one sample and written as
`<library_id>.h5ad` in --out-dir. A `spatial/` subdirectory is optional: when
present its tissue positions, images, IF intensities, and enrichment are
attached; when absent the sample is written as a plain (non-spatial)
RNA + Antibody Capture matrix.

Features are read from `features_ensembl.tsv.gz` (not the standard
`features.tsv.gz`): that table carries an Ensembl ID in column 1 for every
feature, including Antibody Capture rows. Features with an empty Ensembl ID
(e.g. isotype-control antibodies, unmapped genes) are dropped — only genes and
proteins with a real Ensembl ID are kept.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import matplotlib.image as mpimg
import numpy as np
import pandas as pd
import scanpy as sc
from PIL import Image
from anndata import AnnData

# Disable Pillow's maximum image size safeguard for large histology TIFFs
Image.MAX_IMAGE_PIXELS = None

from triomics.data.gene_ids import (
    canonicalize_gene,
    canonicalize_gene_id,
    canonicalize_protein_id,
    get_stpath_ensembl_set,
    get_symbol2ensembl,
)

from _visium_io import (
    apply_tissue_positions,
    set_protein,
    split_antibody_capture,
    write_provenance,
)


REQUIRED_SUBDIRS = ("filtered_feature_bc_matrix",)
REQUIRED_IMAGES = (
    "tissue_hires_image.png",
    "tissue_lowres_image.png",
    "tissue_fullres_image.tiff",
    "tissue_fullres_image.tif",
)
# Non-image files a `spatial/` dir must contain to be usable (images are listed
# separately in REQUIRED_IMAGES). Checked together by ``check_spatial_files``.
REQUIRED_SPATIAL_FILES = ("tissue_positions.csv", "scalefactors_json.json")
FULLRES_IMAGE_NAMES = (
    "tissue_fullres_image.tif",
    "tissue_fullres_image.tiff",
    "tissue_fullres_image.png",
    "tissue_fullres_image.btf",
)


def sanitize(name: str) -> str:
    return re.sub(r"\s+", "_", name.strip())


def find_fullres_image(spatial_dir: Path) -> str | None:
    """Return the full-res image filename if present, else None."""
    return next((n for n in FULLRES_IMAGE_NAMES if (spatial_dir / n).exists()), None)


def check_spatial_files(spatial_dir: Path) -> None:
    """Fail fast if a present ``spatial/`` dir is missing metadata or valid images."""
    # 1. Require all CSV/JSON metadata files
    missing_metadata = [
        name for name in REQUIRED_SPATIAL_FILES if not (spatial_dir / name).exists()
    ]
    if missing_metadata:
        raise FileNotFoundError(
            f"{spatial_dir}: spatial/ present but missing required file(s) {missing_metadata}"
        )

    # 2. Require at least ONE image from REQUIRED_IMAGES to be present
    has_image = any((spatial_dir / img).exists() for img in REQUIRED_IMAGES)
    if not has_image:
        raise FileNotFoundError(
            f"{spatial_dir}: spatial/ present but missing at least one valid image from {REQUIRED_IMAGES}"
        )


def discover_samples(data_dir: Path) -> list[Path]:
    samples = [
        p for p in sorted(data_dir.iterdir())
        if p.is_dir() and all((p / sub).is_dir() for sub in REQUIRED_SUBDIRS)
    ]
    if not samples:
        raise SystemExit(f"No Visium sample folders found under {data_dir}")
    return samples


def load_tissue_positions(spatial_dir: Path, obs_names: pd.Index) -> pd.DataFrame:
    pos = pd.read_csv(spatial_dir / "tissue_positions.csv")
    pos = pos.set_index("barcode").reindex(obs_names)
    return pos


def _safe_read_image(spatial_dir: Path, target_filename: str) -> np.ndarray:
    """Read target image if present, fallback to downsampled fullres image, or return dummy array."""
    target_path = spatial_dir / target_filename
    if target_path.exists():
        return mpimg.imread(target_path)

    # Fallback: Open fullres image and thumbnail-downsample to prevent huge RAM / h5ad file size
    for alt_name in FULLRES_IMAGE_NAMES:
        alt_path = spatial_dir / alt_name
        if alt_path.exists():
            with Image.open(alt_path) as img:
                img_copy = img.convert("RGB")
                max_dim = 2000 if "hires" in target_filename else 600
                img_copy.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
                return np.array(img_copy, dtype=np.float32) / 255.0

    # Blank dummy RGB image array if no images exist
    return np.zeros((1, 1, 3), dtype=np.float32)


def load_spatial_uns(spatial_dir: Path, library_id: str, out_dir: Path) -> dict:
    """Build the scanpy-compatible ``uns["spatial"]`` block."""
    with open(spatial_dir / "scalefactors_json.json") as f:
        scalefactors = json.load(f)

    images = {
        "hires": _safe_read_image(spatial_dir, "tissue_hires_image.png"),
        "lowres": _safe_read_image(spatial_dir, "tissue_lowres_image.png"),
    }
    image_path = spatial_dir / "cytassist_image.tiff"
    return {
        library_id: {
            "images": images,
            "scalefactors": scalefactors,
            "metadata": {
                "source_image_path": os.path.relpath(image_path, start=out_dir),
            },
        }
    }


def attach_if_intensity(adata, spatial_dir: Path) -> bool:
    csv = spatial_dir / "barcode_fluorescence_intensity.csv"
    if not csv.exists():
        return False
    df = pd.read_csv(csv).set_index("barcode").reindex(adata.obs_names)
    df = df.drop(columns=[c for c in ("in_tissue",) if c in df.columns])
    adata.obsm["IF_intensity"] = df.to_numpy(dtype=np.float32)
    adata.uns["IF_intensity_columns"] = df.columns.to_list()
    return True


def attach_spatial_enrichment(adata, spatial_dir: Path) -> None:
    csv = spatial_dir / "spatial_enrichment.csv"
    if not csv.exists():
        return
    df = pd.read_csv(csv)
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].fillna("").astype(str)
    adata.uns["spatial_enrichment"] = df


def read_10x_mtx_ensembl(matrix_dir: Path) -> tuple[AnnData, int]:
    features_path = matrix_dir / "features_ensembl.tsv.gz"
    if not features_path.exists():
        raise FileNotFoundError(
            f"{matrix_dir}: missing required feature table {features_path.name}. "
            "This converter reads the Ensembl-id feature table, not the standard "
            "features.tsv.gz. Pre-bake it once (offline, outside the runtime env) "
            "by running tools/features_to_ensembl.py on the sample folder — e.g. "
            f"`python tools/features_to_ensembl.py {matrix_dir.parent}` — which "
            "writes features_ensembl.tsv.gz next to each features.tsv.gz."
        )

    adata = sc.read_10x_mtx(
        matrix_dir, var_names="gene_symbols", make_unique=True, gex_only=False
    )

    features = pd.read_csv(
        features_path,
        sep="\t",
        header=None,
        names=["gene_ids", "gene_symbols", "feature_types"],
        dtype=str,
        keep_default_na=False,
    )
    if len(features) != adata.n_vars:
        raise ValueError(
            f"{matrix_dir}: features_ensembl.tsv.gz has {len(features)} rows but "
            f"features.tsv.gz has {adata.n_vars} — re-bake with "
            "tools/features_to_ensembl.py so the tables align row-for-row."
        )

    feature_types = features["feature_types"].to_numpy()
    ensembl_set = get_stpath_ensembl_set()
    mapping = get_symbol2ensembl()

    def resolve_rna(gid: str, symbol: str) -> str | None:
        canon = canonicalize_gene_id(gid, ensembl_set)
        if canon is None:
            canon = canonicalize_gene(symbol, mapping, ensembl_set=ensembl_set)
        return canon

    canon = [
        canonicalize_protein_id(gid)
        if ft == "Antibody Capture"
        else resolve_rna(gid, symbol)
        for ft, gid, symbol in zip(
            feature_types, features["gene_ids"], features["gene_symbols"]
        )
    ]
    keep = np.array([c is not None for c in canon], dtype=bool)

    adata.var["gene_ids"] = np.array(
        [c if c is not None else "" for c in canon], dtype=object
    )
    adata.var["feature_types"] = feature_types
    n_dropped = int((~keep).sum())
    return adata[:, keep].copy(), n_dropped


def convert_sample(sample_dir: Path, out_dir: Path) -> Path:
    library_id = sanitize(sample_dir.name)
    spatial_dir = sample_dir / "spatial"

    adata, n_dropped = read_10x_mtx_ensembl(sample_dir / "filtered_feature_bc_matrix")

    adata, protein_X, protein_names, protein_ids = split_antibody_capture(adata)
    set_protein(adata, protein_X, protein_names, protein_ids)

    has_spatial = spatial_dir.is_dir() and len(os.listdir(spatial_dir)) > 0
    has_if = False
    fullres_image: str | None = None
    if has_spatial:
        check_spatial_files(spatial_dir)
        pos = load_tissue_positions(spatial_dir, adata.obs_names)
        apply_tissue_positions(adata, pos)

        fullres_image = find_fullres_image(spatial_dir)
        adata.uns["spatial"] = load_spatial_uns(spatial_dir, library_id, out_dir)
        has_if = attach_if_intensity(adata, spatial_dir)
        attach_spatial_enrichment(adata, spatial_dir)

    write_provenance(
        adata,
        library_id=library_id,
        sample_id=sample_dir.name,
        source_dir=os.path.relpath(sample_dir, start=out_dir),
        organism="human",
        has_spatial=has_spatial,
    )

    out_path = out_dir / f"{library_id}.h5ad"
    adata.write_h5ad(out_path, compression="gzip")

    if has_spatial:
        found_images = [
            img for img in (*REQUIRED_IMAGES, *FULLRES_IMAGE_NAMES)
            if (spatial_dir / img).exists()
        ]
        images_summary = ",".join(sorted(set(found_images))) if found_images else "none_found"
    else:
        images_summary = "no spatial/"

    print(
        f"[ok] {sample_dir.name}: "
        f"n_obs={adata.n_obs}, n_genes={adata.n_vars}, "
        f"n_proteins={len(protein_names)}, dropped_no_ensembl={n_dropped}, "
        f"has_spatial={has_spatial}, has_IF={has_if}, "
        f"images=[{images_summary}] -> {out_path.name}"
    )
    return out_path


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data-dir",
        type=Path,
        default=repo_root / "data",
        help="Root directory containing Visium sample subfolders (default: %(default)s).",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Where to write .h5ad files (default: <data-dir>/h5ad).",
    )
    p.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=None,
        help="Number of worker processes; one sample per worker (default: "
        "min(#samples, #CPUs)). Use 1 to run serially.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data_dir: Path = args.data_dir.resolve()
    out_dir: Path = (args.out_dir or data_dir / "h5ad").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = discover_samples(data_dir)
    n_jobs = args.jobs if args.jobs is not None else min(len(samples), os.cpu_count() or 1)
    n_jobs = max(1, min(n_jobs, len(samples)))
    print(f"Found {len(samples)} sample(s) under {data_dir}; converting with {n_jobs} worker(s)")

    if n_jobs == 1:
        for s in samples:
            convert_sample(s, out_dir)
        return

    failures: list[tuple[str, str]] = []
    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        futures = {executor.submit(convert_sample, s, out_dir): s for s in samples}
        for future in as_completed(futures):
            sample = futures[future]
            try:
                future.result()
            except Exception as exc:  # noqa: BLE001 - report and continue other samples
                failures.append((sample.name, f"{type(exc).__name__}: {exc}"))
                print(f"[fail] {sample.name}: {type(exc).__name__}: {exc}")

    if failures:
        raise SystemExit(
            f"{len(failures)} sample(s) failed to convert: "
            + ", ".join(name for name, _ in failures)
        )


if __name__ == "__main__":
    main()


# """Convert 10x Visium (RNA + Antibody Capture) sample folders to per-sample .h5ad.

# Each immediate subdirectory of --data-dir that contains a
# `filtered_feature_bc_matrix/` is treated as one sample and written as
# `<library_id>.h5ad` in --out-dir. A `spatial/` subdirectory is optional: when
# present its tissue positions, images, IF intensities, and enrichment are
# attached; when absent the sample is written as a plain (non-spatial)
# RNA + Antibody Capture matrix.

# Features are read from `features_ensembl.tsv.gz` (not the standard
# `features.tsv.gz`): that table carries an Ensembl ID in column 1 for every
# feature, including Antibody Capture rows. Features with an empty Ensembl ID
# (e.g. isotype-control antibodies, unmapped genes) are dropped — only genes and
# proteins with a real Ensembl ID are kept.
# """

# from __future__ import annotations

# import argparse
# import json
# import os
# import re
# import sys
# from concurrent.futures import ProcessPoolExecutor, as_completed
# from pathlib import Path

# REPO_ROOT = Path(__file__).resolve().parents[1]
# sys.path.insert(0, str(REPO_ROOT))

# import matplotlib.image as mpimg
# import numpy as np
# import pandas as pd
# import scanpy as sc
# from anndata import AnnData

# from triomics.data.gene_ids import (
#     canonicalize_gene,
#     canonicalize_gene_id,
#     canonicalize_protein_id,
#     get_stpath_ensembl_set,
#     get_symbol2ensembl,
# )

# from _visium_io import (
#     apply_tissue_positions,
#     set_protein,
#     split_antibody_capture,
#     write_provenance,
# )


# REQUIRED_SUBDIRS = ("filtered_feature_bc_matrix",)
# REQUIRED_IMAGES = ("tissue_hires_image.png", "tissue_lowres_image.png", "tissue_fullres_image.tiff", "tissue_fullres_image.tif")
# # Non-image files a `spatial/` dir must contain to be usable (images are listed
# # separately in REQUIRED_IMAGES). Checked together by ``check_spatial_files``.
# REQUIRED_SPATIAL_FILES = ("tissue_positions.csv", "scalefactors_json.json")
# FULLRES_IMAGE_NAMES = (
#     "tissue_fullres_image.tif",
#     "tissue_fullres_image.tiff",
#     "tissue_fullres_image.png",
#     "tissue_fullres_image.btf",
# )


# def sanitize(name: str) -> str:
#     return re.sub(r"\s+", "_", name.strip())


# def find_fullres_image(spatial_dir: Path) -> str | None:
#     """Return the full-res image filename if present, else None.

#     The REQUIRED_IMAGES are validated upfront by :func:`check_spatial_files`, so the
#     fullres is the only image whose presence is optional and thus worth detecting.
#     """
#     return next((n for n in FULLRES_IMAGE_NAMES if (spatial_dir / n).exists()), None)


# def check_spatial_files(spatial_dir: Path) -> None:
#     """Fail fast if a present ``spatial/`` dir is missing any required file.

#     Callers should only invoke this when ``spatial_dir`` exists. A partial
#     ``spatial/`` (e.g. positions but no scalefactors, or a missing image) is
#     treated as a data error rather than silently dropped, so the message lists
#     every missing required file at once.
#     """
#     missing = [
#         name
#         for name in (*REQUIRED_SPATIAL_FILES, *REQUIRED_IMAGES)
#         if not (spatial_dir / name).exists()
#     ]
#     if missing:
#         raise FileNotFoundError(
#             f"{spatial_dir}: spatial/ present but missing required file(s) {missing}"
#         )


# def discover_samples(data_dir: Path) -> list[Path]:
#     samples = [
#         p for p in sorted(data_dir.iterdir())
#         if p.is_dir() and all((p / sub).is_dir() for sub in REQUIRED_SUBDIRS)
#     ]
#     if not samples:
#         raise SystemExit(f"No Visium sample folders found under {data_dir}")
#     return samples


# def load_tissue_positions(spatial_dir: Path, obs_names: pd.Index) -> pd.DataFrame:
#     pos = pd.read_csv(spatial_dir / "tissue_positions.csv")
#     pos = pos.set_index("barcode").reindex(obs_names)
#     return pos


# def load_spatial_uns(spatial_dir: Path, library_id: str, out_dir: Path) -> dict:
#     """Build the scanpy-compatible ``uns["spatial"]`` block.

#     Assumes the required spatial files already exist (validated upfront by
#     :func:`check_spatial_files`).
#     """
#     with open(spatial_dir / "scalefactors_json.json") as f:
#         scalefactors = json.load(f)
#     images = {
#         "hires": mpimg.imread(spatial_dir / "tissue_hires_image.png"),
#         "lowres": mpimg.imread(spatial_dir / "tissue_lowres_image.png"),
#     }
#     image_path = spatial_dir / "cytassist_image.tiff"
#     return {
#         library_id: {
#             "images": images,
#             "scalefactors": scalefactors,
#             "metadata": {
#                 "source_image_path": os.path.relpath(image_path, start=out_dir),
#             },
#         }
#     }


# def attach_if_intensity(adata, spatial_dir: Path) -> bool:
#     csv = spatial_dir / "barcode_fluorescence_intensity.csv"
#     if not csv.exists():
#         return False
#     df = pd.read_csv(csv).set_index("barcode").reindex(adata.obs_names)
#     df = df.drop(columns=[c for c in ("in_tissue",) if c in df.columns])
#     adata.obsm["IF_intensity"] = df.to_numpy(dtype=np.float32)
#     adata.uns["IF_intensity_columns"] = df.columns.to_list()
#     return True


# def attach_spatial_enrichment(adata, spatial_dir: Path) -> None:
#     csv = spatial_dir / "spatial_enrichment.csv"
#     if not csv.exists():
#         return
#     df = pd.read_csv(csv)
#     for col in df.select_dtypes(include="object").columns:
#         df[col] = df[col].fillna("").astype(str)
#     adata.uns["spatial_enrichment"] = df


# def read_10x_mtx_ensembl(matrix_dir: Path) -> tuple[AnnData, int]:
#     """Read a 10x ``filtered_feature_bc_matrix``, overriding ids from ``features_ensembl.tsv.gz``.

#     ``scanpy.read_10x_mtx`` is the single reader of record for the matrix / barcodes /
#     symbol-uniquification contract (it reads the standard ``features.tsv.gz``). We then
#     overwrite ``var['gene_ids']`` and ``var['feature_types']`` from the pre-baked
#     ``features_ensembl.tsv.gz`` (same row order) and gate each feature **per modality**:
#     Gene Expression genes resolve to a human ``ENSG`` in STPath's RNA set via the same
#     two-level cascade the loader uses (see ``_sample_ensembl_columns`` in
#     ``triomics/data/rna.py``) — first the authoritative ``gene_ids`` value
#     (``canonicalize_gene_id``), then, failing that, the gene **symbol** looked up in
#     ``symbol2ensembl.json`` (``canonicalize_gene``). This lets symbol-only sources (no
#     Ensembl ids baked in, e.g. the spatial-CITE-seq spleen sample) keep every gene the
#     map recognizes instead of dropping it. Antibody Capture targets accept **any**
#     well-formed human ``ENSG`` (``canonicalize_protein_id`` — the protein head trains
#     from scratch, decoupled from STPath's RNA panel). Features resolving to no id (empty
#     / sentinel / non-human, plus out-of-set RNA genes with an unmappable symbol) are
#     dropped. The resolved id is written back to ``var['gene_ids']``, so a symbol-resolved
#     gene carries its canonical ``ENSG`` downstream.

#     Returns ``(adata, n_dropped)``: ``var_names`` unique gene symbols, ``var['gene_ids']``
#     the canonical Ensembl ids, ``var['feature_types']`` the modality labels (consumed by
#     :func:`split_antibody_capture`). ``n_dropped`` is the number of features removed.
#     """
#     features_path = matrix_dir / "features_ensembl.tsv.gz"
#     if not features_path.exists():
#         raise FileNotFoundError(
#             f"{matrix_dir}: missing required feature table {features_path.name}. "
#             "This converter reads the Ensembl-id feature table, not the standard "
#             "features.tsv.gz. Pre-bake it once (offline, outside the runtime env) "
#             "by running tools/features_to_ensembl.py on the sample folder — e.g. "
#             f"`python tools/features_to_ensembl.py {matrix_dir.parent}` — which "
#             "writes features_ensembl.tsv.gz next to each features.tsv.gz."
#         )

#     adata = sc.read_10x_mtx(
#         matrix_dir, var_names="gene_symbols", make_unique=True, gex_only=False
#     )

#     # keep_default_na=False so an 'NA'/'nan' symbol stays a literal string (matching the
#     # producer tools/features_to_ensembl.py); rows are in features.tsv.gz order.
#     features = pd.read_csv(
#         features_path,
#         sep="\t",
#         header=None,
#         names=["gene_ids", "gene_symbols", "feature_types"],
#         dtype=str,
#         keep_default_na=False,
#     )
#     if len(features) != adata.n_vars:
#         raise ValueError(
#             f"{matrix_dir}: features_ensembl.tsv.gz has {len(features)} rows but "
#             f"features.tsv.gz has {adata.n_vars} — re-bake with "
#             "tools/features_to_ensembl.py so the tables align row-for-row."
#         )

#     feature_types = features["feature_types"].to_numpy()
#     ensembl_set = get_stpath_ensembl_set()
#     mapping = get_symbol2ensembl()

#     def resolve_rna(gid: str, symbol: str) -> str | None:
#         """Authoritative ``gene_ids`` first, then the symbol map (loader's cascade)."""
#         canon = canonicalize_gene_id(gid, ensembl_set)
#         if canon is None:
#             canon = canonicalize_gene(symbol, mapping, ensembl_set=ensembl_set)
#         return canon

#     canon = [
#         canonicalize_protein_id(gid)
#         if ft == "Antibody Capture"
#         else resolve_rna(gid, symbol)
#         for ft, gid, symbol in zip(
#             feature_types, features["gene_ids"], features["gene_symbols"]
#         )
#     ]
#     keep = np.array([c is not None for c in canon], dtype=bool)

#     adata.var["gene_ids"] = np.array(
#         [c if c is not None else "" for c in canon], dtype=object
#     )
#     adata.var["feature_types"] = feature_types
#     n_dropped = int((~keep).sum())
#     return adata[:, keep].copy(), n_dropped


# def convert_sample(sample_dir: Path, out_dir: Path) -> Path:
#     library_id = sanitize(sample_dir.name)
#     spatial_dir = sample_dir / "spatial"

#     adata, n_dropped = read_10x_mtx_ensembl(sample_dir / "filtered_feature_bc_matrix")

#     adata, protein_X, protein_names, protein_ids = split_antibody_capture(adata)
#     set_protein(adata, protein_X, protein_names, protein_ids)

#     has_spatial = spatial_dir.is_dir() and len(os.listdir(spatial_dir))>0
#     has_if = False
#     fullres_image: str | None = None
#     if has_spatial:
#         check_spatial_files(spatial_dir)
#         pos = load_tissue_positions(spatial_dir, adata.obs_names)
#         apply_tissue_positions(adata, pos)

#         fullres_image = find_fullres_image(spatial_dir)
#         adata.uns["spatial"] = load_spatial_uns(spatial_dir, library_id, out_dir)
#         has_if = attach_if_intensity(adata, spatial_dir)
#         attach_spatial_enrichment(adata, spatial_dir)

#     write_provenance(
#         adata,
#         library_id=library_id,
#         sample_id=sample_dir.name,
#         source_dir=os.path.relpath(sample_dir, start=out_dir),
#         organism="human",  # bundled 10x Visium CytAssist samples are human
#         has_spatial=has_spatial,
#     )

#     out_path = out_dir / f"{library_id}.h5ad"
#     adata.write_h5ad(out_path, compression="gzip")

#     if has_spatial:
#         # REQUIRED_IMAGES are guaranteed present (check_spatial_files); only the
#         # full-res image is optional.
#         present = [*REQUIRED_IMAGES, *([fullres_image] if fullres_image else [])]
#         images_summary = ",".join(sorted(present))
#     else:
#         images_summary = "no spatial/"
#     print(
#         f"[ok] {sample_dir.name}: "
#         f"n_obs={adata.n_obs}, n_genes={adata.n_vars}, "
#         f"n_proteins={len(protein_names)}, dropped_no_ensembl={n_dropped}, "
#         f"has_spatial={has_spatial}, has_IF={has_if}, "
#         f"images=[{images_summary}] -> {out_path.name}"
#     )
#     return out_path


# def parse_args() -> argparse.Namespace:
#     repo_root = Path(__file__).resolve().parent.parent
#     p = argparse.ArgumentParser(description=__doc__)
#     p.add_argument(
#         "--data-dir",
#         type=Path,
#         default=repo_root / "data",
#         help="Root directory containing Visium sample subfolders (default: %(default)s).",
#     )
#     p.add_argument(
#         "--out-dir",
#         type=Path,
#         default=None,
#         help="Where to write .h5ad files (default: <data-dir>/h5ad).",
#     )
#     p.add_argument(
#         "-j",
#         "--jobs",
#         type=int,
#         default=None,
#         help="Number of worker processes; one sample per worker (default: "
#         "min(#samples, #CPUs)). Use 1 to run serially.",
#     )
#     return p.parse_args()


# def main() -> None:
#     args = parse_args()
#     data_dir: Path = args.data_dir.resolve()
#     out_dir: Path = (args.out_dir or data_dir / "h5ad").resolve()
#     out_dir.mkdir(parents=True, exist_ok=True)

#     samples = discover_samples(data_dir)
#     n_jobs = args.jobs if args.jobs is not None else min(len(samples), os.cpu_count() or 1)
#     n_jobs = max(1, min(n_jobs, len(samples)))
#     print(f"Found {len(samples)} sample(s) under {data_dir}; converting with {n_jobs} worker(s)")

#     if n_jobs == 1:
#         for s in samples:
#             convert_sample(s, out_dir)
#         return

#     failures: list[tuple[str, str]] = []
#     with ProcessPoolExecutor(max_workers=n_jobs) as executor:
#         futures = {executor.submit(convert_sample, s, out_dir): s for s in samples}
#         for future in as_completed(futures):
#             sample = futures[future]
#             try:
#                 future.result()
#             except Exception as exc:  # noqa: BLE001 - report and continue other samples
#                 failures.append((sample.name, f"{type(exc).__name__}: {exc}"))
#                 print(f"[fail] {sample.name}: {type(exc).__name__}: {exc}")

#     if failures:
#         raise SystemExit(
#             f"{len(failures)} sample(s) failed to convert: "
#             + ", ".join(name for name, _ in failures)
#         )


# if __name__ == "__main__":
#     main()
