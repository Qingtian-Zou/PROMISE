"""PyTorch Datasets for the tri-omics pipeline."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import h5py
import numpy as np
import scipy.sparse
import torch
from torch.utils.data import ConcatDataset, Dataset

from .io import read_sample
from .preprocess import (
    PreprocStats,
    apply_standardize_joint,
    apply_standardize_protein,
)
from .schema import (
    ALL_MODALITIES,
    MODALITY_JOINT,
    MODALITY_PROTEIN,
    MODALITY_RNA,
    SampleSpec,
)
from .splits import make_train_val_mask

Role = Literal["train", "test"]


@dataclass(frozen=True)
class _H5adProbe:
    """Structural facts about an h5ad, read in a single ``h5py`` pass.

    ``has_rna``/``has_protein`` mirror the modality rules in
    ``detect_modalities``; ``has_image`` mirrors ``h5ad_has_image``. Joint is
    derived from the filesystem (``joint.npz``), not the h5ad, so it is not
    part of the probe. ``organism`` is the verbatim ``uns["organism"]`` string
    (or ``None`` when the key is absent) used by the human-only discovery guard.
    """

    has_rna: bool
    has_protein: bool
    has_image: bool
    organism: str | None


def _is_human_organism(organism: str | None) -> bool:
    """True iff ``organism`` denotes a human sample (or is unspecified).

    Absent / empty organism is treated as human for back-compat (discovery warns
    when it's absent). The current converters stamp ``uns['organism']``, so a
    fresh h5ad always carries it; an explicit non-human species (e.g. ``"mouse"``)
    is not human and gets rejected at discovery.
    """
    if organism is None:
        return True
    norm = organism.strip().lower()
    return norm in ("", "human", "homo sapiens", "homo_sapiens")


def _probe_h5ad(h5ad_path: Path, library_id: str) -> _H5adProbe:
    """Open the h5ad once via ``h5py`` and read only its structural metadata.

    Unlike ``read_h5ad(path, backed="r")`` — which eagerly materializes ``uns``
    (spatial images included) and ``obsm`` into memory — this reads a handful
    of scalars and group keys, so neither the count matrices nor the images are
    ever touched. It also collapses what used to be two separate backed opens
    (``detect_modalities`` + ``h5ad_has_image``) into one handle.

    - ``has_rna``     ⟺ ``n_vars > 0`` (the ``var`` dataframe index length).
    - ``has_protein`` ⟺ ``obsm/protein`` is a 2-D array with second dim > 0.
    - ``has_image`` precedence mirrors what the converters write:
        1. explicit ``uns/has_image`` scalar, else
        2. a non-empty ``uns/spatial/<library_id>/images`` group, else
        3. a truthy ``uns/spatial/<library_id>/metadata/source_image_path``, else
        4. False.
    """
    with h5py.File(h5ad_path, "r") as f:
        # n_vars == the length of the var dataframe's index. AnnData names it
        # via the var group's ``_index`` attr (default "_index"). Two on-disk
        # encodings must be accepted:
        #   * anndata < 0.12: a single object-dtype Dataset.
        #   * anndata >= 0.12: a "nullable-string-array" Group holding
        #     ``values`` + ``mask`` datasets (string indices are nullable).
        has_rna = False
        var = f.get("var")
        if isinstance(var, h5py.Group):
            index_name = var.attrs.get("_index", "_index")
            if isinstance(index_name, bytes):
                index_name = index_name.decode()
            index_obj = var.get(index_name)
            if isinstance(index_obj, h5py.Dataset):
                has_rna = index_obj.shape[0] > 0
            elif isinstance(index_obj, h5py.Group):
                for key in ("values", "mask"):
                    ds = index_obj.get(key)
                    if isinstance(ds, h5py.Dataset) and ds.shape[0] > 0:
                        has_rna = True
                        break

        has_protein = False
        obsm = f.get("obsm")
        if isinstance(obsm, h5py.Group):
            protein = obsm.get("protein")
            if (
                isinstance(protein, h5py.Dataset)
                and protein.ndim == 2
                and protein.shape[1] > 0
            ):
                has_protein = True

        uns = f.get("uns")
        has_image = _probe_has_image(uns, library_id)
        organism = _probe_organism(uns)

    return _H5adProbe(
        has_rna=has_rna, has_protein=has_protein, has_image=has_image, organism=organism
    )


def _probe_organism(uns) -> str | None:
    """Read ``uns/organism`` as a python str over an open ``uns`` group, or None."""
    if not isinstance(uns, h5py.Group):
        return None
    org = uns.get("organism")
    if not isinstance(org, h5py.Dataset):
        return None
    val = org[()]
    if isinstance(val, np.ndarray):
        flat = val.reshape(-1)
        if flat.size == 0:
            return None
        val = flat[0]
    if isinstance(val, bytes):
        return val.decode()
    return str(val)


def _probe_has_image(uns, library_id: str) -> bool:
    """``has_image`` precedence over an open ``uns`` group (see ``_probe_h5ad``)."""
    if not isinstance(uns, h5py.Group):
        return False
    if "has_image" in uns:
        return bool(uns["has_image"][()])
    spatial = uns.get("spatial")
    if not isinstance(spatial, h5py.Group):
        return False
    entry = spatial.get(library_id)
    if not isinstance(entry, h5py.Group):
        return False
    images = entry.get("images")
    if isinstance(images, h5py.Group) and len(images) > 0:
        return True
    meta = entry.get("metadata")
    if isinstance(meta, h5py.Group) and "source_image_path" in meta:
        if bool(meta["source_image_path"][()]):
            return True
    return False


def h5ad_has_image(h5ad_path: Path, library_id: str) -> bool:
    """True iff the h5ad carries spatial image data (single ``h5py`` pass, no arrays loaded).

    Thin wrapper over ``_probe_h5ad``; see its docstring for the precedence
    used. Used by the image-aware joint rule: a sample with an image but no
    joint cache is a missing-artifact error, not an RNA-protein-only sample.
    """
    return _probe_h5ad(Path(h5ad_path), library_id).has_image


def detect_modalities(h5ad_path: Path, joint_cache_path: Path) -> frozenset[str]:
    """Detect which of {rna, protein, joint} an h5ad + its cache provide.

    Inspects the h5ad with a single ``h5py`` pass (``_probe_h5ad``) so neither
    the count matrices nor the spatial images are materialized — only the
    ``var`` index length and ``obsm`` keys are read.

      - ``rna``     ⟺ ``n_vars > 0`` (RNA counts live in ``X``).
      - ``protein`` ⟺ ``obsm/protein`` exists with second dim > 0.
      - ``joint``   ⟺ ``joint_cache_path`` (the ``joint.npz`` sidecar) exists.

    The image-aware joint rule (a sample with an image but no cache is an
    error) is enforced by the caller, ``discover_sample_specs``.
    """
    probe = _probe_h5ad(Path(h5ad_path), Path(h5ad_path).stem)
    mods: set[str] = set()
    if probe.has_rna:
        mods.add(MODALITY_RNA)
    if probe.has_protein:
        mods.add(MODALITY_PROTEIN)
    if Path(joint_cache_path).exists():
        mods.add(MODALITY_JOINT)
    return frozenset(mods)


def discover_sample_specs(
    h5ad_root: Path,
    cache_root: Path,
    *,
    role: Role,
    modality_overrides: dict[str, list[str]] | None = None,
) -> dict[str, SampleSpec]:
    """Discover every ``<library_id>.h5ad`` under ``h5ad_root`` with detected modalities.

    Returns ``{library_id: SampleSpec}`` sorted by library_id for determinism;
    ``{}`` if ``h5ad_root`` does not exist. Per file (library_id = filename
    stem):

      1. A single ``_probe_h5ad`` pass (plus the ``joint.npz`` existence check)
         determines which of rna/protein/joint are present.
      2. An optional ``modality_overrides[library_id]`` *restricts* the set to a
         subset of the detected modalities (it may only drop modalities, never
         add one the data can't provide).
      3. Image-aware joint rule (non-overridden samples only): if the joint
         cache is missing but the h5ad carries an image, raise — the joint
         embedding was never computed. A sample whose override drops ``joint``
         has explicitly opted out of the joint flow, so this check is skipped.
      4. Role scope: ``role="train"`` requires both rna and protein;
         ``role="test"`` requires at least one of rna/protein. ``joint`` is
         never required.

    ``cache_root`` is where each sample's ``joint.npz`` lives
    (``cache_root/<library_id>/joint.npz``).
    """
    h5ad_root = Path(h5ad_root)
    cache_root = Path(cache_root)
    overrides = modality_overrides or {}
    if not h5ad_root.exists():
        return {}
    found: dict[str, SampleSpec] = {}
    for path in sorted(h5ad_root.iterdir()):
        if not (path.is_file() and path.suffix == ".h5ad"):
            continue
        lib = path.stem
        joint_cache_path = cache_root / lib / "joint.npz"
        # One h5py pass per file: the modality detection and the image-aware
        # joint rule below both read from this single probe, instead of
        # re-opening the h5ad in detect_modalities and again in h5ad_has_image.
        probe = _probe_h5ad(path, lib)
        # Human-only project: reject any sample that declares a non-human
        # organism before it can reach stats / training. Absent organism is
        # still treated as human for back-compat, but warns — the current
        # converters stamp uns['organism'], so an unstamped file is an old one
        # whose species the guard can't actually verify.
        if probe.organism is None:
            warnings.warn(
                f"{path.name}: uns['organism'] is absent — assuming human. "
                "Re-convert with the current converters (which stamp organism) "
                "so the human-only guard can verify the species.",
                stacklevel=2,
            )
        elif not _is_human_organism(probe.organism):
            raise ValueError(
                f"{path.name}: organism={probe.organism!r} is not human; this "
                "project is human-only. Remove the sample from the data folder "
                "(mouse/other-species samples are not supported)."
            )
        detected_mods: set[str] = set()
        if probe.has_rna:
            detected_mods.add(MODALITY_RNA)
        if probe.has_protein:
            detected_mods.add(MODALITY_PROTEIN)
        if joint_cache_path.exists():
            detected_mods.add(MODALITY_JOINT)
        detected = frozenset(detected_mods)

        if lib in overrides:
            requested = frozenset(str(m) for m in overrides[lib])
            unknown = requested - ALL_MODALITIES
            if unknown:
                raise ValueError(
                    f"modality_overrides[{lib!r}] requests unknown modalities "
                    f"{sorted(unknown)} (valid: {sorted(ALL_MODALITIES)})."
                )
            impossible = requested - detected
            if impossible:
                raise ValueError(
                    f"modality_overrides[{lib!r}] requests {sorted(impossible)} "
                    f"but the data only provides {sorted(detected)}; an override "
                    "may only restrict to a subset of detected modalities."
                )
            final = requested
        else:
            final = detected
            # Image-aware joint rule (non-overridden samples only): an
            # image-bearing sample with no joint cache means the joint
            # embedding was never computed. An override that drops ``joint``
            # is an explicit opt-out and skips this check.
            if MODALITY_JOINT not in final and probe.has_image:
                raise FileNotFoundError(
                    f"{path.name}: the h5ad carries an image but its joint embedding "
                    f"cache is missing at {joint_cache_path}. Populate it via "
                    "scripts/compute_joint_embeddings.py, or drop 'joint' for this "
                    "sample via data.modality_overrides if the joint flow is not wanted."
                )

        if role == "train":
            if not ({MODALITY_RNA, MODALITY_PROTEIN} <= final):
                raise ValueError(
                    f"{path.name}: TRAIN samples must have both rna and protein; "
                    f"got {sorted(final)}."
                )
        else:  # role == "test"
            if not ({MODALITY_RNA, MODALITY_PROTEIN} & final):
                raise ValueError(
                    f"{path.name}: TEST samples must have at least one of "
                    f"rna / protein; got {sorted(final)}."
                )

        found[lib] = SampleSpec(
            library_id=lib,
            h5ad_path=path,
            joint_cache_path=joint_cache_path,
            modalities=final,
        )
    return found


def discover_train_test_specs(
    train_folder: Path,
    test_folder: Path | None,
    cache_root: Path,
    modality_overrides: dict[str, list[str]] | None = None,
) -> tuple[list[SampleSpec], list[SampleSpec]]:
    """Discover + detect both folders and return ordered (train_specs, test_specs).

    ``train_folder`` is required and must contain at least one ``.h5ad``.
    ``test_folder`` is optional (``None`` / missing / empty → no held-out test).
    A library_id (filename stem) present in *both* folders is a hard error: it
    would both leak the test sample into training and collide on the shared
    ``cache_root/<library_id>/`` cache key.
    """
    train = discover_sample_specs(
        train_folder, cache_root, role="train", modality_overrides=modality_overrides
    )
    if not train:
        raise ValueError(
            f"data.train_folder ({train_folder}) contains no .h5ad files — "
            "nothing to train on."
        )
    test: dict[str, SampleSpec] = {}
    if test_folder is not None and Path(test_folder).exists():
        test = discover_sample_specs(
            test_folder, cache_root, role="test", modality_overrides=modality_overrides
        )
    overlap = set(train) & set(test)
    if overlap:
        raise ValueError(
            f"library_id(s) appear in both train_folder and test_folder: "
            f"{sorted(overlap)} — this would leak test data into training and "
            "collide on the shared embeddings cache (keyed by library_id)."
        )
    return list(train.values()), list(test.values())


def resolve_sample_specs(
    h5ad_root: Path,
    cache_root: Path,
    library_ids: list,
) -> list[SampleSpec]:
    """Return SampleSpecs for the requested library_ids, preserving config order.

    Each entry of ``library_ids`` may be either a string (library_id with the
    default all-modalities set) or a dict ``{"library_id": str,
    "modalities": [str, ...]}``. Raises if any library_id's raw h5ad is
    missing, or if its ``joint.npz`` is missing while ``modalities`` still
    requests the joint flow.
    """
    h5ad_root = Path(h5ad_root)
    cache_root = Path(cache_root)
    specs: list[SampleSpec] = []
    for entry in library_ids:
        if isinstance(entry, str):
            lib = entry
            mods = None
        elif isinstance(entry, dict):
            if "library_id" not in entry:
                raise ValueError(f"per-sample dict missing 'library_id': {entry!r}")
            lib = str(entry["library_id"])
            mods_raw = entry.get("modalities")
            if mods_raw is None:
                mods = None
            else:
                mods = frozenset(str(m) for m in mods_raw)
        else:
            raise TypeError(
                f"sample entry must be a string or a dict, got {type(entry).__name__}: {entry!r}"
            )
        h5ad_path = h5ad_root / f"{lib}.h5ad"
        joint_cache_path = cache_root / lib / "joint.npz"
        if mods is None:
            specs.append(SampleSpec(
                library_id=lib,
                h5ad_path=h5ad_path,
                joint_cache_path=joint_cache_path,
            ))
        else:
            specs.append(SampleSpec(
                library_id=lib,
                h5ad_path=h5ad_path,
                joint_cache_path=joint_cache_path,
                modalities=mods,
            ))
    missing_h5ad = [s.library_id for s in specs if not s.h5ad_path.exists()]
    if missing_h5ad:
        raise FileNotFoundError(
            f"missing raw h5ad for: {missing_h5ad} (under {h5ad_root}). "
            "Build with scripts/convert_to_h5ad.py."
        )
    missing_cache = [
        s.library_id for s in specs
        if MODALITY_JOINT in s.modalities and not s.joint_cache_path.exists()
    ]
    if missing_cache:
        raise FileNotFoundError(
            f"missing joint embedding cache (joint.npz) for: {missing_cache} "
            f"(under {cache_root}). Populate via scripts/compute_joint_embeddings.py."
        )
    return specs


@dataclass(frozen=True)
class _ModalityField:
    """One modality's contribution to a spot's tensor dict.

    Collapses the three near-identical "real array, else zero placeholder"
    branches that ``SpotDataset`` used to spell out per modality into a single
    data-driven row. Adding a fourth modality is one entry here plus its
    ``PreprocStats`` dim and ``apply_*`` function — no new parallel branch in
    ``__init__`` / ``__getitem__`` / ``collate_spots`` to keep in sync.

    - ``name``      — key in ``ALL_MODALITIES`` / ``SampleSpec.modalities`` and the
                      ``rec`` key from ``read_sample``; the per-spot availability
                      flag is ``f"has_{name}"``.
    - ``dim_attr``  — ``PreprocStats`` attribute giving the column count: the
                      placeholder width and the dim the real array is checked against.
    - ``apply_fn``  — raw → standardized (log1p + z-score, etc.).
    - ``std_field`` — batch field for the standardized tensor. Note ``joint`` emits
                      ``joint_emb`` (not ``joint_std``) — its embedding *is* the
                      standardized vector.
    - ``raw_field`` — batch field for the raw tensor, or ``None`` for a modality
                      with no raw flow. ``joint`` is std/embedding-only; ``protein``
                      and ``rna`` carry raw counts for their NB head.
    - ``mask_field`` — batch field for the per-feature presence mask, or ``None``
                      for a modality with no per-feature masking. Both ``rna`` and
                      ``protein`` use it: the union gene / UniProt vocabulary means
                      a sample may not measure every vocab feature, so
                      ``rna_feat_mask`` / ``protein_feat_mask`` mark the observed
                      columns for the encoder and the NB loss. The ``apply_fn``
                      takes an extra ``present`` argument that zeroes the
                      unobserved standardized columns.
    """

    name: str
    dim_attr: str
    apply_fn: Callable[..., np.ndarray]
    std_field: str
    raw_field: str | None
    mask_field: str | None = None


# RNA is handled outside this table (see SpotDataset.__init__): its raw counts
# are kept **sparse** and the model standardizes on device, so it has neither a
# precomputed dense ``rna_std`` nor a dense in-memory raw array to fit the
# "real array, else zero placeholder" shape the generic builder assumes.
_MODALITY_FIELDS: tuple[_ModalityField, ...] = (
    _ModalityField(MODALITY_JOINT, "n_joint", apply_standardize_joint, "joint_emb", None),
    _ModalityField(MODALITY_PROTEIN, "n_protein", apply_standardize_protein, "protein_std", "protein_raw", "protein_feat_mask"),
)


def _build_modality_tensors(
    mod: _ModalityField,
    rec: dict,
    stats: PreprocStats,
    *,
    has: bool,
    keep: np.ndarray,
    library_id: str,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Build one modality's tensors over the kept spots.

    Returns ``(per_spot, const)``. ``per_spot`` holds ``{std_field, [raw_field],
    has_<name>}`` — one row per kept spot. ``const`` holds the sample-constant
    per-feature presence mask (``mask_field``) as a single ``(dim,)`` row, when
    the modality has one. When ``has`` is True the real array is shape-checked
    against ``stats.<dim_attr>`` and standardized; when False this sample lacks
    the flow, so every numeric tensor is a zero placeholder of the run's width and
    ``has_<name>`` is all-False — the model's ``compute_step`` and the evaluator
    skip every loss / metric sourced from or targeting it.
    """
    dim = getattr(stats, mod.dim_attr)
    n = keep.shape[0]
    masked = mod.mask_field is not None
    # Per-feature presence: which of this modality's vocab columns the sample
    # actually measured. Only ``rna`` is masked this session; a fully-observed
    # modality (protein / joint) gets an all-True mask and unchanged behavior.
    if has:
        raw_full = rec[mod.name]
        if not masked and raw_full.shape[1] != dim:
            raise ValueError(
                f"{library_id}: {mod.name} dim {raw_full.shape[1]} != "
                f"stats.{mod.dim_attr} {dim}"
            )
        if masked:
            present = np.asarray(rec[f"{mod.name}_present"], dtype=bool)
            std_full = mod.apply_fn(raw_full, stats, present)
        else:
            present = np.ones(dim, dtype=bool)
            std_full = mod.apply_fn(raw_full, stats)
    else:
        std_full = np.zeros((n, dim), dtype=np.float32)
        raw_full = std_full  # zeros double as the raw placeholder
        present = np.zeros(dim, dtype=bool)  # nothing observed for an absent flow

    n_keep = int(keep.sum())
    per_spot: dict[str, torch.Tensor] = {
        mod.std_field: torch.from_numpy(np.ascontiguousarray(std_full[keep])),
        f"has_{mod.name}": torch.full((n_keep,), bool(has), dtype=torch.bool),
    }
    if mod.raw_field is not None:
        # float32 cast unifies protein (already f32) and rna (int32 counts).
        per_spot[mod.raw_field] = torch.from_numpy(
            np.ascontiguousarray(raw_full[keep], dtype=np.float32)
        )
    const: dict[str, torch.Tensor] = {}
    if mod.mask_field is not None:
        # The presence mask is sample-constant, so keep it as a single (dim,) row
        # instead of materializing an (n_keep, dim) copy. __getitem__ hands the
        # same row to every spot and collate_spots stacks it to (B, dim) — the
        # exact shape the encoder / NB loss / eval consume.
        const[mod.mask_field] = torch.from_numpy(np.ascontiguousarray(present))
    return per_spot, const


class SpotDataset(Dataset):
    """One Visium sample, post-split, with stats already applied.

    ``split="test"`` is reserved for whole-sample holdout: the caller passes a
    sample discovered under ``data.test_folder`` (never under
    ``data.train_folder``), and the dataset keeps every spot — no train/val
    mask is applied. The seed/val_frac guards are skipped in that path since no
    mask is used.

    Samples whose ``modalities`` set lacks a flow get a zero placeholder and a
    per-spot availability flag set ``False`` (``joint_emb``/``has_joint``,
    ``protein_*``/``has_protein``, ``rna_*``/``has_rna``). The model's
    ``compute_step`` and the evaluator use these flags to skip the loss /
    metric contributions sourced from or targeting an absent modality. Train
    samples always carry both rna and protein (enforced at discovery), so those
    flags are only ever ``False`` on held-out test samples.
    """

    def __init__(
        self,
        spec: SampleSpec,
        stats: PreprocStats,
        split: Literal["train", "val", "test"],
        seed: int = 1337,
        val_frac: float = 0.10,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"unknown split {split!r}")
        if split != "test":
            if stats.seed != seed:
                raise ValueError(
                    f"stats.seed={stats.seed} does not match dataset seed={seed}; "
                    "recompute stats or pass matching seed to avoid silent split mismatch."
                )
            if abs(stats.val_frac - val_frac) > 1e-12:
                raise ValueError(
                    f"stats.val_frac={stats.val_frac} does not match dataset val_frac={val_frac}."
                )

        if spec.library_id not in stats.sample_id_to_int:
            raise KeyError(
                f"library_id {spec.library_id!r} not in stats.sample_id_to_int "
                f"(known: {list(stats.sample_id_to_int)}). "
                "Recompute preprocessing stats including this sample."
            )
        if not stats.gene_vocab:
            raise ValueError(
                "stats.gene_vocab is empty — Dec_R / Enc_R require a non-empty "
                "RNA gene vocabulary. Recompute preprocessing stats with the new pipeline."
            )
        if not stats.protein_vocab:
            raise ValueError(
                "stats.protein_vocab is empty — Dec_P / Enc_P require a non-empty "
                "protein Ensembl vocabulary. Recompute preprocessing stats with the "
                "new pipeline (and re-convert samples so they carry uns['protein_ids'])."
            )

        has_joint = MODALITY_JOINT in spec.modalities
        has_protein = MODALITY_PROTEIN in spec.modalities
        has_rna = MODALITY_RNA in spec.modalities
        rec = read_sample(
            spec.h5ad_path,
            joint_cache_path=spec.joint_cache_path if has_joint else None,
            gene_vocab=stats.gene_vocab if has_rna else None,
            protein_vocab=stats.protein_vocab if has_protein else None,
            require_joint=has_joint,
            require_protein=has_protein,
            symbol2ensembl_path=stats.symbol2ensembl_path,
        )
        # ``barcodes`` is always present from read_sample regardless of which
        # modalities were read, so it is the safe source of the spot count.
        n = rec["barcodes"].shape[0]

        if split == "test":
            keep = np.ones(n, dtype=bool)
        else:
            train_mask, val_mask = make_train_val_mask(
                n, spec.library_id, val_frac=val_frac, seed=seed
            )
            keep = train_mask if split == "train" else val_mask

        self.library_id = spec.library_id
        self.has_joint_sample = has_joint
        self.has_protein_sample = has_protein
        self.has_rna_sample = has_rna
        self._barcodes: list[str] = rec["barcodes"][keep].tolist()
        # One data-driven row per modality (``_MODALITY_FIELDS``) replaces the
        # former three copy-pasted real-or-zero-placeholder blocks; each builds
        # its std / raw / has_<name> tensors and ``__getitem__`` just indexes
        # whatever lands here, so a new modality needs no edit below.
        self._fields: dict[str, torch.Tensor] = {}
        # Sample-constant per-feature presence masks, stored once as (dim,) rows
        # and shared across every spot (see _build_modality_tensors).
        self._const_fields: dict[str, torch.Tensor] = {}
        for mod in _MODALITY_FIELDS:
            per_spot, const = _build_modality_tensors(
                mod,
                rec,
                stats,
                has=mod.name in spec.modalities,
                keep=keep,
                library_id=spec.library_id,
            )
            self._fields.update(per_spot)
            self._const_fields.update(const)

        # --- RNA: sparse raw counts, standardized on device ------------------
        # Keep raw counts as a CSR matrix (counts are genuinely sparse) instead
        # of two dense (n_keep, n_genes) float32 arrays (raw + std). __getitem__
        # densifies one row on access; the model log1p-z-scores it on device. The
        # per-gene presence mask is sample-constant (one (n_genes,) row shared by
        # every spot), and has_rna is per-spot like the other modalities.
        n_keep = len(self._barcodes)
        self._n_genes = int(stats.n_genes)
        self._rna_zero_row = np.zeros(self._n_genes, dtype=np.float32)
        if has_rna:
            rna_present = np.asarray(rec["rna_present"], dtype=bool)
            self._rna_raw_csr = scipy.sparse.csr_matrix(
                np.asarray(rec["rna"])[keep].astype(np.float32)
            )
        else:
            # Absent flow → zero placeholder counts + nothing observed. The model
            # / eval skip every loss + metric sourced from or targeting RNA via
            # has_rna, so these zeros are never scored.
            rna_present = np.zeros(self._n_genes, dtype=bool)
            self._rna_raw_csr = None
        self._fields["has_rna"] = torch.full((n_keep,), bool(has_rna), dtype=torch.bool)
        self._const_fields["rna_feat_mask"] = torch.from_numpy(
            np.ascontiguousarray(rna_present)
        )

        self._sample_id = torch.tensor(
            stats.sample_id_to_int[spec.library_id], dtype=torch.int64
        )

    def __len__(self) -> int:
        return len(self._barcodes)

    def __getitem__(self, i: int) -> dict:
        out: dict = {"barcode": self._barcodes[i], "sample_id": self._sample_id}
        for key, tensor in self._fields.items():
            out[key] = tensor[i]
        # Sample-constant (dim,) masks: same row for every spot; collate_spots
        # stacks them to (B, dim).
        out.update(self._const_fields)
        # RNA raw: densify one sparse row on access (zeros if the flow is absent).
        if self._rna_raw_csr is not None:
            row = self._rna_raw_csr[i].toarray().reshape(-1)
        else:
            row = self._rna_zero_row
        out["rna_raw"] = torch.from_numpy(np.ascontiguousarray(row, dtype=np.float32))
        return out


def build_split(
    split: Literal["train", "val", "test"],
    stats: PreprocStats,
    h5ad_root: Path,
    cache_root: Path,
    library_ids: list,
    seed: int = 1337,
    val_frac: float = 0.10,
) -> ConcatDataset:
    """Build a split Dataset as a ConcatDataset over the given library_ids.

    Convenience wrapper around the explicit-entry ``resolve_sample_specs`` path
    (the config pipeline uses ``discover_train_test_specs`` instead). For
    ``split="train" | "val"`` each library is partitioned by ``val_frac``; for
    ``split="test"`` every spot is kept, no mask is applied. ``library_ids``
    accepts the same string / dict entries as ``resolve_sample_specs``.
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"unknown split {split!r}")
    specs = resolve_sample_specs(h5ad_root, cache_root, library_ids)
    parts = [
        SpotDataset(s, stats, split=split, seed=seed, val_frac=val_frac)
        for s in specs
    ]
    return ConcatDataset(parts)
