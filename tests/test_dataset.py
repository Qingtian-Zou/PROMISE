"""Integration tests over real h5ad data."""

from __future__ import annotations

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from triomics.data import (
    MODALITY_JOINT,
    MODALITY_PROTEIN,
    MODALITY_RNA,
    SampleSpec,
    SpotDataset,
    apply_standardize_rna,
    build_split,
    detect_modalities,
    discover_sample_specs,
    discover_train_test_specs,
    h5ad_has_image,
    make_batch_fields,
    make_train_val_mask,
    read_sample,
)
from triomics.data.dataset import _probe_h5ad
from triomics.train import collate_spots

# Per-sample n_obs over the training pool (Breast + Glio). Tonsil is held out.
_EXPECTED_TRAIN_VAL_TOTAL = 4169 + 5756


def _expected_dtype(s: str) -> torch.dtype:
    return {"float32": torch.float32, "int64": torch.int64, "bool": torch.bool}[s]


def test_split_lengths(stats, h5ad_root, cache_root, train_library_ids):
    train = build_split("train", stats, h5ad_root, cache_root, library_ids=train_library_ids)
    val = build_split("val", stats, h5ad_root, cache_root, library_ids=train_library_ids)
    assert len(train) + len(val) == _EXPECTED_TRAIN_VAL_TOTAL


def test_batch_contract(stats, h5ad_root, cache_root, train_library_ids):
    train = build_split("train", stats, h5ad_root, cache_root, library_ids=train_library_ids)
    loader = DataLoader(train, batch_size=8, shuffle=False, collate_fn=collate_spots)
    batch = next(iter(loader))
    fields = make_batch_fields(stats.n_joint, stats.n_protein, stats.n_genes)
    for name, (dtype_str, shape) in fields.items():
        assert name in batch, f"missing field {name}"
        if dtype_str == "str":
            assert isinstance(batch[name], list) and len(batch[name]) == 8
            assert all(isinstance(x, str) for x in batch[name])
            continue
        t = batch[name]
        assert isinstance(t, torch.Tensor)
        assert t.dtype == _expected_dtype(dtype_str), f"{name} dtype {t.dtype}"
        expected_shape = (8, *shape) if shape else (8,)
        assert tuple(t.shape) == expected_shape, f"{name} shape {tuple(t.shape)}"


def _gather(ds, fields, max_batches=None):
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    bags = {f: [] for f in fields}
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        for f in fields:
            bags[f].append(batch[f])
    return {f: torch.cat(v, dim=0) for f, v in bags.items()}


def test_train_standardization_centered(stats, h5ad_root, cache_root, train_library_ids):
    train = build_split("train", stats, h5ad_root, cache_root, library_ids=train_library_ids)
    bag = _gather(train, ["joint_emb", "protein_std"])
    j = bag["joint_emb"].numpy()
    p = bag["protein_std"].numpy()
    assert np.allclose(j.mean(axis=0), 0.0, atol=5e-2)
    assert np.allclose(j.std(axis=0), 1.0, atol=5e-2)
    assert np.allclose(p.mean(axis=0), 0.0, atol=5e-2)
    assert np.allclose(p.std(axis=0), 1.0, atol=5e-2)


def test_no_nan_anywhere(stats, h5ad_root, cache_root, train_library_ids):
    for split in ("train", "val"):
        ds = build_split(split, stats, h5ad_root, cache_root, library_ids=train_library_ids)
        bag = _gather(ds, ["joint_emb", "protein_raw", "protein_std"])
        for name, t in bag.items():
            assert torch.isfinite(t).all(), f"non-finite values in {split}.{name}"


def test_train_val_disjoint(stats, train_folder, cache_root):
    specs = discover_sample_specs(train_folder, cache_root, role="train")
    for lib, spec in specs.items():
        if lib not in stats.sample_id_to_int:
            continue
        train_ds = SpotDataset(spec, stats, split="train", seed=stats.seed, val_frac=stats.val_frac)
        val_ds = SpotDataset(spec, stats, split="val", seed=stats.seed, val_frac=stats.val_frac)
        assert set(train_ds._barcodes).isdisjoint(set(val_ds._barcodes))


def test_barcode_alignment(stats, train_folder, cache_root):
    specs = discover_sample_specs(train_folder, cache_root, role="train")
    for lib, spec in specs.items():
        if lib not in stats.sample_id_to_int:
            continue
        rec = read_sample(spec.h5ad_path, joint_cache_path=spec.joint_cache_path)
        train_mask, _ = make_train_val_mask(
            rec["joint"].shape[0], lib, val_frac=stats.val_frac, seed=stats.seed
        )
        expected = rec["barcodes"][train_mask].tolist()
        train_ds = SpotDataset(spec, stats, split="train", seed=stats.seed, val_frac=stats.val_frac)
        assert train_ds._barcodes == expected


def test_read_sample_rna_key_matches_docstring(train_specs, gene_vocab):
    """read_sample must keep its docstring and impl in sync.

    The impl always sets rec['rna'] (value is None when gene_vocab is None);
    the docstring must reflect that so callers can rely on a uniform
    ``rec['rna'] is not None`` check rather than ``'rna' in rec``.
    """
    spec = train_specs[0]
    rec_no_vocab = read_sample(
        spec.h5ad_path, joint_cache_path=spec.joint_cache_path, gene_vocab=None
    )
    assert "rna" in rec_no_vocab
    assert rec_no_vocab["rna"] is None

    rec_vocab = read_sample(
        spec.h5ad_path,
        joint_cache_path=spec.joint_cache_path,
        gene_vocab=list(gene_vocab),
    )
    assert rec_vocab["rna"] is not None
    assert rec_vocab["rna"].shape[1] == len(gene_vocab)

    doc = read_sample.__doc__ or ""
    rna_lines = [line for line in doc.splitlines() if "rna" in line.lower() and "None" in line]
    assert rna_lines, (
        "docstring should explicitly say rna is None when gene_vocab is None — "
        f"current docstring: {doc!r}"
    )


def test_protein_raw_integer_valued(stats, h5ad_root, cache_root, train_library_ids):
    train = build_split("train", stats, h5ad_root, cache_root, library_ids=train_library_ids)
    bag = _gather(train, ["protein_raw"])
    p = bag["protein_raw"]
    assert p.dtype == torch.float32
    assert torch.allclose(p, p.round())


def test_has_joint_true_for_default_samples(stats, h5ad_root, cache_root, train_library_ids):
    """Default-modality samples (string entries in config) must yield has_joint=True."""
    train = build_split("train", stats, h5ad_root, cache_root, library_ids=train_library_ids)
    loader = DataLoader(train, batch_size=16, shuffle=False, collate_fn=collate_spots)
    batch = next(iter(loader))
    assert batch["has_joint"].dtype == torch.bool
    assert batch["has_joint"].all()


def test_rna_raw_finite_and_shape(stats, h5ad_root, cache_root, train_library_ids):
    train = build_split("train", stats, h5ad_root, cache_root, library_ids=train_library_ids)
    bag = _gather(train, ["rna_raw"])
    r = bag["rna_raw"]
    assert r.dtype == torch.float32
    assert r.shape[1] == stats.n_genes
    assert torch.isfinite(r).all()


def test_ondevice_rna_standardization_matches_numpy(stats, train_folder, cache_root):
    """The on-device std the model computes equals the old dense numpy path.

    RNA is no longer standardized in the dataset; ``TriOmicsFM.compute_step``
    does ``(log1p(rna_raw) - rna_mu) / rna_sigma * rna_feat_mask`` on device. This
    guards parity with ``apply_standardize_rna`` (the pre-change behavior).
    """
    specs = discover_sample_specs(train_folder, cache_root, role="train")
    spec = next(s for lib, s in specs.items() if lib in stats.sample_id_to_int)
    ds = SpotDataset(spec, stats, split="train", seed=stats.seed, val_frac=stats.val_frac)
    loader = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate_spots)
    batch = next(iter(loader))
    raw, mask = batch["rna_raw"], batch["rna_feat_mask"]

    mu = torch.from_numpy(stats.rna_mu)
    sigma = torch.from_numpy(stats.rna_sigma)
    ondevice = (torch.log1p(raw) - mu) / sigma * mask.to(torch.float32)
    # mask is sample-constant, so mask[0] is the per-sample present vector.
    reference = apply_standardize_rna(raw.numpy(), stats, mask[0].numpy())
    assert np.allclose(ondevice.numpy(), reference, atol=1e-5)


def test_joint_less_sample_zeros_and_has_joint_false(stats, train_folder, cache_root):
    """A SampleSpec marked modalities=[rna, protein] yields zero joint_emb + has_joint=False."""
    specs = discover_sample_specs(train_folder, cache_root, role="train")
    breast = specs["Human_Breast_Cancer_Visium_RNA-Protein-IF"]
    joint_less_spec = SampleSpec(
        library_id=breast.library_id,
        h5ad_path=breast.h5ad_path,
        joint_cache_path=breast.joint_cache_path,
        modalities=frozenset({MODALITY_RNA, MODALITY_PROTEIN}),
    )
    ds = SpotDataset(joint_less_spec, stats, split="train", seed=stats.seed, val_frac=stats.val_frac)
    assert len(ds) > 0
    item = ds[0]
    assert item["has_joint"].dtype == torch.bool
    assert bool(item["has_joint"]) is False
    assert torch.allclose(item["joint_emb"], torch.zeros_like(item["joint_emb"]))
    # Protein + RNA still come from the underlying h5ad, so they should be non-trivial.
    assert torch.isfinite(item["protein_std"]).all()
    assert torch.isfinite(item["rna_raw"]).all()


def test_collate_stacks_has_joint_bool(stats, h5ad_root, cache_root, train_library_ids):
    train = build_split("train", stats, h5ad_root, cache_root, library_ids=train_library_ids)
    loader = DataLoader(train, batch_size=4, shuffle=False, collate_fn=collate_spots)
    batch = next(iter(loader))
    assert batch["has_joint"].shape == (4,)
    assert batch["has_joint"].dtype == torch.bool


def test_sample_id_values(stats, h5ad_root, cache_root, train_library_ids):
    train = build_split("train", stats, h5ad_root, cache_root, library_ids=train_library_ids)
    bag = _gather(train, ["sample_id"])
    seen = set(bag["sample_id"].tolist())
    assert seen == {stats.sample_id_to_int[lib] for lib in train_library_ids}


def test_split_assertion_on_stats_mismatch(stats, train_folder, cache_root):
    specs = discover_sample_specs(train_folder, cache_root, role="train")
    breast = specs["Human_Breast_Cancer_Visium_RNA-Protein-IF"]
    with pytest.raises(ValueError):
        SpotDataset(breast, stats, split="train", seed=stats.seed + 1, val_frac=stats.val_frac)
    with pytest.raises(ValueError):
        SpotDataset(breast, stats, split="train", seed=stats.seed, val_frac=stats.val_frac + 0.01)


def test_resolve_sample_specs_raises_on_missing_joint_cache(
    h5ad_root, train_library_ids, tmp_path
):
    """Missing joint.npz must error with a message naming the compute script."""
    from triomics.data import resolve_sample_specs

    empty_cache = tmp_path / "empty_cache"
    with pytest.raises(FileNotFoundError, match="compute_joint_embeddings"):
        resolve_sample_specs(h5ad_root, empty_cache, train_library_ids)


# --- modality detection + folder discovery (synthetic, no real data) ---------


def _write_tiny_h5ad(
    path,
    *,
    n_obs: int = 6,
    n_genes: int = 5,
    with_protein: bool = True,
    n_protein: int = 4,
    has_image: bool = False,
    library_id: str | None = None,
):
    """Minimal h5ad good enough for modality detection (zeros, no real signal)."""
    library_id = library_id or path.stem
    X = np.zeros((n_obs, n_genes), dtype=np.float32)
    obs = pd.DataFrame(index=[f"{library_id}_BC{i}" for i in range(n_obs)])
    var = pd.DataFrame(index=[f"G{i}" for i in range(n_genes)])
    adata = ad.AnnData(X=X, obs=obs, var=var)
    if with_protein:
        adata.obsm["protein"] = np.zeros((n_obs, n_protein), dtype=np.float32)
    adata.uns["library_id"] = library_id
    adata.uns["has_image"] = bool(has_image)
    adata.write_h5ad(path)


def _write_joint_cache(cache_root, lib: str, *, n_obs: int = 6, dim: int = 8) -> None:
    d = cache_root / lib
    d.mkdir(parents=True, exist_ok=True)
    barcodes = np.array([f"{lib}_BC{i}" for i in range(n_obs)])
    np.savez(d / "joint.npz", embeddings=np.zeros((n_obs, dim), np.float32), barcodes=barcodes)


def test_detect_modalities_full(tmp_path):
    h = tmp_path / "Full.h5ad"
    _write_tiny_h5ad(h, with_protein=True, has_image=True)
    cache = tmp_path / "cache"
    _write_joint_cache(cache, "Full")
    mods = detect_modalities(h, cache / "Full" / "joint.npz")
    assert mods == frozenset({MODALITY_RNA, MODALITY_PROTEIN, MODALITY_JOINT})


def test_detect_modalities_rna_protein_no_cache_no_image(tmp_path):
    h = tmp_path / "RP.h5ad"
    _write_tiny_h5ad(h, with_protein=True, has_image=False)
    mods = detect_modalities(h, tmp_path / "missing" / "joint.npz")
    assert mods == frozenset({MODALITY_RNA, MODALITY_PROTEIN})


def test_h5ad_has_image_flag(tmp_path):
    _write_tiny_h5ad(tmp_path / "Img.h5ad", has_image=True)
    _write_tiny_h5ad(tmp_path / "NoImg.h5ad", has_image=False)
    assert h5ad_has_image(tmp_path / "Img.h5ad", "Img") is True
    assert h5ad_has_image(tmp_path / "NoImg.h5ad", "NoImg") is False


# ---------------------------------------------------------------------------
# var/_index encoding regression tests (anndata breaking change, 0.12):
# newer anndata writes dataframe string indices as a "nullable-string-array"
# h5py GROUP (`values` + `mask` datasets) instead of a single object-dtype
# Dataset. _probe_h5ad must accept BOTH encodings regardless of the anndata
# version installed, so each test rewrites the freshly written file into the
# other encoding with raw h5py before probing.
# ---------------------------------------------------------------------------


def _var_index_name(var: h5py.Group) -> str:
    name = var.attrs.get("_index", "_index")
    return name.decode() if isinstance(name, bytes) else name


def _rewrite_var_index_dataset_as_group(path) -> None:
    """Rewrite a legacy object-Dataset ``var/_index`` into the anndata>=0.12
    nullable-string Group form (``values`` + ``mask``)."""
    with h5py.File(path, "a") as f:
        var = f["var"]
        name = _var_index_name(var)
        obj = var[name]
        if isinstance(obj, h5py.Group):
            return  # already the Group encoding (newer anndata wrote it)
        values = [v.decode() if isinstance(v, bytes) else str(v) for v in obj[()]]
        del var[name]
        grp = var.create_group(name)
        grp.create_dataset(
            "values",
            data=np.asarray(values, dtype=object),
            dtype=h5py.string_dtype(encoding="utf-8"),
        )
        grp.create_dataset("mask", data=np.zeros(len(values), dtype=bool))


def _rewrite_var_index_group_as_dataset(path) -> None:
    """Rewrite an anndata>=0.12 nullable-string Group ``var/_index`` back into
    the legacy single object-Dataset form."""
    with h5py.File(path, "a") as f:
        var = f["var"]
        name = _var_index_name(var)
        obj = var[name]
        if isinstance(obj, h5py.Dataset):
            return  # already the Dataset encoding (older anndata wrote it)
        values = [v.decode() if isinstance(v, bytes) else str(v) for v in obj["values"][()]]
        del var[name]
        var.create_dataset(
            name,
            data=np.asarray(values, dtype=object),
            dtype=h5py.string_dtype(encoding="utf-8"),
        )


def test_probe_accepts_legacy_var_index_dataset(tmp_path):
    h = tmp_path / "Legacy.h5ad"
    _write_tiny_h5ad(h, with_protein=True)
    _rewrite_var_index_group_as_dataset(h)
    probe = _probe_h5ad(h, "Legacy")
    assert probe.has_rna is True


def test_probe_accepts_nullable_group_var_index(tmp_path):
    h = tmp_path / "Nullable.h5ad"
    _write_tiny_h5ad(h, with_protein=True)
    _rewrite_var_index_dataset_as_group(h)
    probe = _probe_h5ad(h, "Nullable")
    assert probe.has_rna is True


def test_probe_empty_nullable_group_var_index(tmp_path):
    h = tmp_path / "EmptyNullable.h5ad"
    _write_tiny_h5ad(h, with_protein=True, n_genes=0)
    _rewrite_var_index_dataset_as_group(h)
    probe = _probe_h5ad(h, "EmptyNullable")
    assert probe.has_rna is False


def test_discover_with_nullable_group_index(tmp_path):
    """End-to-end regression: discovery must see RNA in a sample whose var
    index uses the anndata>=0.12 Group encoding (the pre-fix failure mode was
    'TRAIN samples must have both rna and protein')."""
    train = tmp_path / "train"
    train.mkdir()
    _write_tiny_h5ad(train / "Nullable.h5ad", with_protein=True, has_image=False)
    _rewrite_var_index_dataset_as_group(train / "Nullable.h5ad")
    train_specs, _ = discover_train_test_specs(train, None, tmp_path / "cache")
    assert train_specs[0].modalities == frozenset({MODALITY_RNA, MODALITY_PROTEIN})


def test_discover_image_without_cache_raises(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    _write_tiny_h5ad(train / "ImgNoCache.h5ad", with_protein=True, has_image=True)
    with pytest.raises(FileNotFoundError, match="compute_joint_embeddings"):
        discover_train_test_specs(train, None, tmp_path / "cache")


def test_discover_train_requires_rna_and_protein(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    _write_tiny_h5ad(train / "RnaOnly.h5ad", with_protein=False, has_image=False)
    with pytest.raises(ValueError, match="both rna and protein"):
        discover_train_test_specs(train, None, tmp_path / "cache")


def test_discover_test_allows_protein_or_rna(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    _write_tiny_h5ad(train / "Tr.h5ad", with_protein=True, has_image=False)
    test = tmp_path / "test"
    test.mkdir()
    _write_tiny_h5ad(test / "RnaOnly.h5ad", with_protein=False, has_image=False)
    _write_tiny_h5ad(test / "ProtOnly.h5ad", with_protein=True, n_genes=0, has_image=False)
    _, test_specs = discover_train_test_specs(train, test, tmp_path / "cache")
    by_lib = {s.library_id: s.modalities for s in test_specs}
    assert by_lib["RnaOnly"] == frozenset({MODALITY_RNA})
    assert by_lib["ProtOnly"] == frozenset({MODALITY_PROTEIN})


def test_modality_overrides_restricts(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    _write_tiny_h5ad(train / "Full.h5ad", with_protein=True, has_image=True)
    cache = tmp_path / "cache"
    _write_joint_cache(cache, "Full")
    train_specs, _ = discover_train_test_specs(
        train, None, cache, {"Full": ["rna", "protein"]}
    )
    assert train_specs[0].modalities == frozenset({MODALITY_RNA, MODALITY_PROTEIN})


def test_modality_overrides_drop_joint_skips_image_rule(tmp_path):
    """Dropping 'joint' via override opts out of the joint flow, so an
    image-bearing sample with no joint.npz must NOT raise the missing-cache error."""
    train = tmp_path / "train"
    train.mkdir()
    _write_tiny_h5ad(train / "Img.h5ad", with_protein=True, has_image=True)
    # No joint cache written.
    train_specs, _ = discover_train_test_specs(
        train, None, tmp_path / "cache", {"Img": ["rna", "protein"]}
    )
    assert train_specs[0].modalities == frozenset({MODALITY_RNA, MODALITY_PROTEIN})


def test_modality_overrides_rejects_impossible(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    _write_tiny_h5ad(train / "RP.h5ad", with_protein=True, has_image=False)
    with pytest.raises(ValueError, match="restrict"):
        discover_train_test_specs(
            train, None, tmp_path / "cache", {"RP": ["rna", "protein", "joint"]}
        )


def test_discover_overlap_raises(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    test = tmp_path / "test"
    test.mkdir()
    _write_tiny_h5ad(train / "Dup.h5ad", with_protein=True, has_image=False)
    _write_tiny_h5ad(test / "Dup.h5ad", with_protein=True, has_image=False)
    with pytest.raises(ValueError, match="both train_folder and test_folder"):
        discover_train_test_specs(train, test, tmp_path / "cache")


def test_discover_test_folder_optional(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    _write_tiny_h5ad(train / "Tr.h5ad", with_protein=True, has_image=False)
    train_specs, test_specs = discover_train_test_specs(
        train, tmp_path / "nonexistent", tmp_path / "cache"
    )
    assert len(train_specs) == 1
    assert test_specs == []


def test_discover_train_empty_raises(tmp_path):
    empty = tmp_path / "train"
    empty.mkdir()
    with pytest.raises(ValueError, match="no .h5ad"):
        discover_train_test_specs(empty, None, tmp_path / "cache")
