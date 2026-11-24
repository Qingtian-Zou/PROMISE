"""Smoke tests for triomics.eval — Evaluator + retrieval + checkpoint plumbing."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import torch
from torch.utils.data import ConcatDataset, DataLoader, Subset

from triomics.data import (
    MODALITY_JOINT,
    MODALITY_PROTEIN,
    MODALITY_RNA,
    PreprocStats,
    SampleSpec,
    SpotDataset,
    discover_sample_specs,
)
from triomics.eval import (
    Evaluator,
    _per_channel_pearson,
    _per_spot_cosine,
    _per_spot_pearson,
    _recon_block,
    _retrieval_metrics,
    build_evaluator_from_config,
    format_summary_lines,
    write_outputs,
)
from triomics.models import TriOmicsFM
from triomics.models.triomics_fm import LossWeights
from triomics.train import collate_spots


_STEP_MODES = ("joint", "drop_ri", "drop_p", "drop_r")
_RECON_DIRECTIONS = (
    "r_from_ri", "r_from_p", "r_from_r",
    "p_from_ri", "p_from_p", "p_from_r",
)
_RETRIEVAL_PAIRS = ("ri_p", "ri_r", "p_r")


# --- Retrieval primitive ----------------------------------------------------


def test_retrieval_perfect_alignment():
    torch.manual_seed(0)
    n, d = 8, 4
    a = torch.nn.functional.normalize(torch.randn(n, d), dim=-1)
    # Perfect alignment: b == a. Diagonals are the unique maxima.
    metrics = _retrieval_metrics(a, a)
    assert metrics["n"] == n
    assert metrics["r_at_1"] == pytest.approx(1.0)
    assert metrics["r_at_5"] == pytest.approx(1.0)
    assert metrics["median_rank"] == pytest.approx(1.0)
    assert metrics["mean_diag_cos"] == pytest.approx(1.0, rel=1e-5)


def test_retrieval_nan_when_too_few_spots():
    a = torch.nn.functional.normalize(torch.randn(1, 4), dim=-1)
    metrics = _retrieval_metrics(a, a)
    assert metrics["n"] == 1
    assert np.isnan(metrics["r_at_1"])
    assert np.isnan(metrics["mean_diag_cos"])


def test_retrieval_recall_within_bounds_random():
    torch.manual_seed(0)
    a = torch.nn.functional.normalize(torch.randn(20, 8), dim=-1)
    b = torch.nn.functional.normalize(torch.randn(20, 8), dim=-1)
    m = _retrieval_metrics(a, b)
    assert 0.0 <= m["r_at_1"] <= 1.0
    assert 0.0 <= m["r_at_5"] <= 1.0
    assert m["r_at_5"] >= m["r_at_1"]
    assert m["r_at_10"] >= m["r_at_5"]
    assert m["median_rank"] >= 1


# --- Recon helpers ----------------------------------------------------------


def test_recon_perfect_prediction():
    torch.manual_seed(0)
    y = torch.randn(20, 8)
    block = _recon_block(y, y)
    assert block["mean_spot_pearson"] == pytest.approx(1.0, abs=1e-5)
    assert block["median_spot_pearson"] == pytest.approx(1.0, abs=1e-5)
    assert block["mean_channel_pearson"] == pytest.approx(1.0, abs=1e-5)
    assert block["mean_spot_cosine"] == pytest.approx(1.0, abs=1e-5)


def test_recon_negated_prediction_gives_neg_one():
    torch.manual_seed(0)
    y = torch.randn(20, 8)
    block = _recon_block(y, -y)
    assert block["mean_spot_pearson"] == pytest.approx(-1.0, abs=1e-5)
    assert block["mean_channel_pearson"] == pytest.approx(-1.0, abs=1e-5)
    assert block["mean_spot_cosine"] == pytest.approx(-1.0, abs=1e-5)


def test_recon_constant_row_nan_safe():
    """A row with zero variance -> NaN Pearson, doesn't pollute the mean."""
    y_true = torch.tensor([[1.0, 1.0, 1.0],  # constant row -> NaN
                           [0.0, 1.0, 2.0],
                           [2.0, 1.0, 0.0]])
    y_pred = torch.tensor([[0.5, 0.5, 0.5],
                           [0.0, 1.0, 2.0],
                           [0.0, 1.0, 2.0]])
    spot_r = _per_spot_pearson(y_true, y_pred)
    assert torch.isnan(spot_r[0]), "constant true row should be NaN"
    assert spot_r[1] == pytest.approx(1.0, abs=1e-5)
    assert spot_r[2] == pytest.approx(-1.0, abs=1e-5)
    # mean ignores NaN: (1 + -1) / 2 = 0
    block = _recon_block(y_true, y_pred)
    assert block["mean_spot_pearson"] == pytest.approx(0.0, abs=1e-5)


# --- End-to-end evaluator on real data --------------------------------------


def _breast_only_folder(h5ad_root: Path, base: Path) -> Path:
    """An isolated train folder holding just the Breast Cancer h5ad."""
    import os
    import shutil

    d = base / "breast_train"
    d.mkdir(exist_ok=True)
    lib = "Human_Breast_Cancer_Visium_RNA-Protein-IF"
    src, dst = h5ad_root / f"{lib}.h5ad", d / f"{lib}.h5ad"
    if not dst.exists():
        try:
            os.symlink(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    return d


def _make_breast_only_cfg(train_folder: Path, cache_root: Path) -> dict:
    return {
        "model": {"D": 64, "enc_p_hidden": [64, 64], "enc_r_hidden": [64, 64],
                  "dec_r_hidden": 64, "dec_p_hidden": 64},
        "loss": {"lambda_R_NB": 1.0, "lambda_P_NB": 1.0, "lambda_align": 0.5,
                 "tau_init": 0.07, "theta_min": 1e-4},
        "train": {"optimizer": "adamw", "lr": 1e-3, "weight_decay": 1e-4,
                  "betas": [0.9, 0.999], "batch_size": 32, "epochs": 1,
                  "num_workers": 0, "grad_clip_norm": 1.0,
                  "modality_dropout_p": 0.30, "seed": 1337,
                  "val_every_epochs": 1, "log_every_steps": 50},
        "data": {"train_folder": str(train_folder),
                 "test_folder": None,
                 "embeddings_cache_root": str(cache_root),
                 "stats_path": "<filled-in-by-test>",
                 "val_frac": 0.10,
                 "modality_overrides": {}},
        "run": {"out_dir": "<filled-in-by-test>", "ckpt_every_epochs": 0},
    }


def _make_model(stats: PreprocStats, D: int = 64) -> TriOmicsFM:
    return TriOmicsFM(
        D=D, n_joint=stats.n_joint, n_protein=stats.n_protein, n_genes=stats.n_genes,
        enc_p_hidden=(64, 64), enc_r_hidden=(64, 64),
        dec_r_hidden=64, dec_p_hidden=64,
        loss_weights=LossWeights(),
    )


def _save_fake_ckpt(model: TriOmicsFM, cfg: dict, ckpt_path: Path) -> None:
    """Mirror Trainer.save_checkpoint's dict layout."""
    torch.save(
        {
            "epoch": 1,
            "model_state": model.state_dict(),
            "optimizer_state": {},
            "val_total": 0.0,
            "config": cfg,
        },
        ckpt_path,
    )


def test_evaluator_run_real_data(train_specs, stats: PreprocStats, tmp_path: Path):
    """End-to-end: build a tiny model, save its state, evaluate on Breast Cancer."""
    breast = [s for s in train_specs if "Breast" in s.library_id]
    assert breast, "fixture must include Breast Cancer spec"

    val_ds = SpotDataset(breast[0], stats, split="val", seed=1337, val_frac=0.10)
    loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate_spots)

    model = _make_model(stats)
    ckpt_path = tmp_path / "ckpt.pt"
    _save_fake_ckpt(model, cfg={"placeholder": True}, ckpt_path=ckpt_path)

    out_dir = tmp_path / "eval"
    evaluator = Evaluator(
        model=model,
        loader=loader,
        cfg={"placeholder": True},
        out_dir=out_dir,
        ckpt_path=ckpt_path,
        ckpt_epoch=1,
        ckpt_val_total=0.0,
        split="val",
        dump_embeddings=False,
        sample_id_to_int=stats.sample_id_to_int,
    )
    result = evaluator.run()

    # Pooled losses finite for each step mode.
    for mode in _STEP_MODES:
        m = result.pooled[mode]
        assert np.isfinite(m["total"]), f"{mode} total not finite"
        assert np.isfinite(m["recon_r"]), f"{mode} recon_r not finite"
        assert np.isfinite(m["nb"]), f"{mode} nb not finite"

    # Retrieval block exists under joint and contains every pair.
    retrieval = result.pooled["joint"]["retrieval"]
    assert set(retrieval) == set(_RETRIEVAL_PAIRS)
    for pair in _RETRIEVAL_PAIRS:
        b = retrieval[pair]
        assert b["n"] == len(val_ds), f"{pair} n mismatch"
        assert 0.0 <= b["r_at_1"] <= 1.0
        assert b["r_at_10"] >= b["r_at_1"]
        assert b["median_rank"] >= 1

    # Reconstruction block exists with six directions and finite metrics in [-1, 1].
    recon = result.pooled["joint"]["recon"]
    assert set(recon) == set(_RECON_DIRECTIONS)
    for direction, block in recon.items():
        assert block["n_spots"] == len(val_ds), f"{direction} n_spots mismatch"
        for key in ("mean_spot_pearson", "median_spot_pearson",
                    "mean_channel_pearson", "median_channel_pearson",
                    "mean_spot_cosine"):
            v = block[key]
            assert np.isfinite(v), f"{direction}.{key} not finite"
            assert -1.0 - 1e-5 <= v <= 1.0 + 1e-5, f"{direction}.{key}={v} out of [-1, 1]"

    # Per-sample breakdown contains exactly the single library we used.
    assert set(result.per_sample) == {"Human_Breast_Cancer_Visium_RNA-Protein-IF"}
    assert result.meta["n_spots_total"] == len(val_ds)
    # Per-sample joint also carries a recon block.
    assert "recon" in result.per_sample["Human_Breast_Cancer_Visium_RNA-Protein-IF"]["joint"]

    # write_outputs writes a parseable summary.json + a non-empty eval.log.
    write_outputs(result, out_dir)
    payload = json.loads((out_dir / "summary.json").read_text())
    assert "pooled" in payload and "per_sample" in payload and "meta" in payload
    assert (out_dir / "eval.log").read_text().strip().count("\n") > 0
    assert format_summary_lines(result)  # non-empty


def test_evaluator_dump_embeddings_h5ad(train_specs, stats: PreprocStats, tmp_path: Path):
    breast = [s for s in train_specs if "Breast" in s.library_id]
    assert breast
    val_ds = SpotDataset(breast[0], stats, split="val", seed=1337, val_frac=0.10)
    loader = DataLoader(val_ds, batch_size=32, shuffle=False, collate_fn=collate_spots)

    D = 64
    model = _make_model(stats, D=D)
    out_dir = tmp_path / "eval"
    evaluator = Evaluator(
        model=model,
        loader=loader,
        cfg={"placeholder": True},
        out_dir=out_dir,
        ckpt_path=tmp_path / "ckpt.pt",
        ckpt_epoch=None,
        ckpt_val_total=None,
        split="val",
        dump_embeddings=True,
        sample_id_to_int=stats.sample_id_to_int,
    )
    evaluator.run()

    import anndata as ad

    emb_path = out_dir / "embeddings.h5ad"
    assert emb_path.exists()
    adata = ad.read_h5ad(emb_path)
    assert adata.n_obs == len(val_ds)
    assert adata.X.shape == (len(val_ds), D)
    for key in ("z_ri", "z_p", "z_r", "zhat_ri", "zhat_p", "zhat_r"):
        assert key in adata.obsm, f"{key} missing from obsm"
        assert adata.obsm[key].shape == (len(val_ds), D)
    assert set(adata.obs["library_id"].unique()) == {"Human_Breast_Cancer_Visium_RNA-Protein-IF"}
    assert adata.obs["has_joint"].all()


def test_build_evaluator_from_config_loads_ckpt(
    train_specs, stats: PreprocStats, h5ad_root: Path, cache_root: Path, tmp_path: Path
):
    """build_evaluator_from_config loads model_state from a Trainer-shaped ckpt."""
    cfg = _make_breast_only_cfg(_breast_only_folder(h5ad_root, tmp_path), cache_root)
    # Save stats so PreprocStats.load can read them.
    stats_path = tmp_path / "stats.npz"
    stats.save(stats_path)
    cfg["data"]["stats_path"] = str(stats_path)
    cfg["run"]["out_dir"] = str(tmp_path / "run")

    model = TriOmicsFM(
        D=cfg["model"]["D"],
        n_joint=stats.n_joint,
        n_protein=stats.n_protein,
        n_genes=stats.n_genes,
        enc_p_hidden=tuple(cfg["model"]["enc_p_hidden"]),
        enc_r_hidden=tuple(cfg["model"]["enc_r_hidden"]),
        dec_r_hidden=cfg["model"]["dec_r_hidden"],
        dec_p_hidden=cfg["model"]["dec_p_hidden"],
        loss_weights=LossWeights(),
    )
    ckpt_path = tmp_path / "ckpt.pt"
    _save_fake_ckpt(model, cfg, ckpt_path)

    out_dir = tmp_path / "eval"
    evaluator = build_evaluator_from_config(
        cfg, ckpt_path=ckpt_path, out_dir=out_dir, split="val",
        dump_embeddings=False, batch_size=32,
    )
    result = evaluator.run()
    assert result.meta["ckpt_path"] == str(ckpt_path)
    assert result.meta["ckpt_epoch"] == 1
    assert result.meta["split"] == "val"
    assert result.meta["n_spots_total"] > 0


def test_evaluator_handles_mixed_joint_and_joint_less_batches(
    stats: PreprocStats, train_folder: Path, cache_root: Path, tmp_path: Path
):
    """Mixing has_joint=True and has_joint=False batches must not crash _build_result.

    Regression: when a batch is entirely has_joint=False, compute_step used to
    short-circuit use_ri=False so intermediates.r_from_ri / zhat_ri were None
    for that batch. _maybe_cat dropped the Nones, leaving the pooled RI
    tensors shorter than has_joint_all, which then raised IndexError on
    r_from_ri_all[ri_mask].
    """
    specs = discover_sample_specs(train_folder, cache_root, role="train")
    breast = specs["Human_Breast_Cancer_Visium_RNA-Protein-IF"]

    joint_ds = SpotDataset(
        breast, stats, split="train", seed=stats.seed, val_frac=stats.val_frac
    )
    joint_less_spec = SampleSpec(
        library_id=breast.library_id,
        h5ad_path=breast.h5ad_path,
        joint_cache_path=breast.joint_cache_path,
        modalities=frozenset({MODALITY_RNA, MODALITY_PROTEIN}),
    )
    joint_less_ds = SpotDataset(
        joint_less_spec, stats, split="train", seed=stats.seed, val_frac=stats.val_frac
    )

    # Subset + batch_size=n_each ⇒ batch 0 is all has_joint=True, batch 1 is
    # all has_joint=False. No mixed batch (DataLoader with shuffle=False).
    n_each = 8
    ds = ConcatDataset([
        Subset(joint_ds, list(range(n_each))),
        Subset(joint_less_ds, list(range(n_each))),
    ])
    loader = DataLoader(ds, batch_size=n_each, shuffle=False, collate_fn=collate_spots)

    model = _make_model(stats)
    evaluator = Evaluator(
        model=model, loader=loader, cfg={},
        out_dir=tmp_path / "eval", ckpt_path=tmp_path / "ckpt.pt",
        ckpt_epoch=None, ckpt_val_total=None, split="train",
        dump_embeddings=False, sample_id_to_int=stats.sample_id_to_int,
    )
    result = evaluator.run()

    recon = result.pooled["joint"]["recon"]
    assert "r_from_ri" in recon
    # RI-sourced recon aggregates only the n_each has_joint=True spots.
    assert recon["r_from_ri"]["n_spots"] == n_each
    # Fully-observed (R<-R) sees all 2*n_each rows.
    assert recon["r_from_r"]["n_spots"] == 2 * n_each

    retrieval = result.pooled["joint"]["retrieval"]
    assert "ri_p" in retrieval and retrieval["ri_p"]["n"] == n_each
    assert "p_r" in retrieval and retrieval["p_r"]["n"] == 2 * n_each


def test_evaluator_handles_protein_less_test_sample(
    stats: PreprocStats, train_folder: Path, cache_root: Path, tmp_path: Path
):
    """A test sample lacking protein must evaluate without crashing: protein-target
    recon / protein-bearing retrieval self-skip (n_spots 0 / n 0), RNA + joint
    directions stay populated.
    """
    specs = discover_sample_specs(train_folder, cache_root, role="train")
    breast = specs["Human_Breast_Cancer_Visium_RNA-Protein-IF"]
    rna_joint_spec = SampleSpec(
        library_id=breast.library_id,
        h5ad_path=breast.h5ad_path,
        joint_cache_path=breast.joint_cache_path,
        modalities=frozenset({MODALITY_RNA, MODALITY_JOINT}),  # no protein
    )
    n = 16
    ds = SpotDataset(rna_joint_spec, stats, split="test")
    loader = DataLoader(
        Subset(ds, list(range(n))), batch_size=n, shuffle=False, collate_fn=collate_spots
    )
    model = _make_model(stats)
    evaluator = Evaluator(
        model=model, loader=loader, cfg={},
        out_dir=tmp_path / "eval", ckpt_path=tmp_path / "ckpt.pt",
        ckpt_epoch=None, ckpt_val_total=None, split="test",
        dump_embeddings=False, sample_id_to_int=stats.sample_id_to_int,
    )
    result = evaluator.run()

    recon = result.pooled["joint"]["recon"]
    # Protein-target directions have no qualifying spots (has_protein all False).
    assert recon["p_from_p"]["n_spots"] == 0
    assert recon["p_from_r"]["n_spots"] == 0
    assert recon["p_from_ri"]["n_spots"] == 0
    # RNA-target directions stay populated (rna + joint present).
    assert recon["r_from_r"]["n_spots"] == n
    assert recon["r_from_ri"]["n_spots"] == n

    retrieval = result.pooled["joint"]["retrieval"]
    # Protein-bearing pairs self-skip; the RI<->R pair survives.
    assert retrieval["p_r"]["n"] == 0
    assert retrieval["ri_p"]["n"] == 0
    assert retrieval["ri_r"]["n"] == n


def test_dump_embeddings_masks_joint_sourced_rows_for_joint_less_spots(
    stats: PreprocStats, train_folder: Path, cache_root: Path, tmp_path: Path
):
    """has_joint=False rows in obsm['z_ri'] / obsm['zhat_ri'] must be NaN-filled
    so downstream consumers don't confuse zero-input encoder output with real
    embeddings.
    """
    specs = discover_sample_specs(train_folder, cache_root, role="train")
    breast = specs["Human_Breast_Cancer_Visium_RNA-Protein-IF"]

    joint_ds = SpotDataset(
        breast, stats, split="train", seed=stats.seed, val_frac=stats.val_frac
    )
    joint_less_spec = SampleSpec(
        library_id=breast.library_id,
        h5ad_path=breast.h5ad_path,
        joint_cache_path=breast.joint_cache_path,
        modalities=frozenset({MODALITY_RNA, MODALITY_PROTEIN}),
    )
    joint_less_ds = SpotDataset(
        joint_less_spec, stats, split="train", seed=stats.seed, val_frac=stats.val_frac
    )
    n_each = 6
    ds = ConcatDataset([
        Subset(joint_ds, list(range(n_each))),
        Subset(joint_less_ds, list(range(n_each))),
    ])
    loader = DataLoader(ds, batch_size=n_each, shuffle=False, collate_fn=collate_spots)

    model = _make_model(stats)
    out_dir = tmp_path / "eval"
    evaluator = Evaluator(
        model=model, loader=loader, cfg={},
        out_dir=out_dir, ckpt_path=tmp_path / "ckpt.pt",
        ckpt_epoch=None, ckpt_val_total=None, split="train",
        dump_embeddings=True, sample_id_to_int=stats.sample_id_to_int,
    )
    evaluator.run()

    adata = ad.read_h5ad(out_dir / "embeddings.h5ad")
    has_joint = adata.obs["has_joint"].to_numpy().astype(bool)
    assert has_joint.sum() == n_each
    for key in ("z_ri", "zhat_ri"):
        arr = adata.obsm[key]
        assert np.all(np.isnan(arr[~has_joint])), f"{key} should be NaN for has_joint=False rows"
        assert np.all(np.isfinite(arr[has_joint])), f"{key} should be finite for has_joint=True rows"
    for key in ("z_p", "z_r", "zhat_p", "zhat_r"):
        arr = adata.obsm[key]
        assert np.all(np.isfinite(arr)), f"{key} should be finite for every spot"


def test_build_evaluator_rejects_raw_state_dict(
    tmp_path: Path, h5ad_root: Path, cache_root: Path, stats: PreprocStats
):
    cfg = _make_breast_only_cfg(_breast_only_folder(h5ad_root, tmp_path), cache_root)
    stats_path = tmp_path / "stats.npz"
    stats.save(stats_path)
    cfg["data"]["stats_path"] = str(stats_path)
    cfg["run"]["out_dir"] = str(tmp_path / "run")

    model = TriOmicsFM(
        D=cfg["model"]["D"],
        n_joint=stats.n_joint,
        n_protein=stats.n_protein,
        n_genes=stats.n_genes,
        enc_p_hidden=tuple(cfg["model"]["enc_p_hidden"]),
        enc_r_hidden=tuple(cfg["model"]["enc_r_hidden"]),
        dec_r_hidden=cfg["model"]["dec_r_hidden"],
        dec_p_hidden=cfg["model"]["dec_p_hidden"],
    )
    bare_path = tmp_path / "raw.pt"
    torch.save(model.state_dict(), bare_path)  # raw state_dict, NOT Trainer-format

    with pytest.raises(ValueError, match="expected format"):
        build_evaluator_from_config(cfg, ckpt_path=bare_path, out_dir=tmp_path / "eval")
