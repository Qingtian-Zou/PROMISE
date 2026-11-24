"""Integration tests for triomics.train — collate, dataset assembly, single-step training."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from triomics.data import PreprocStats, SpotDataset, resolve_sample_specs
from triomics.data.joint_encoder import infer_organ_type
from triomics.train import (
    apply_overrides,
    build_train_val_datasets,
    build_trainer_from_config,
    collate_spots,
    load_config,
)


N_JOINT_T = 512


def _make_loader(specs, stats: PreprocStats, batch_size: int = 16) -> DataLoader:
    ds = SpotDataset(specs[0], stats, split="train", seed=1337, val_frac=0.10)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_spots)


def test_collate_shapes(train_specs, stats: PreprocStats):
    loader = _make_loader(train_specs, stats, batch_size=8)
    batch = next(iter(loader))
    assert isinstance(batch["barcode"], list)
    assert len(batch["barcode"]) == 8
    assert batch["joint_emb"].shape == (8, N_JOINT_T)
    assert batch["protein_raw"].shape == (8, stats.n_protein)
    assert batch["protein_std"].shape == (8, stats.n_protein)
    assert batch["protein_feat_mask"].shape == (8, stats.n_protein)
    assert batch["rna_raw"].shape == (8, stats.n_genes)
    assert batch["rna_feat_mask"].shape == (8, stats.n_genes)
    assert "rna_std" not in batch  # RNA is standardized on device in compute_step
    for flag in ("has_joint", "has_protein", "has_rna"):
        assert batch[flag].shape == (8,)
        assert batch[flag].dtype == torch.bool
        assert batch[flag].all()  # default Breast/Glio sample carries every modality
    assert batch["sample_id"].shape == (8,)
    assert batch["sample_id"].dtype == torch.int64


def test_build_train_val_datasets_default(
    train_specs, stats: PreprocStats
):
    train_ds, val_ds = build_train_val_datasets(
        train_specs, stats, val_frac=0.10, seed=1337
    )
    assert len(train_ds) > 0
    assert len(val_ds) > 0
    train_total = sum(
        len(SpotDataset(s, stats, split="train", seed=1337, val_frac=0.10))
        + len(SpotDataset(s, stats, split="val", seed=1337, val_frac=0.10))
        for s in train_specs
    )
    assert len(train_ds) + len(val_ds) == train_total


def test_build_train_val_datasets_single_sample(
    h5ad_root: Path, cache_root: Path, stats: PreprocStats
):
    specs = resolve_sample_specs(
        h5ad_root, cache_root, ["Human_Breast_Cancer_Visium_RNA-Protein-IF"]
    )
    train_ds, val_ds = build_train_val_datasets(specs, stats, val_frac=0.10, seed=1337)
    n_total = len(train_ds) + len(val_ds)
    assert n_total == 4169  # Breast Cancer n_obs from findings.md
    # ~10% val
    assert 350 < len(val_ds) < 480


def test_resolve_sample_specs_unknown_sample_raises(
    h5ad_root: Path, cache_root: Path
):
    """resolve_sample_specs (explicit-entry path) errors on a missing raw h5ad."""
    with pytest.raises(FileNotFoundError):
        resolve_sample_specs(h5ad_root, cache_root, ["nope"])


def test_build_train_val_datasets_empty_raises(stats: PreprocStats):
    with pytest.raises(ValueError, match="empty"):
        build_train_val_datasets([], stats, val_frac=0.10, seed=1337)


def test_build_trainer_rejects_train_test_overlap(
    h5ad_root: Path, cache_root: Path, stats: PreprocStats, tmp_path: Path
):
    """build_trainer_from_config fails fast when a library is in both folders."""
    import os

    stats_path = tmp_path / "stats.npz"
    stats.save(stats_path)
    lib = "Human_Breast_Cancer_Visium_RNA-Protein-IF"
    train_dir = tmp_path / "train"
    test_dir = tmp_path / "test"
    train_dir.mkdir()
    test_dir.mkdir()
    src = h5ad_root / f"{lib}.h5ad"
    for d in (train_dir, test_dir):
        try:
            os.symlink(src, d / f"{lib}.h5ad")
        except OSError:
            import shutil

            shutil.copy2(src, d / f"{lib}.h5ad")
    cfg = {
        "model": {"D": 64, "enc_p_hidden": [64, 64], "enc_r_hidden": [64, 64],
                  "dec_r_hidden": 64, "dec_p_hidden": 64},
        "loss": {"lambda_R_NB": 1.0, "lambda_P_NB": 1.0, "lambda_align": 0.5,
                 "tau_init": 0.07, "theta_min": 1e-4},
        "train": {"optimizer": "adamw", "lr": 1e-3, "weight_decay": 1e-4,
                  "betas": [0.9, 0.999], "batch_size": 32, "epochs": 1,
                  "num_workers": 0, "grad_clip_norm": 1.0,
                  "modality_dropout_p": 0.30, "seed": 1337,
                  "val_every_epochs": 1, "log_every_steps": 50},
        "data": {"train_folder": str(train_dir),
                 "test_folder": str(test_dir),
                 "embeddings_cache_root": str(cache_root),
                 "stats_path": str(stats_path),
                 "val_frac": 0.10},
        "run": {"out_dir": str(tmp_path / "run"), "ckpt_every_epochs": 0},
    }
    with pytest.raises(ValueError, match="both train_folder and test_folder"):
        build_trainer_from_config(cfg)


def test_apply_overrides_int_and_float():
    cfg = {"train": {"epochs": 1, "lr": 0.001}, "model": {"D": 512}}
    apply_overrides(cfg, ["train.epochs=5", "train.lr=3.0e-4", "model.D=256"])
    assert cfg["train"]["epochs"] == 5
    assert cfg["train"]["lr"] == pytest.approx(3e-4)
    assert cfg["model"]["D"] == 256


def test_apply_overrides_rejects_unknown_path():
    cfg = {"train": {"epochs": 1}}
    with pytest.raises(KeyError):
        apply_overrides(cfg, ["train.unknown=1"])


def test_load_config_default_file_present():
    cfg_path = Path(__file__).resolve().parent.parent / "configs" / "human.yaml"
    cfg = load_config(cfg_path)
    for k in ("model", "loss", "train", "data", "run"):
        assert k in cfg
    # `stpath` was dropped; device now lives under `train`.
    assert "stpath" not in cfg
    assert cfg["train"]["device"] == "cuda"


@pytest.mark.parametrize(
    "library_id, expected",
    [
        ("Human_Breast_Cancer_Visium_RNA-Protein-IF", "Breast"),
        ("Human_Glioblastoma_Visium_RNA-Protein-IF", "Glioblastoma"),
    ],
)
def test_infer_organ_type(library_id: str, expected: str):
    assert infer_organ_type(library_id) == expected


def test_infer_organ_type_others_warns():
    with pytest.warns(UserWarning, match="falling back to 'Others'"):
        assert infer_organ_type("Human_Tonsil_RNA-Protein-HE") == "Others"
    with pytest.warns(UserWarning):
        assert infer_organ_type("foo_bar") == "Others"


def test_infer_organ_type_ambiguous_warns():
    with pytest.warns(UserWarning, match="multiple organ words matched"):
        assert infer_organ_type("Human_Liver_Breast_Metastasis") == "Liver"


def test_infer_organ_type_warn_suppressed():
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("error")  # any warning would raise
        assert infer_organ_type("Human_Tonsil_RNA-Protein-HE", warn=False) == "Others"


def test_infer_organ_type_override_wins():
    overrides = {"Human_Tonsil_RNA-Protein-HE": "Breast"}
    # Override applies even for a name that would otherwise infer "Others", and
    # emits no warning.
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("error")
        assert infer_organ_type("Human_Tonsil_RNA-Protein-HE", overrides) == "Breast"
    # An override also beats a name that would infer a different organ.
    assert infer_organ_type("Human_Liver_Breast_Metastasis", {"Human_Liver_Breast_Metastasis": "Breast"}) == "Breast"


def test_infer_organ_type_override_validated():
    with pytest.raises(ValueError, match="not a valid STPath organ token"):
        infer_organ_type("sample_x", {"sample_x": "Spleen"})
    # The catch-all 'Others' bucket is valid; special tokens are not.
    assert infer_organ_type("sample_x", {"sample_x": "Others"}) == "Others"
    with pytest.raises(ValueError, match="not a valid STPath organ token"):
        infer_organ_type("sample_x", {"sample_x": "<pad>"})


def test_one_train_step_runs(train_specs, stats: PreprocStats, tmp_path: Path):
    """End-to-end: one forward/backward step on real Breast Cancer data."""
    from triomics.models import TriOmicsFM
    from triomics.models.triomics_fm import LossWeights

    breast = [s for s in train_specs if "Breast" in s.library_id]
    assert breast, "fixture must include Breast Cancer spec"
    loader = _make_loader(breast, stats, batch_size=16)
    batch = next(iter(loader))

    model = TriOmicsFM(
        D=128,
        n_joint=stats.n_joint,
        n_protein=stats.n_protein,
        n_genes=stats.n_genes,
        loss_weights=LossWeights(),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    model.train()
    out = model.compute_step(batch, step_mode="joint")
    optimizer.zero_grad()
    out.total.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    assert torch.isfinite(out.total)
    assert out.total.item() > 0


# --- Overfitting controls: dropout, LR schedule, early stopping --------------


def _count_dropout(model: torch.nn.Module) -> int:
    return sum(1 for m in model.modules() if isinstance(m, torch.nn.Dropout))


def test_dropout_modules_present_only_when_enabled(stats: PreprocStats):
    """model.dropout>0 inserts nn.Dropout into every encoder/decoder; 0.0 leaves none."""
    from triomics.models import TriOmicsFM

    common = dict(D=64, n_joint=stats.n_joint, n_protein=stats.n_protein, n_genes=stats.n_genes)
    assert _count_dropout(TriOmicsFM(**common, dropout=0.0)) == 0
    # 3 encoders (backbone + proj) + 2 decoder trunks each get Dropout(s).
    assert _count_dropout(TriOmicsFM(**common, dropout=0.1)) > 0

    # Dropout is inactive in eval() → a forward is deterministic across calls.
    model = TriOmicsFM(**common, dropout=0.5).eval()
    x = torch.randn(4, stats.n_joint)
    with torch.no_grad():
        z1, _ = model.encode_ri(x)
        z2, _ = model.encode_ri(x)
    assert torch.allclose(z1, z2)


def test_dropout_checkpoint_roundtrip(stats: PreprocStats):
    """A dropout-trained state_dict reloads strictly into a model rebuilt with the
    same dropout (Dropout carries no params, so keys match either way)."""
    from triomics.models import TriOmicsFM

    common = dict(D=64, n_joint=stats.n_joint, n_protein=stats.n_protein, n_genes=stats.n_genes)
    trained = TriOmicsFM(**common, dropout=0.1)
    fresh = TriOmicsFM(**common, dropout=0.1)
    missing, unexpected = fresh.load_state_dict(trained.state_dict(), strict=True)
    assert not missing and not unexpected


def _single_sample_trainer_cfg(
    h5ad_root: Path,
    cache_root: Path,
    stats: PreprocStats,
    tmp_path: Path,
    train_over: dict | None = None,
    model_over: dict | None = None,
):
    """Minimal runnable cfg over just the Breast Cancer sample (CPU, tiny model)."""
    import os

    stats_path = tmp_path / "stats.npz"
    stats.save(stats_path)
    lib = "Human_Breast_Cancer_Visium_RNA-Protein-IF"
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    src = h5ad_root / f"{lib}.h5ad"
    try:
        os.symlink(src, train_dir / f"{lib}.h5ad")
    except OSError:
        import shutil

        shutil.copy2(src, train_dir / f"{lib}.h5ad")
    model = {"D": 64, "enc_p_hidden": [64, 64], "enc_r_hidden": [64, 64],
             "dec_r_hidden": 64, "dec_p_hidden": 64}
    model.update(model_over or {})
    train = {"device": "cpu", "optimizer": "adamw", "lr": 1e-3, "weight_decay": 1e-4,
             "betas": [0.9, 0.999], "batch_size": 1024, "epochs": 4,
             "num_workers": 0, "amp": False, "grad_clip_norm": 1.0,
             "modality_dropout_p": 0.30, "seed": 1337,
             "val_every_epochs": 1, "log_every_steps": 50}
    train.update(train_over or {})
    return {
        "model": model,
        "loss": {"lambda_R_NB": 1.0, "lambda_P_NB": 1.0, "lambda_align": 0.5,
                 "tau_init": 0.07, "theta_min": 1e-4},
        "train": train,
        "data": {"train_folder": str(train_dir), "test_folder": None,
                 "embeddings_cache_root": str(cache_root),
                 "stats_path": str(stats_path), "val_frac": 0.10},
        "run": {"out_dir": str(tmp_path / "run"), "ckpt_every_epochs": 0},
    }


def test_defaults_disable_schedule_and_early_stop(
    h5ad_root: Path, cache_root: Path, stats: PreprocStats, tmp_path: Path
):
    """Absent keys reproduce prior behavior: no scheduler, early stopping off."""
    cfg = _single_sample_trainer_cfg(h5ad_root, cache_root, stats, tmp_path)
    trainer = build_trainer_from_config(cfg)
    assert trainer._build_scheduler(epochs=4) is None
    assert trainer.early_stopping_patience == 0


def test_cosine_warmup_lr_trajectory(
    h5ad_root: Path, cache_root: Path, stats: PreprocStats, tmp_path: Path
):
    """Cosine schedule warms LR up over warmup_epochs then decays toward min_lr."""
    base, floor, warmup, epochs = 1e-3, 1e-4, 2, 10
    cfg = _single_sample_trainer_cfg(
        h5ad_root, cache_root, stats, tmp_path,
        train_over={"lr": base, "lr_schedule": "cosine", "warmup_epochs": warmup,
                    "min_lr": floor, "epochs": epochs},
    )
    trainer = build_trainer_from_config(cfg)
    sched = trainer._build_scheduler(epochs)
    assert sched is not None
    lrs = [trainer.optimizer.param_groups[0]["lr"]]
    for _ in range(epochs - 1):
        sched.step()
        lrs.append(trainer.optimizer.param_groups[0]["lr"])
    assert lrs[0] < lrs[1]                       # warmup raises LR
    assert lrs[warmup - 1] == pytest.approx(base, rel=1e-6)  # peak at base LR
    assert lrs[-1] < lrs[warmup]                 # decayed below the peak
    assert lrs[-1] == pytest.approx(floor, abs=base * 0.08)  # lands near the floor


def test_early_stopping_triggers(
    h5ad_root: Path, cache_root: Path, stats: PreprocStats, tmp_path: Path
):
    """With an unreachable min_delta, no val check counts as improvement → stop at
    epoch 2 (the second check), well before train.epochs."""
    import json

    cfg = _single_sample_trainer_cfg(
        h5ad_root, cache_root, stats, tmp_path,
        train_over={"epochs": 6, "early_stopping_patience": 1,
                    "early_stopping_min_delta": 1e9},
    )
    trainer = build_trainer_from_config(cfg)
    trainer.fit(6)
    events = [json.loads(line) for line in trainer.history_path.read_text().splitlines()]
    early = [e for e in events if e.get("event") == "early_stop"]
    assert early and early[0]["epoch"] == 2
    # No train-epoch summary past the stop epoch.
    train_epochs = [e["epoch"] for e in events if e.get("split") == "train"]
    assert max(train_epochs) == 2
