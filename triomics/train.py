"""Training loop for the tri-omics FM (plain PyTorch, no Lightning)."""

from __future__ import annotations

import json
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from .data import (
    PreprocStats,
    SampleSpec,
    SpotDataset,
    discover_train_test_specs,
)
from .data.joint_encoder import DEFAULT_DEVICE, _resolve_device
from .distributed import DistInfo, all_reduce_sum, setup_distributed
from .models import StepOutputs, TriOmicsFM
from .models.triomics_fm import LossWeights


# --- Config loading ----------------------------------------------------------


def load_config(path: Path) -> dict[str, Any]:
    with open(path) as fh:
        return yaml.safe_load(fh)


def apply_overrides(cfg: dict[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``key.path=value`` strings onto a nested dict (in place, returns same)."""
    for kv in overrides:
        if "=" not in kv:
            raise ValueError(f"override must be key=value, got {kv!r}")
        path_str, raw = kv.split("=", 1)
        keys = path_str.split(".")
        d = cfg
        for k in keys[:-1]:
            if k not in d:
                raise KeyError(f"override path {path_str!r} not in config")
            d = d[k]
        leaf = keys[-1]
        if leaf not in d:
            raise KeyError(f"override path {path_str!r} not in config")
        d[leaf] = yaml.safe_load(raw)
    return cfg


# --- Dataset assembly --------------------------------------------------------


def build_train_val_datasets(
    train_specs: list[SampleSpec],
    stats: PreprocStats,
    val_frac: float,
    seed: int,
) -> tuple[Dataset, Dataset]:
    """Build train + val datasets over the given (already-discovered) specs.

    ``train_specs`` comes from ``discover_train_test_specs`` (every ``.h5ad``
    under ``data.train_folder``); each library is partitioned by ``val_frac``.
    """
    if not train_specs:
        raise ValueError("no training samples — data.train_folder is empty")

    train_parts = [
        SpotDataset(s, stats, split="train", seed=seed, val_frac=val_frac) for s in train_specs
    ]
    val_parts = [
        SpotDataset(s, stats, split="val", seed=seed, val_frac=val_frac) for s in train_specs
    ]
    train_ds: Dataset = train_parts[0] if len(train_parts) == 1 else ConcatDataset(train_parts)
    val_ds: Dataset = val_parts[0] if len(val_parts) == 1 else ConcatDataset(val_parts)
    return train_ds, val_ds


def build_test_dataset(
    test_specs: list[SampleSpec],
    stats: PreprocStats,
) -> Dataset:
    """Build the test dataset over fully held-out specs (every spot kept).

    ``test_specs`` comes from ``discover_train_test_specs`` (every ``.h5ad``
    under ``data.test_folder``). Test samples are *not* partitioned and must
    not appear under ``data.train_folder`` (no leakage — stats are computed
    from train only, see ``scripts/compute_preproc_stats.py``).
    """
    if not test_specs:
        raise ValueError("no test samples — data.test_folder is empty")
    parts = [SpotDataset(s, stats, split="test") for s in test_specs]
    return parts[0] if len(parts) == 1 else ConcatDataset(parts)


def collate_spots(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Stack every tensor field; gather non-tensor fields (``barcode``) into a list.

    Field-name-agnostic by design: it mirrors whatever ``SpotDataset.__getitem__``
    emits — which is itself driven by ``_MODALITY_FIELDS`` — so adding a modality
    (a new ``*_std`` / ``*_raw`` / ``has_*`` field) flows through here with no edit.
    Keys are taken from the first spot in batch order for a deterministic layout.
    """
    out: dict[str, Any] = {}
    for key, value in batch[0].items():
        if isinstance(value, torch.Tensor):
            out[key] = torch.stack([b[key] for b in batch], dim=0)
        else:
            out[key] = [b[key] for b in batch]
    return out


# --- Trainer -----------------------------------------------------------------


@dataclass
class EpochSummary:
    epoch: int
    split: str               # "train" or "val"
    total: float
    recon_r: float
    nb: float
    align: float
    mode_counts: dict[str, int]
    n_batches: int
    seconds: float


_LOSS_KEYS = ("total", "recon_r", "nb", "align")


def aggregate_weighted(rows: list[dict[str, float]]) -> dict[str, float]:
    """Mean over batches weighted by ``batch_size`` so partial last batches count correctly."""
    if not rows:
        return {k: float("nan") for k in _LOSS_KEYS}
    weights = np.array([r["batch_size"] for r in rows], dtype=np.float64)
    w_sum = weights.sum()
    if w_sum <= 0:
        return {k: float("nan") for k in _LOSS_KEYS}
    return {
        k: float((np.array([r[k] for r in rows]) * weights).sum() / w_sum)
        for k in _LOSS_KEYS
    }


def _maybe_to_device(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _maybe_to_device(v, device) for k, v in obj.items()}
    return obj


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Trainer:
    """Minimal trainer: AdamW + grad-clip + per-step modality-dropout sampling.

    Validation always uses ``step_mode='joint'`` so val loss reflects the full
    two-flow objective.
    """

    def __init__(
        self,
        model: TriOmicsFM,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict[str, Any],
        out_dir: Path,
        device: torch.device | None = None,
        dist_info: DistInfo | None = None,
        train_sampler: DistributedSampler | None = None,
    ) -> None:
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg
        self.out_dir = Path(out_dir)
        self.dist = dist_info
        self.train_sampler = train_sampler
        self.is_distributed = bool(dist_info and dist_info.is_distributed)
        self.is_main = (dist_info.is_main if dist_info else True)
        self.world_size = dist_info.world_size if dist_info else 1

        if dist_info is not None:
            self.device = dist_info.device
        else:
            self.device = device or _resolve_device(cfg["train"].get("device", DEFAULT_DEVICE))

        # ``core_model`` is always the raw TriOmicsFM — its methods
        # (sample_step_mode), buffers, and clean (unprefixed) state_dict are used
        # for sampling + checkpointing. ``self.model`` is what the training step
        # is *called* through, possibly wrapped by DDP and/or torch.compile.
        self.core_model = model
        self.core_model.to(self.device)
        self.model = self.core_model

        t = cfg["train"]
        # bf16 autocast on CUDA (no GradScaler needed; robust for the NB / InfoNCE
        # numerics). Off on CPU where bf16 autocast gives little and can be slower.
        self.amp = bool(t.get("amp", False)) and self.device.type == "cuda"

        if self.is_distributed:
            # Synchronized modality-dropout (identical seed → identical mode
            # sequence on every rank) keeps the *active* parameter set the same
            # across ranks each step; find_unused_parameters lets the skipped
            # encoder's params be absent that step without DDP deadlocking.
            ddp_kwargs: dict[str, Any] = {"find_unused_parameters": True}
            if self.device.type == "cuda":
                ddp_kwargs["device_ids"] = [self.dist.local_rank]
                ddp_kwargs["output_device"] = self.dist.local_rank
            self.model = DistributedDataParallel(self.core_model, **ddp_kwargs)

        # Optional torch.compile: big win for a small model (fused kernels, fewer
        # launches). Guarded so an unsupported backend can't break training.
        if bool(t.get("compile", False)):
            try:
                self.model = torch.compile(self.model)
            except Exception as e:  # pragma: no cover - backend/platform dependent
                print(f"[train] torch.compile failed ({e}); continuing uncompiled.")

        # Linear LR scaling for the larger effective (world_size × batch) batch.
        lr = float(t["lr"])
        if self.is_distributed and bool(t.get("lr_scale_by_world_size", False)):
            lr *= self.world_size
        self.optimizer = torch.optim.AdamW(
            self.core_model.parameters(),
            lr=lr,
            weight_decay=float(t["weight_decay"]),
            betas=t["betas"],
        )
        self.base_lr = lr

        # Optional cosine LR schedule with linear warmup. The scheduler itself is
        # built in fit() once the total epoch count is known; these are its knobs.
        # lr_schedule="none" (default) leaves LR static — the prior behavior.
        self.lr_schedule = str(t.get("lr_schedule", "none")).lower()
        self.warmup_epochs = int(t.get("warmup_epochs", 0))
        self.min_lr = float(t.get("min_lr", 0.0))
        self.scheduler: torch.optim.lr_scheduler.LRScheduler | None = None

        # Early stopping: stop when val total hasn't improved by > min_delta for
        # `patience` consecutive validation checks. patience<=0 (default) disables.
        self.early_stopping_patience = int(t.get("early_stopping_patience", 0))
        self.early_stopping_min_delta = float(t.get("early_stopping_min_delta", 0.0))
        self._epochs_no_improve = 0

        self.grad_clip = float(t["grad_clip_norm"])
        self.modality_dropout_p = float(t["modality_dropout_p"])
        self.log_every_steps = int(t["log_every_steps"])
        self.val_every_epochs = int(t["val_every_epochs"])
        self.ckpt_every_epochs = int(cfg["run"]["ckpt_every_epochs"])

        self.dropout_generator = torch.Generator(device="cpu").manual_seed(int(t["seed"]))

        if self.is_main:
            self.out_dir.mkdir(parents=True, exist_ok=True)
        self.history_path = self.out_dir / "history.jsonl"
        self.best_val = math.inf
        self._step = 0

    def _log(self, payload: dict[str, Any]) -> None:
        if not self.is_main:  # rank 0 owns the history file
            return
        with open(self.history_path, "a") as fh:
            fh.write(json.dumps(payload) + "\n")

    def _step_forward(self, batch: dict[str, Any], step_mode: str) -> StepOutputs:
        batch = _maybe_to_device(batch, self.device)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            # Call through __call__/forward (not compute_step) so DDP's gradient
            # allreduce hooks fire; forward delegates to compute_step.
            return self.model(batch, step_mode=step_mode)  # type: ignore[arg-type]

    def _finalize_agg(self, acc: torch.Tensor, weight: float) -> dict[str, float]:
        """Weighted-mean the on-device loss accumulator into a plain-float dict.

        One GPU->CPU sync (``.tolist()``) per epoch, replacing the former
        per-step ``.item()`` calls. Under DDP the per-rank weighted sums + weight
        are summed across ranks first so the reported mean covers the global
        batch. ``acc`` holds the batch-size-weighted sums in ``_LOSS_KEYS`` order.
        """
        if self.is_distributed:
            packed = torch.cat([acc, torch.tensor([float(weight)], device=self.device)])
            all_reduce_sum(packed)
            acc, weight = packed[:-1], float(packed[-1])
        if weight <= 0:
            return {k: float("nan") for k in _LOSS_KEYS}
        vals = (acc / weight).tolist()
        return dict(zip(_LOSS_KEYS, vals))

    def train_one_epoch(self, epoch: int) -> EpochSummary:
        self.model.train()
        # DistributedSampler needs the epoch to reshuffle differently each epoch
        # (and identically across ranks).
        if self.train_sampler is not None:
            self.train_sampler.set_epoch(epoch)
        mode_counts: dict[str, int] = defaultdict(int)
        t0 = time.time()
        # Accumulate batch-size-weighted loss sums on device; sync once at epoch
        # end (and at log_every_steps for the history line) instead of every step.
        acc = torch.zeros(len(_LOSS_KEYS), device=self.device)
        weight = 0
        n_batches = 0

        for batch in self.train_loader:
            # core_model (raw TriOmicsFM) owns sample_step_mode; the same seeded
            # generator on every rank yields the same mode sequence, which DDP
            # requires (identical active-parameter set per step).
            mode = self.core_model.sample_step_mode(self.modality_dropout_p, self.dropout_generator)
            mode_counts[mode] += 1
            out = self._step_forward(batch, mode)
            self.optimizer.zero_grad(set_to_none=True)
            out.total.backward()
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.core_model.parameters(), self.grad_clip)
            self.optimizer.step()

            bs = out.batch_size
            acc += out.loss_vector() * bs
            weight += bs
            n_batches += 1
            self._step += 1
            if self._step % self.log_every_steps == 0:
                # Periodic history line still needs floats → sync only here.
                row = out.as_metrics_dict(include_batch_size=True)
                self._log({"event": "step", "epoch": epoch, "step": self._step, "mode": mode, **row})

        agg = self._finalize_agg(acc, weight)
        return EpochSummary(
            epoch=epoch,
            split="train",
            **agg,
            mode_counts=dict(mode_counts),
            n_batches=n_batches,
            seconds=time.time() - t0,
        )

    @torch.no_grad()
    def validate(self, epoch: int) -> EpochSummary:
        self.model.eval()
        t0 = time.time()
        acc = torch.zeros(len(_LOSS_KEYS), device=self.device)
        weight = 0
        n_batches = 0
        for batch in self.val_loader:
            out = self._step_forward(batch, step_mode="joint")
            bs = out.batch_size
            acc += out.loss_vector() * bs
            weight += bs
            n_batches += 1
        agg = self._finalize_agg(acc, weight)
        return EpochSummary(
            epoch=epoch,
            split="val",
            **agg,
            mode_counts={"joint": n_batches},
            n_batches=n_batches,
            seconds=time.time() - t0,
        )

    def save_checkpoint(self, name: str, epoch: int, val_total: float | None) -> Path:
        path = self.out_dir / f"{name}.pt"
        if not self.is_main:  # rank 0 owns checkpoints
            return path
        torch.save(
            {
                "epoch": epoch,
                # Save the raw TriOmicsFM state (clean keys — no DDP "module." /
                # compile "_orig_mod." prefixes) so eval / infer load it directly.
                "model_state": self.core_model.state_dict(),
                "optimizer_state": self.optimizer.state_dict(),
                "scheduler_state": (
                    self.scheduler.state_dict() if self.scheduler is not None else None
                ),
                "val_total": val_total,
                "config": self.cfg,
            },
            path,
        )
        return path

    def _build_scheduler(self, epochs: int) -> "torch.optim.lr_scheduler.LRScheduler | None":
        """Cosine-decay-with-warmup LR scheduler over ``epochs`` (per-epoch steps).

        Returns ``None`` when ``lr_schedule == "none"``. The LambdaLR multiplier
        warms up linearly to 1.0 over ``warmup_epochs`` epochs, then cosine-decays
        from 1.0 to ``min_lr/base_lr`` across the remaining epochs.
        """
        if self.lr_schedule == "none":
            return None
        if self.lr_schedule != "cosine":
            raise ValueError(f"unknown train.lr_schedule {self.lr_schedule!r}; use 'none' or 'cosine'")
        warmup = max(0, self.warmup_epochs)
        floor = (self.min_lr / self.base_lr) if self.base_lr > 0 else 0.0

        def lr_lambda(epoch: int) -> float:
            if warmup > 0 and epoch < warmup:
                return float(epoch + 1) / float(warmup)
            progress = (epoch - warmup) / max(1, epochs - warmup)
            progress = min(1.0, max(0.0, progress))
            return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)

    def fit(self, epochs: int) -> dict[str, Any]:
        # Persist the resolved config alongside the run (rank 0 only).
        if self.is_main:
            with open(self.out_dir / "config.yaml", "w") as fh:
                yaml.safe_dump(self.cfg, fh, sort_keys=False)

        self.scheduler = self._build_scheduler(epochs)

        if self.is_main:
            print(f"[train] device={self.device}  epochs={epochs}  "
                  f"world_size={self.world_size}  out_dir={self.out_dir}")
        for epoch in range(1, epochs + 1):
            lr = self.optimizer.param_groups[0]["lr"]
            train_summary = self.train_one_epoch(epoch)
            self._log({"event": "epoch", "lr": lr, **asdict(train_summary)})
            if self.is_main:
                print(
                    f"[train] epoch {epoch:>3d}  total={train_summary.total:.4f}  "
                    f"R={train_summary.recon_r:.4f}  NB={train_summary.nb:.4f}  "
                    f"align={train_summary.align:.4f}  lr={lr:.2e}  "
                    f"modes={train_summary.mode_counts}  ({train_summary.seconds:.1f}s)"
                )

            val_total: float | None = None
            stop = False
            if epoch % self.val_every_epochs == 0:
                val_summary = self.validate(epoch)
                val_total = val_summary.total
                self._log({"event": "epoch", **asdict(val_summary)})
                if self.is_main:
                    print(
                        f"[val]   epoch {epoch:>3d}  total={val_summary.total:.4f}  "
                        f"R={val_summary.recon_r:.4f}  NB={val_summary.nb:.4f}  "
                        f"align={val_summary.align:.4f}  "
                        f"({val_summary.seconds:.1f}s)"
                    )
                # `val_total` is all-reduced in validate() → identical on every rank,
                # so the improvement / early-stop branch is taken in lockstep (DDP-safe).
                if val_total < self.best_val - self.early_stopping_min_delta:
                    self.best_val = val_total
                    self._epochs_no_improve = 0
                    self.save_checkpoint("ckpt_best", epoch, val_total)
                else:
                    self._epochs_no_improve += 1
                    if (
                        self.early_stopping_patience > 0
                        and self._epochs_no_improve >= self.early_stopping_patience
                    ):
                        stop = True

            if self.ckpt_every_epochs > 0 and epoch % self.ckpt_every_epochs == 0:
                self.save_checkpoint(f"ckpt_epoch_{epoch:03d}", epoch, val_total)

            if stop:
                self._log({
                    "event": "early_stop", "epoch": epoch,
                    "epochs_no_improve": self._epochs_no_improve, "best_val": self.best_val,
                })
                if self.is_main:
                    print(
                        f"[train] early stop at epoch {epoch} "
                        f"(no val improvement in {self._epochs_no_improve} checks; "
                        f"best_val={self.best_val:.4f})"
                    )
                break

            if self.scheduler is not None:
                self.scheduler.step()

        return {"best_val": self.best_val}


# --- Top-level entry ---------------------------------------------------------


def build_trainer_from_config(cfg: dict[str, Any]) -> Trainer:
    """Wire data + model + Trainer from a (possibly overridden) config dict."""
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    train_cfg = cfg["train"]
    run_cfg = cfg["run"]

    _set_global_seed(int(train_cfg["seed"]))

    # Detect a torchrun launch (no-op single-process otherwise). The returned
    # device replaces train.device when distributed (one rank per GPU).
    dist_info = setup_distributed(device_pref=train_cfg.get("device", DEFAULT_DEVICE))

    stats = PreprocStats.load(Path(data_cfg["stats_path"]))
    # Discover both folders (validates non-overlap + the image-aware joint
    # rule). Training never reads the test specs, but discovering them here
    # surfaces leakage / malformed test samples before a run starts.
    train_specs, _test_specs = discover_train_test_specs(
        train_folder=Path(data_cfg["train_folder"]),
        test_folder=Path(data_cfg["test_folder"]) if data_cfg.get("test_folder") else None,
        cache_root=Path(data_cfg["embeddings_cache_root"]),
        modality_overrides=data_cfg.get("modality_overrides") or {},
    )
    train_ds, val_ds = build_train_val_datasets(
        train_specs,
        stats=stats,
        val_frac=float(data_cfg["val_frac"]),
        seed=int(train_cfg["seed"]),
    )

    num_workers = int(train_cfg["num_workers"])
    common_loader = dict(
        batch_size=int(train_cfg["batch_size"]),
        collate_fn=collate_spots,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    # persistent_workers / prefetch_factor are only valid with worker processes;
    # with workers they overlap the per-item sparse-RNA densify with GPU compute.
    if num_workers > 0:
        common_loader["persistent_workers"] = bool(train_cfg.get("persistent_workers", True))
        common_loader["prefetch_factor"] = int(train_cfg.get("prefetch_factor", 4))

    # Under DDP each rank sees a disjoint shard via DistributedSampler (shuffle
    # lives in the sampler, not the loader); single-process keeps plain shuffle.
    train_sampler: DistributedSampler | None = None
    if dist_info.is_distributed:
        train_sampler = DistributedSampler(
            train_ds, num_replicas=dist_info.world_size, rank=dist_info.rank, shuffle=True
        )
        val_sampler = DistributedSampler(
            val_ds, num_replicas=dist_info.world_size, rank=dist_info.rank, shuffle=False
        )
        train_loader = DataLoader(train_ds, sampler=train_sampler, drop_last=False, **common_loader)
        val_loader = DataLoader(val_ds, sampler=val_sampler, drop_last=False, **common_loader)
    else:
        train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **common_loader)
        val_loader = DataLoader(val_ds, shuffle=False, drop_last=False, **common_loader)

    weights = LossWeights(
        lambda_R_NB=float(loss_cfg["lambda_R_NB"]),
        lambda_P_NB=float(loss_cfg["lambda_P_NB"]),
        lambda_align=float(loss_cfg["lambda_align"]),
    )
    model = TriOmicsFM(
        D=int(model_cfg["D"]),
        n_joint=stats.n_joint,
        n_protein=stats.n_protein,
        n_genes=stats.n_genes,
        enc_p_hidden=tuple(model_cfg["enc_p_hidden"]),
        enc_r_hidden=tuple(model_cfg.get("enc_r_hidden", model_cfg["enc_p_hidden"])),
        dec_r_hidden=int(model_cfg.get("dec_r_hidden", model_cfg.get("dec_p_hidden", 256))),
        dec_p_hidden=int(model_cfg["dec_p_hidden"]),
        dropout=float(model_cfg.get("dropout", 0.0)),
        tau_init=float(loss_cfg["tau_init"]),
        theta_min=float(loss_cfg["theta_min"]),
        loss_weights=weights,
        rna_mu=stats.rna_mu,
        rna_sigma=stats.rna_sigma,
    )

    return Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        out_dir=Path(run_cfg["out_dir"]),
        dist_info=dist_info,
        train_sampler=train_sampler,
    )
