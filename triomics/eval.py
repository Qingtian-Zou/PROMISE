"""Evaluation loop for the tri-omics FM.

Loads a trained checkpoint and runs one of the val / train / test splits
through every modality-dropout branch, plus retrieval metrics on the joint
flow. Mirrors the conventions of ``triomics.train``: plain PyTorch, dict-based
config, the same dataset/collate/seed helpers.

Split semantics:

* ``train`` / ``val`` — partitions of the samples discovered under
  ``data.train_folder`` via ``data.val_frac`` (same per-library mask the
  trainer uses).
* ``test`` — whole-sample holdout: every spot of every sample discovered under
  ``data.test_folder`` (samples that were never seen during training or stats
  computation). A test sample may lack protein or rna; metrics that require an
  absent modality are skipped (reported as NaN / omitted), never crashed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import PreprocStats, SpotDataset, discover_train_test_specs
from .masks import direction_mask
from .models import TriOmicsFM
from .models.triomics_fm import LossWeights, StepMode
from .train import (
    _maybe_to_device,
    _set_global_seed,
    aggregate_weighted,
    build_test_dataset,
    build_train_val_datasets,
    collate_spots,
)

_STEP_MODES: tuple[StepMode, ...] = ("joint", "drop_ri", "drop_p", "drop_r")

_RECON_LABELS: dict[str, str] = {
    "r_from_ri": " R<-RI ",
    "r_from_p":  " R<-P  ",
    "r_from_r":  " R<-R  ",
    "p_from_ri": " P<-RI ",
    "p_from_p":  " P<-P  ",
    "p_from_r":  " P<-R  ",
}
_RECON_DIRECTIONS: tuple[str, ...] = tuple(_RECON_LABELS.keys())


# --- Per-spot record ---------------------------------------------------------


@dataclass
class _SpotRecord:
    """Per-spot results carried out of the joint forward pass.

    Latents and reconstructions whose source flow is disabled for this batch
    are ``None``. ``has_joint`` / ``has_protein`` / ``has_rna`` are the per-spot
    availability masks.
    """

    barcode: list[str]
    library_id: list[str]
    sample_id: np.ndarray          # (B,) int64
    has_joint: torch.Tensor        # (B,) bool
    has_protein: torch.Tensor      # (B,) bool
    has_rna: torch.Tensor          # (B,) bool

    zhat_ri: torch.Tensor | None
    zhat_p: torch.Tensor | None
    zhat_r: torch.Tensor | None
    z_ri: torch.Tensor | None
    z_p: torch.Tensor | None
    z_r: torch.Tensor | None

    rna_raw: torch.Tensor          # (B, n_genes) raw RNA counts
    protein_raw: torch.Tensor      # (B, n_protein) raw protein counts
    rna_feat_mask: torch.Tensor | None  # (B, n_genes) bool — observed genes per spot
    protein_feat_mask: torch.Tensor | None  # (B, n_protein) bool — observed proteins per spot

    # Predicted counts = library_size * mu_source per direction.
    r_from_ri: torch.Tensor | None
    r_from_p: torch.Tensor | None
    r_from_r: torch.Tensor | None
    p_from_ri: torch.Tensor | None
    p_from_p: torch.Tensor | None
    p_from_r: torch.Tensor | None


# --- Reconstruction metrics --------------------------------------------------


def _per_spot_pearson(
    y_true: torch.Tensor, y_pred: torch.Tensor, feat_mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Pearson r per row over observed columns. Degenerate rows -> NaN.

    ``feat_mask`` ((N, C) bool) restricts each row's correlation to the genes
    that row's sample measured; a row with <2 observed columns -> NaN.
    """
    m = (torch.ones_like(y_true) if feat_mask is None else feat_mask.to(y_true.dtype))
    cnt = m.sum(dim=-1)
    mt = (y_true * m).sum(dim=-1) / cnt.clamp_min(1.0)
    mp = (y_pred * m).sum(dim=-1) / cnt.clamp_min(1.0)
    yt = (y_true - mt.unsqueeze(-1)) * m
    yp = (y_pred - mp.unsqueeze(-1)) * m
    nt = yt.norm(dim=-1)
    np_ = yp.norm(dim=-1)
    r = (yt * yp).sum(dim=-1) / (nt * np_).clamp_min(1e-12)
    bad = (nt < 1e-10) | (np_ < 1e-10) | (cnt < 2)
    return r.masked_fill(bad, float("nan"))


def _per_channel_pearson(
    y_true: torch.Tensor, y_pred: torch.Tensor, feat_mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Pearson r per column over observed rows. Degenerate columns -> NaN.

    ``feat_mask`` ((N, C) bool) excludes rows whose sample never measured a
    column from that column's correlation; a column with <2 observed rows -> NaN.
    """
    m = (torch.ones_like(y_true) if feat_mask is None else feat_mask.to(y_true.dtype))
    cnt = m.sum(dim=0)
    mt = (y_true * m).sum(dim=0) / cnt.clamp_min(1.0)
    mp = (y_pred * m).sum(dim=0) / cnt.clamp_min(1.0)
    yt = (y_true - mt) * m
    yp = (y_pred - mp) * m
    nt = yt.norm(dim=0)
    np_ = yp.norm(dim=0)
    r = (yt * yp).sum(dim=0) / (nt * np_).clamp_min(1e-12)
    bad = (nt < 1e-10) | (np_ < 1e-10) | (cnt < 2)
    return r.masked_fill(bad, float("nan"))


def _per_spot_cosine(
    y_true: torch.Tensor, y_pred: torch.Tensor, feat_mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Masked cosine similarity per row. Degenerate rows -> NaN.

    Matches the Pearson metrics' degeneracy handling: a row with <2 observed
    columns, or a zero-norm masked vector, scores NaN (so ``_nan_stats`` excludes
    it) rather than a misleading 0.0 that would bias ``mean_spot_cosine``.
    """
    if feat_mask is None:
        return torch.nn.functional.cosine_similarity(y_true, y_pred, dim=-1)
    m = feat_mask.to(y_true.dtype)
    cnt = m.sum(dim=-1)
    nt = (y_true * m).norm(dim=-1)
    np_ = (y_pred * m).norm(dim=-1)
    num = (y_true * y_pred * m).sum(dim=-1)
    cos = num / (nt * np_).clamp_min(1e-12)
    bad = (nt < 1e-10) | (np_ < 1e-10) | (cnt < 2)
    return cos.masked_fill(bad, float("nan"))


def _nan_stats(x: torch.Tensor) -> tuple[float, float, int]:
    """Return (mean, median, n_valid) ignoring NaNs."""
    mask = ~torch.isnan(x)
    n_valid = int(mask.sum().item())
    if n_valid == 0:
        return float("nan"), float("nan"), 0
    vals = x[mask]
    return float(vals.mean().item()), float(vals.median().item()), n_valid


def _recon_block(
    y_true: torch.Tensor, y_pred: torch.Tensor, feat_mask: torch.Tensor | None = None
) -> dict[str, float]:
    """Per-spot Pearson r, per-channel Pearson r, per-spot cosine similarity.

    ``feat_mask`` ((N, C) bool), when given, restricts every metric to the genes
    each spot's sample measured — so the union vocabulary's unobserved zero
    placeholders don't deflate the RNA recon scores.
    """
    if y_true.numel() == 0:
        return {
            "n_spots": 0,
            "n_channels": 0,
            "mean_spot_pearson": float("nan"),
            "median_spot_pearson": float("nan"),
            "mean_channel_pearson": float("nan"),
            "median_channel_pearson": float("nan"),
            "mean_spot_cosine": float("nan"),
        }
    spot_r = _per_spot_pearson(y_true, y_pred, feat_mask)
    chan_r = _per_channel_pearson(y_true, y_pred, feat_mask)
    spot_cos = _per_spot_cosine(y_true, y_pred, feat_mask)
    spot_r_mean, spot_r_median, _ = _nan_stats(spot_r)
    chan_r_mean, chan_r_median, _ = _nan_stats(chan_r)
    cos_mean, _, _ = _nan_stats(spot_cos)
    n_channels = (
        int(y_true.size(1)) if feat_mask is None
        else int((feat_mask.bool().any(dim=0)).sum().item())
    )
    return {
        "n_spots": int(y_true.size(0)),
        "n_channels": n_channels,
        "mean_spot_pearson": spot_r_mean,
        "median_spot_pearson": spot_r_median,
        "mean_channel_pearson": chan_r_mean,
        "median_channel_pearson": chan_r_median,
        "mean_spot_cosine": cos_mean,
    }


# --- Retrieval ---------------------------------------------------------------


def _retrieval_metrics(zhat_a: torch.Tensor, zhat_b: torch.Tensor) -> dict[str, float]:
    """Symmetric CLIP-style retrieval on L2-normalized projections.

    Skipped (NaN) for N<2. R@K is the mean of (A->B) and (B->A) recall.
    """
    n = zhat_a.size(0)
    if n < 2:
        return {
            "n": int(n),
            "mean_diag_cos": float("nan"),
            "median_rank": float("nan"),
            "r_at_1": float("nan"),
            "r_at_5": float("nan"),
            "r_at_10": float("nan"),
        }

    sim = zhat_a @ zhat_b.t()                       # (N, N) cosine sim (already L2-normalized)
    diag = sim.diag()
    mean_diag = float(diag.mean().item())

    # Rank of the positive (diagonal) per row, in both directions.
    pos_a = diag.unsqueeze(1)
    rank_ab = (sim > pos_a).sum(dim=1) + 1            # (N,)
    sim_t = sim.t()
    pos_b = sim_t.diag().unsqueeze(1)
    rank_ba = (sim_t > pos_b).sum(dim=1) + 1
    ranks = torch.cat([rank_ab, rank_ba]).float()

    def _recall(k: int) -> float:
        if k >= n:
            return 1.0  # k>=N: positive is always within top-k
        return float((ranks <= k).float().mean().item())

    return {
        "n": int(n),
        "mean_diag_cos": mean_diag,
        "median_rank": float(ranks.median().item()),
        "r_at_1": _recall(1),
        "r_at_5": _recall(5),
        "r_at_10": _recall(10),
    }


def _retrieval_all_pairs(
    zhat_ri: torch.Tensor | None,
    zhat_p: torch.Tensor | None,
    zhat_r: torch.Tensor | None,
    has_joint: torch.Tensor,
    has_protein: torch.Tensor,
    has_rna: torch.Tensor,
) -> dict[str, dict[str, float]]:
    """Retrieval metrics for all three pairs.

    Each pair (A, B) is restricted to spots carrying *both* modalities so a
    zero-placeholder projection can't pose as a real one. Empty / <2 sub-batches
    self-skip to NaN inside ``_retrieval_metrics``.
    """
    pairs: dict[str, dict[str, float]] = {}
    flags = {
        "has_joint": has_joint.bool(),
        "has_protein": has_protein.bool(),
        "has_rna": has_rna.bool(),
    }
    if zhat_ri is not None and zhat_p is not None:
        m = direction_mask(flags, "ri", "p")
        pairs["ri_p"] = _retrieval_metrics(zhat_ri[m], zhat_p[m])
    if zhat_ri is not None and zhat_r is not None:
        m = direction_mask(flags, "ri", "r")
        pairs["ri_r"] = _retrieval_metrics(zhat_ri[m], zhat_r[m])
    if zhat_p is not None and zhat_r is not None:
        m = direction_mask(flags, "p", "r")
        pairs["p_r"] = _retrieval_metrics(zhat_p[m], zhat_r[m])
    return pairs


def _recon_all_directions(
    rna_raw: torch.Tensor,
    protein_raw: torch.Tensor,
    has_joint: torch.Tensor,
    has_protein: torch.Tensor,
    has_rna: torch.Tensor,
    r_from_ri: torch.Tensor | None,
    r_from_p: torch.Tensor | None,
    r_from_r: torch.Tensor | None,
    p_from_ri: torch.Tensor | None,
    p_from_p: torch.Tensor | None,
    p_from_r: torch.Tensor | None,
    rna_feat_mask: torch.Tensor | None = None,
    protein_feat_mask: torch.Tensor | None = None,
) -> dict[str, dict[str, float]]:
    """Compute the recon-metrics block for every (decoder, source-latent) direction.

    Directions whose source latent is unavailable in this run are omitted. Each
    ``X_from_Y`` direction is restricted to spots carrying both the source
    modality Y (real latent) and the target modality X (real count target);
    empty sub-batches self-skip to NaN inside ``_recon_block``. RNA / protein
    targets are additionally restricted to each spot's observed features via
    ``rna_feat_mask`` / ``protein_feat_mask`` (the union vocabularies' unobserved
    columns are zero placeholders).
    """
    out: dict[str, dict[str, float]] = {}
    flags = {
        "has_joint": has_joint.bool(),
        "has_protein": has_protein.bool(),
        "has_rna": has_rna.bool(),
    }

    def _rmask(m: torch.Tensor) -> torch.Tensor | None:
        return None if rna_feat_mask is None else rna_feat_mask[m]

    def _pmask(m: torch.Tensor) -> torch.Tensor | None:
        return None if protein_feat_mask is None else protein_feat_mask[m]

    if r_from_ri is not None:
        m = direction_mask(flags, "r", "ri")
        out["r_from_ri"] = _recon_block(rna_raw[m], r_from_ri[m], _rmask(m))
    if r_from_p is not None:
        m = direction_mask(flags, "r", "p")
        out["r_from_p"] = _recon_block(rna_raw[m], r_from_p[m], _rmask(m))
    if r_from_r is not None:
        m = direction_mask(flags, "r", "r")
        out["r_from_r"] = _recon_block(rna_raw[m], r_from_r[m], _rmask(m))
    if p_from_ri is not None:
        m = direction_mask(flags, "p", "ri")
        out["p_from_ri"] = _recon_block(protein_raw[m], p_from_ri[m], _pmask(m))
    if p_from_p is not None:
        m = direction_mask(flags, "p", "p")
        out["p_from_p"] = _recon_block(protein_raw[m], p_from_p[m], _pmask(m))
    if p_from_r is not None:
        m = direction_mask(flags, "p", "r")
        out["p_from_r"] = _recon_block(protein_raw[m], p_from_r[m], _pmask(m))
    return out


# --- Evaluator ---------------------------------------------------------------


@dataclass
class EvalResult:
    pooled: dict[str, dict[str, Any]]
    per_sample: dict[str, dict[str, dict[str, Any]]]
    meta: dict[str, Any]


def _maybe_cat(tensors: list[torch.Tensor | None]) -> torch.Tensor | None:
    """Concatenate ``(B, ...)`` tensors, or return None if every item is None."""
    real = [t for t in tensors if t is not None]
    if not real:
        return None
    return torch.cat(real, dim=0)


def _index(t: torch.Tensor | None, sel: torch.Tensor) -> torch.Tensor | None:
    return None if t is None else t[sel]


class Evaluator:
    """Run all step-modes plus retrieval over a single split."""

    def __init__(
        self,
        model: TriOmicsFM,
        loader: DataLoader,
        cfg: dict[str, Any],
        out_dir: Path,
        ckpt_path: Path,
        ckpt_epoch: int | None,
        ckpt_val_total: float | None,
        split: str,
        dump_embeddings: bool,
        sample_id_to_int: dict[str, int],
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.loader = loader
        self.cfg = cfg
        self.out_dir = Path(out_dir)
        self.ckpt_path = Path(ckpt_path)
        self.ckpt_epoch = ckpt_epoch
        self.ckpt_val_total = ckpt_val_total
        self.split = split
        self.dump_embeddings = dump_embeddings
        self.sample_id_to_int = dict(sample_id_to_int)
        self._int_to_sample_id: dict[int, str] = {
            v: k for k, v in self.sample_id_to_int.items()
        }
        self.device = device or (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        self.model.to(self.device)
        self.model.eval()
        self.out_dir.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def run(self) -> EvalResult:
        # Per-step-mode batch rows for the loss aggregates.
        loss_rows: dict[StepMode, list[dict[str, float]]] = {m: [] for m in _STEP_MODES}
        records: list[_SpotRecord] = []

        for batch in self.loader:
            batch = _maybe_to_device(batch, self.device)
            sample_id_cpu = batch["sample_id"].detach().cpu().numpy()
            joint_out = self.model.compute_step(
                batch, step_mode="joint", collect_intermediates=True
            )
            loss_rows["joint"].append(joint_out.as_metrics_dict(include_batch_size=True))
            for mode in ("drop_ri", "drop_p", "drop_r"):
                drop_out = self.model.compute_step(batch, step_mode=mode)
                loss_rows[mode].append(drop_out.as_metrics_dict(include_batch_size=True))

            inter = joint_out.intermediates
            assert inter is not None  # collect_intermediates=True on joint always populates
            lib_p = batch["protein_raw"].sum(dim=-1, keepdim=True)
            lib_r = batch["rna_raw"].sum(dim=-1, keepdim=True)

            def _counts(out, lib):
                return None if out is None else (lib * out.mu).cpu()

            records.append(
                _SpotRecord(
                    barcode=list(batch["barcode"]),
                    library_id=[self._int_to_sample_id[int(i)] for i in sample_id_cpu],
                    sample_id=sample_id_cpu,
                    has_joint=batch["has_joint"].detach().cpu(),
                    has_protein=batch["has_protein"].detach().cpu(),
                    has_rna=batch["has_rna"].detach().cpu(),
                    zhat_ri=None if inter.zhat_ri is None else inter.zhat_ri.cpu(),
                    zhat_p=None if inter.zhat_p is None else inter.zhat_p.cpu(),
                    zhat_r=None if inter.zhat_r is None else inter.zhat_r.cpu(),
                    z_ri=None if inter.z_ri is None else inter.z_ri.cpu(),
                    z_p=None if inter.z_p is None else inter.z_p.cpu(),
                    z_r=None if inter.z_r is None else inter.z_r.cpu(),
                    rna_raw=batch["rna_raw"].detach().cpu(),
                    protein_raw=batch["protein_raw"].detach().cpu(),
                    rna_feat_mask=(
                        batch["rna_feat_mask"].detach().cpu()
                        if "rna_feat_mask" in batch else None
                    ),
                    protein_feat_mask=(
                        batch["protein_feat_mask"].detach().cpu()
                        if "protein_feat_mask" in batch else None
                    ),
                    r_from_ri=_counts(inter.r_from_ri, lib_r),
                    r_from_p=_counts(inter.r_from_p, lib_r),
                    r_from_r=_counts(inter.r_from_r, lib_r),
                    p_from_ri=_counts(inter.p_from_ri, lib_p),
                    p_from_p=_counts(inter.p_from_p, lib_p),
                    p_from_r=_counts(inter.p_from_r, lib_p),
                )
            )

        return self._build_result(loss_rows, records)

    def _build_result(
        self,
        loss_rows: dict[StepMode, list[dict[str, float]]],
        records: list[_SpotRecord],
    ) -> EvalResult:
        if records:
            zhat_ri_all = _maybe_cat([r.zhat_ri for r in records])
            zhat_p_all = _maybe_cat([r.zhat_p for r in records])
            zhat_r_all = _maybe_cat([r.zhat_r for r in records])
            rna_raw_all = torch.cat([r.rna_raw for r in records], dim=0)
            protein_raw_all = torch.cat([r.protein_raw for r in records], dim=0)
            rna_feat_mask_all = _maybe_cat([r.rna_feat_mask for r in records])
            protein_feat_mask_all = _maybe_cat([r.protein_feat_mask for r in records])
            has_joint_all = torch.cat([r.has_joint for r in records], dim=0)
            has_protein_all = torch.cat([r.has_protein for r in records], dim=0)
            has_rna_all = torch.cat([r.has_rna for r in records], dim=0)
            r_from_ri_all = _maybe_cat([r.r_from_ri for r in records])
            r_from_p_all = _maybe_cat([r.r_from_p for r in records])
            r_from_r_all = _maybe_cat([r.r_from_r for r in records])
            p_from_ri_all = _maybe_cat([r.p_from_ri for r in records])
            p_from_p_all = _maybe_cat([r.p_from_p for r in records])
            p_from_r_all = _maybe_cat([r.p_from_r for r in records])
            sample_ids = np.concatenate([r.sample_id for r in records])
        else:
            zhat_ri_all = zhat_p_all = zhat_r_all = None
            rna_raw_all = torch.empty(0)
            protein_raw_all = torch.empty(0)
            rna_feat_mask_all = None
            protein_feat_mask_all = None
            has_joint_all = torch.empty(0, dtype=torch.bool)
            has_protein_all = torch.empty(0, dtype=torch.bool)
            has_rna_all = torch.empty(0, dtype=torch.bool)
            r_from_ri_all = r_from_p_all = r_from_r_all = None
            p_from_ri_all = p_from_p_all = p_from_r_all = None
            sample_ids = np.empty(0, dtype=np.int64)
        barcodes = [b for r in records for b in r.barcode]
        library_ids = [lib for r in records for lib in r.library_id]

        # Pooled metrics.
        pooled: dict[str, dict[str, Any]] = {}
        for mode in _STEP_MODES:
            pooled[mode] = dict(aggregate_weighted(loss_rows[mode]))
        pooled["joint"]["retrieval"] = _retrieval_all_pairs(
            zhat_ri_all, zhat_p_all, zhat_r_all,
            has_joint_all, has_protein_all, has_rna_all,
        )
        pooled["joint"]["recon"] = _recon_all_directions(
            rna_raw_all, protein_raw_all,
            has_joint_all, has_protein_all, has_rna_all,
            r_from_ri_all, r_from_p_all, r_from_r_all,
            p_from_ri_all, p_from_p_all, p_from_r_all,
            rna_feat_mask_all,
            protein_feat_mask_all,
        )

        # Per-sample metrics.
        per_sample: dict[str, dict[str, dict[str, Any]]] = {}
        unique_lib_ids = sorted({lib for lib in library_ids})
        for lib in unique_lib_ids:
            sid_int = self.sample_id_to_int[lib]
            row_mask_per_batch = [
                (r.sample_id == sid_int) for r in records
            ]
            per_mode: dict[str, dict[str, Any]] = {}
            for mode in _STEP_MODES:
                per_mode[mode] = dict(_aggregate_per_sample(
                    rows=loss_rows[mode], masks=row_mask_per_batch
                ))
            sel = torch.from_numpy(sample_ids == sid_int)
            per_mode["joint"]["retrieval"] = _retrieval_all_pairs(
                _index(zhat_ri_all, sel),
                _index(zhat_p_all, sel),
                _index(zhat_r_all, sel),
                has_joint_all[sel], has_protein_all[sel], has_rna_all[sel],
            )
            per_mode["joint"]["recon"] = _recon_all_directions(
                rna_raw_all[sel], protein_raw_all[sel],
                has_joint_all[sel], has_protein_all[sel], has_rna_all[sel],
                _index(r_from_ri_all, sel),
                _index(r_from_p_all, sel),
                _index(r_from_r_all, sel),
                _index(p_from_ri_all, sel),
                _index(p_from_p_all, sel),
                _index(p_from_r_all, sel),
                _index(rna_feat_mask_all, sel),
                _index(protein_feat_mask_all, sel),
            )
            per_sample[lib] = per_mode

        meta = {
            "ckpt_path": str(self.ckpt_path),
            "ckpt_epoch": self.ckpt_epoch,
            "ckpt_val_total": self.ckpt_val_total,
            "split": self.split,
            "device": str(self.device),
            "n_spots_total": int(len(barcodes)),
            "n_spots_per_sample": {
                lib: int((sample_ids == self.sample_id_to_int[lib]).sum())
                for lib in unique_lib_ids
            },
        }

        if self.dump_embeddings:
            self._write_embeddings(
                out_path=self.out_dir / "embeddings.h5ad",
                barcodes=barcodes,
                library_ids=library_ids,
                has_joint=has_joint_all,
                has_protein=has_protein_all,
                has_rna=has_rna_all,
                z_ri=_maybe_cat([r.z_ri for r in records]),
                z_p=_maybe_cat([r.z_p for r in records]),
                z_r=_maybe_cat([r.z_r for r in records]),
                zhat_ri=zhat_ri_all,
                zhat_p=zhat_p_all,
                zhat_r=zhat_r_all,
            )

        return EvalResult(pooled=pooled, per_sample=per_sample, meta=meta)

    @staticmethod
    def _write_embeddings(
        out_path: Path,
        barcodes: list[str],
        library_ids: list[str],
        has_joint: torch.Tensor,
        has_protein: torch.Tensor,
        has_rna: torch.Tensor,
        z_ri: torch.Tensor | None,
        z_p: torch.Tensor | None,
        z_r: torch.Tensor | None,
        zhat_ri: torch.Tensor | None,
        zhat_p: torch.Tensor | None,
        zhat_r: torch.Tensor | None,
    ) -> None:
        import anndata as ad
        import pandas as pd

        hj = has_joint.numpy().astype(bool)
        hp = has_protein.numpy().astype(bool)
        hr = has_rna.numpy().astype(bool)
        obs = pd.DataFrame(
            {
                "library_id": library_ids,
                "has_joint": hj,
                "has_protein": hp,
                "has_rna": hr,
            },
            index=pd.Index(barcodes, name="barcode"),
        )
        # Each projection family is only meaningful where its *source* modality
        # is present; the other spots were encoded from a zero placeholder. Map
        # each array name to its availability mask so the meaningless rows are
        # NaN-filled and downstream consumers can't confound them with real
        # embeddings without filtering on the obs flags.
        avail = {
            "z_ri": hj, "zhat_ri": hj,
            "z_p": hp, "zhat_p": hp,
            "z_r": hr, "zhat_r": hr,
        }
        # Pick the canonical X: the highest-priority projection that exists and
        # has at least one usable (non-placeholder) spot, so X is never all-NaN
        # (which would crash downstream scanpy ops).
        canonical_name = None
        for name, t in (("zhat_ri", zhat_ri), ("zhat_p", zhat_p), ("zhat_r", zhat_r)):
            if t is not None and avail[name].any():
                canonical_name = name
                break
        if canonical_name is None:
            raise ValueError("dump_embeddings=True but no projections produced this run")
        obsm: dict[str, np.ndarray] = {}
        for name, t in (
            ("z_ri", z_ri), ("z_p", z_p), ("z_r", z_r),
            ("zhat_ri", zhat_ri), ("zhat_p", zhat_p), ("zhat_r", zhat_r),
        ):
            if t is None:
                continue
            arr = t.numpy()
            mask = avail[name]
            if not mask.all():
                arr = arr.astype(np.float32, copy=True)
                arr[~mask] = np.nan
            obsm[name] = arr
        # X is just the canonical projection (already NaN-filled in obsm).
        adata = ad.AnnData(X=obsm[canonical_name], obs=obs, obsm=obsm)
        adata.write_h5ad(out_path)


def _aggregate_per_sample(
    rows: list[dict[str, float]],
    masks: list[np.ndarray],
) -> dict[str, float]:
    """Aggregate per-sample mean losses from per-batch rows by re-weighting.

    Each batch row holds the *mean* loss over the whole batch (across all
    samples in that batch). For an unbiased per-sample mean we'd need per-spot
    losses, which ``compute_step`` doesn't expose. The next best thing — and
    what's faithful to how training/val report their numbers — is to weight
    each batch's mean by the count of in-sample spots in that batch.
    """
    keys = ("total", "recon_r", "nb", "align")
    weights = np.array([int(m.sum()) for m in masks], dtype=np.float64)
    w_sum = weights.sum()
    if w_sum <= 0:
        return {k: float("nan") for k in keys}
    # Filter to nonzero-weight rows before the dot product: numpy treats
    # `0 * NaN` as NaN, so a NaN loss in a zero-weight batch would poison the
    # whole aggregate even though the row was meant to be ignored.
    keep = weights > 0
    weights_kept = weights[keep]
    out: dict[str, float] = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=np.float64)
        out[k] = float((vals[keep] * weights_kept).sum() / w_sum)
    return out


# --- Top-level entry ---------------------------------------------------------


def _build_eval_dataset(
    *,
    train_specs: list,
    test_specs: list,
    stats: PreprocStats,
    val_frac: float,
    seed: int,
    split: str,
) -> Dataset:
    if split in ("train", "val"):
        train_ds, val_ds = build_train_val_datasets(
            train_specs, stats=stats, val_frac=val_frac, seed=seed
        )
        return train_ds if split == "train" else val_ds
    if split == "test":
        return build_test_dataset(test_specs, stats=stats)
    raise ValueError(f"unknown split {split!r} (expected 'train', 'val', or 'test')")


def build_evaluator_from_config(
    cfg: dict[str, Any],
    ckpt_path: Path,
    *,
    out_dir: Path,
    split: str = "val",
    dump_embeddings: bool = False,
    batch_size: int | None = None,
) -> Evaluator:
    """Wire data + model + checkpoint into an Evaluator from a config dict."""
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    train_cfg = cfg["train"]

    _set_global_seed(int(train_cfg["seed"]))

    stats = PreprocStats.load(Path(data_cfg["stats_path"]))
    train_specs, test_specs = discover_train_test_specs(
        train_folder=Path(data_cfg["train_folder"]),
        test_folder=Path(data_cfg["test_folder"]) if data_cfg.get("test_folder") else None,
        cache_root=Path(data_cfg["embeddings_cache_root"]),
        modality_overrides=data_cfg.get("modality_overrides") or {},
    )
    ds = _build_eval_dataset(
        train_specs=train_specs,
        test_specs=test_specs,
        stats=stats,
        val_frac=float(data_cfg["val_frac"]),
        seed=int(train_cfg["seed"]),
        split=split,
    )

    loader = DataLoader(
        ds,
        batch_size=int(batch_size if batch_size is not None else train_cfg["batch_size"]),
        shuffle=False,
        drop_last=False,
        collate_fn=collate_spots,
        num_workers=int(train_cfg["num_workers"]),
        pin_memory=torch.cuda.is_available(),
    )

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
    )

    ckpt = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "model_state" not in ckpt:
        raise ValueError(
            f"checkpoint {ckpt_path} is not in the expected format "
            "(dict with 'model_state' key — see Trainer.save_checkpoint)"
        )
    model.load_state_dict(ckpt["model_state"])
    ckpt_epoch = ckpt.get("epoch")
    ckpt_val_total = ckpt.get("val_total")

    return Evaluator(
        model=model,
        loader=loader,
        cfg=cfg,
        out_dir=out_dir,
        ckpt_path=ckpt_path,
        ckpt_epoch=int(ckpt_epoch) if ckpt_epoch is not None else None,
        ckpt_val_total=float(ckpt_val_total) if ckpt_val_total is not None else None,
        split=split,
        dump_embeddings=dump_embeddings,
        sample_id_to_int=stats.sample_id_to_int,
    )


# --- Reporting ---------------------------------------------------------------


def format_summary_lines(result: EvalResult) -> list[str]:
    """Format the EvalResult as human-readable lines (mirrors train print style)."""
    lines: list[str] = []
    meta = result.meta
    lines.append(
        f"[eval] ckpt={meta['ckpt_path']} epoch={meta['ckpt_epoch']} "
        f"split={meta['split']} device={meta['device']} "
        f"n={meta['n_spots_total']}"
    )
    for mode in _STEP_MODES:
        m = result.pooled[mode]
        line = (
            f"[eval] pooled[{mode:>8s}]  total={m['total']:.4f}  "
            f"R={m['recon_r']:.4f}  NB={m['nb']:.4f}  align={m['align']:.4f}"
        )
        lines.append(line)
        if mode == "joint":
            lines.extend(_format_retrieval_lines("pooled", m.get("retrieval", {})))
            lines.extend(_format_recon_lines("pooled", m.get("recon", {})))
    for lib, per_mode in result.per_sample.items():
        n_lib = meta["n_spots_per_sample"].get(lib, 0)
        for mode in _STEP_MODES:
            m = per_mode[mode]
            line = (
                f"[eval] {lib} [{mode:>8s}] n={n_lib}  "
                f"total={m['total']:.4f}  R={m['recon_r']:.4f}  "
                f"NB={m['nb']:.4f}  align={m['align']:.4f}"
            )
            lines.append(line)
            if mode == "joint":
                lines.extend(_format_retrieval_lines(lib, m.get("retrieval", {})))
                lines.extend(_format_recon_lines(lib, m.get("recon", {})))
    return lines


def _format_retrieval_lines(prefix: str, pairs: dict[str, dict[str, float]]) -> list[str]:
    """Format the retrieval block as one line per modality pair."""
    pair_labels = {"ri_p": "RI<->P ", "ri_r": "RI<->R ", "p_r": " P<->R "}
    out: list[str] = []
    for key, label in pair_labels.items():
        b = pairs.get(key)
        if not b or _is_nan(b.get("mean_diag_cos")):
            continue
        out.append(
            f"[eval] {prefix} retr {label}  n={b['n']}  cos={b['mean_diag_cos']:.4f}  "
            f"R@1={b['r_at_1']:.3f}  R@5={b['r_at_5']:.3f}  "
            f"R@10={b['r_at_10']:.3f}  med_rank={b['median_rank']:.1f}"
        )
    return out


def _format_recon_lines(prefix: str, recon: dict[str, dict[str, float]]) -> list[str]:
    """Format the 6-direction recon block as readable lines."""
    out: list[str] = []
    for key, label in _RECON_LABELS.items():
        b = recon.get(key)
        if not b or _is_nan(b.get("mean_spot_cosine")):
            continue
        out.append(
            f"[eval] {prefix} recon {label}  "
            f"cos={b['mean_spot_cosine']:.3f}  "
            f"spot_r mean={b['mean_spot_pearson']:.3f}/med={b['median_spot_pearson']:.3f}  "
            f"ch_r mean={b['mean_channel_pearson']:.3f}/med={b['median_channel_pearson']:.3f}"
        )
    return out


def _is_nan(x: Any) -> bool:
    try:
        return bool(np.isnan(x))
    except TypeError:
        return False


def write_outputs(result: EvalResult, out_dir: Path) -> None:
    """Persist summary.json and eval.log under out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "pooled": result.pooled,
        "per_sample": result.per_sample,
        "meta": result.meta,
    }
    with open(out_dir / "summary.json", "w") as fh:
        json.dump(payload, fh, indent=2, default=_json_default)
    with open(out_dir / "eval.log", "w") as fh:
        for line in format_summary_lines(result):
            fh.write(line + "\n")


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    raise TypeError(f"object of type {type(o).__name__} is not JSON serializable")


__all__: Iterable[str] = (
    "EvalResult",
    "Evaluator",
    "build_evaluator_from_config",
    "format_summary_lines",
    "write_outputs",
)
