"""Minimal torch.distributed helpers for single-node multi-GPU training.

Launched via ``torchrun`` (which sets ``RANK`` / ``WORLD_SIZE`` / ``LOCAL_RANK``):

    torchrun --standalone --nproc_per_node=<N_GPUS> scripts/run_train.py --config <cfg>

``setup_distributed`` initializes the process group (NCCL on CUDA, Gloo on CPU)
and returns a ``DistInfo``; when no torchrun env is present it returns a
single-process ``DistInfo`` and the rest of the code runs unchanged. The trainer
uses these to: shard the data (``DistributedSampler``), wrap the model in
``DistributedDataParallel``, all-reduce epoch metrics, and restrict checkpoint /
history writes to rank 0.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistInfo:
    rank: int
    world_size: int
    local_rank: int
    device: torch.device

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def setup_distributed(device_pref: str = "cuda") -> DistInfo:
    """Init the process group from the torchrun env, or no-op for a single proc.

    ``device_pref`` mirrors ``train.device`` (``cuda`` / ``cpu``); CUDA falls back
    to CPU/Gloo when unavailable. Safe to call exactly once per process.
    """
    world_size = _env_int("WORLD_SIZE", 1)
    rank = _env_int("RANK", 0)
    local_rank = _env_int("LOCAL_RANK", 0)

    use_cuda = device_pref == "cuda" and torch.cuda.is_available()

    if world_size > 1:
        backend = "nccl" if use_cuda else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        if use_cuda:
            torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}") if use_cuda else torch.device("cpu")
    else:
        device = torch.device("cuda:0") if use_cuda else torch.device("cpu")

    return DistInfo(rank=rank, world_size=world_size, local_rank=local_rank, device=device)


def cleanup_distributed() -> None:
    """Destroy the process group if one was initialized."""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def all_reduce_sum(tensor: torch.Tensor) -> torch.Tensor:
    """In-place sum-all-reduce across ranks (no-op when not distributed)."""
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor
