"""Deterministic per-sample train/val mask construction."""

from __future__ import annotations

import hashlib

import numpy as np


def _derive_seed(seed: int, library_id: str) -> int:
    digest = hashlib.blake2b(f"{seed}:{library_id}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def make_train_val_mask(
    n_spots: int,
    library_id: str,
    val_frac: float = 0.10,
    seed: int = 1337,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_mask, val_mask) boolean arrays of length n_spots.

    Deterministic across processes and DataLoader workers (no reliance on
    Python hash randomization or dict order) — the per-sample RNG seed is
    derived as `blake2b("{seed}:{library_id}")`.
    """
    rng = np.random.default_rng(_derive_seed(seed, library_id))
    perm = rng.permutation(n_spots)
    n_val = int(round(n_spots * val_frac))
    val_idx = perm[:n_val]
    train_mask = np.ones(n_spots, dtype=bool)
    train_mask[val_idx] = False
    val_mask = ~train_mask
    return train_mask, val_mask
