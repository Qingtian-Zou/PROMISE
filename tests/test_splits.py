"""Unit tests for make_train_val_mask."""

from __future__ import annotations

import numpy as np

from triomics.data import make_train_val_mask


def test_split_determinism():
    a_tr, a_val = make_train_val_mask(4169, "lib_A", val_frac=0.10, seed=1337)
    b_tr, b_val = make_train_val_mask(4169, "lib_A", val_frac=0.10, seed=1337)
    assert np.array_equal(a_tr, b_tr)
    assert np.array_equal(a_val, b_val)


def test_split_proportions():
    n = 4169
    tr, val = make_train_val_mask(n, "lib_A", val_frac=0.10)
    assert int(val.sum()) == round(n * 0.10)
    assert int(tr.sum()) == n - int(val.sum())
    assert np.all(tr | val) and not np.any(tr & val)


def test_split_per_sample_independence():
    tr_a, val_a = make_train_val_mask(4169, "lib_A", val_frac=0.10, seed=1337)
    tr_b, val_b = make_train_val_mask(4169, "lib_B", val_frac=0.10, seed=1337)
    assert not np.array_equal(val_a, val_b)


def test_split_seed_sensitivity():
    _, val_a = make_train_val_mask(4169, "lib_A", val_frac=0.10, seed=1337)
    _, val_b = make_train_val_mask(4169, "lib_A", val_frac=0.10, seed=4242)
    assert not np.array_equal(val_a, val_b)
