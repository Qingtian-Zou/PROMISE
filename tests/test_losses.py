"""Unit tests for triomics.losses."""

from __future__ import annotations

import math

import pytest
import torch

from triomics.losses import nb_neg_log_likelihood, symmetric_info_nce


# --- NB ----------------------------------------------------------------------


def test_nb_scalar_and_positive():
    y = torch.tensor([[0.0, 1.0, 5.0]])
    mu = torch.tensor([[0.5, 0.5, 0.5]])
    theta = torch.tensor([[10.0, 10.0, 10.0]])
    lib = torch.tensor([1.0])
    loss = nb_neg_log_likelihood(y, mu, theta, lib)
    assert loss.shape == ()
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0


def test_nb_matches_torch_distribution_total_count_form():
    """Compare against torch.distributions.NegativeBinomial parameterization."""
    torch.manual_seed(0)
    B, P = 8, 5
    y = torch.randint(0, 20, (B, P)).float()
    mu = torch.rand(B, P) * 2.0 + 0.1   # >0
    theta = torch.rand(B, P) * 5.0 + 0.5
    library_size = torch.ones(B)
    ours = nb_neg_log_likelihood(y, mu, theta, library_size)
    mu_eff = mu * library_size.unsqueeze(-1)
    probs = mu_eff / (theta + mu_eff)
    dist = torch.distributions.NegativeBinomial(total_count=theta, probs=probs)
    ref = -dist.log_prob(y).mean()
    assert torch.isclose(ours, ref, atol=1e-4), (ours.item(), ref.item())


def test_nb_library_size_is_stop_grad():
    """Library size must not pass gradient through NB loss."""
    y = torch.tensor([[3.0, 1.0]])
    mu = torch.tensor([[0.5, 0.5]], requires_grad=True)
    theta = torch.tensor([[2.0, 2.0]], requires_grad=True)
    lib = torch.tensor([4.0], requires_grad=True)
    loss = nb_neg_log_likelihood(y, mu, theta, lib)
    loss.backward()
    assert mu.grad is not None
    assert theta.grad is not None
    assert lib.grad is None or torch.all(lib.grad == 0)


def test_nb_shape_mismatch_raises():
    y = torch.zeros(2, 3)
    mu = torch.ones(2, 4)
    theta = torch.ones(2, 4)
    lib = torch.ones(2)
    with pytest.raises(ValueError):
        nb_neg_log_likelihood(y, mu, theta, lib)


# --- InfoNCE -----------------------------------------------------------------


def test_info_nce_identical_pairs_low_loss():
    """When both views are equal, the diagonal logits dominate -> small loss."""
    torch.manual_seed(0)
    z = torch.randn(32, 64)
    z = torch.nn.functional.normalize(z, dim=-1)
    log_tau = torch.tensor(math.log(1.0 / 0.07))
    loss = symmetric_info_nce(z, z, log_tau)
    assert loss.item() < 0.1


def test_info_nce_random_pairs_around_log_n():
    """Random L2-normed pairs ⇒ loss ~ log(N)."""
    torch.manual_seed(0)
    N = 64
    a = torch.nn.functional.normalize(torch.randn(N, 32), dim=-1)
    b = torch.nn.functional.normalize(torch.randn(N, 32), dim=-1)
    log_tau = torch.tensor(0.0)  # logit_scale = 1
    loss = symmetric_info_nce(a, b, log_tau)
    assert math.log(N) - 1.0 < loss.item() < math.log(N) + 1.0


def test_info_nce_batch_size_one_zero_loss():
    log_tau = torch.tensor(0.0)
    a = torch.nn.functional.normalize(torch.randn(1, 16), dim=-1)
    loss = symmetric_info_nce(a, a.clone(), log_tau)
    assert loss.item() == 0.0


def test_info_nce_tau_grad_flows():
    """log_tau gradient is non-zero on a non-degenerate batch."""
    torch.manual_seed(0)
    a = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
    b = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
    log_tau = torch.tensor(math.log(1.0 / 0.07), requires_grad=True)
    loss = symmetric_info_nce(a, b, log_tau)
    loss.backward()
    assert log_tau.grad is not None
    assert log_tau.grad.abs().item() > 0
