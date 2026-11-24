"""Phase-4 losses: NB log-likelihood, symmetric InfoNCE."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def _nb_log_likelihood(
    y: Tensor,
    mu: Tensor,
    theta: Tensor,
    library_size: Tensor,
    eps: float = 1e-8,
) -> Tensor:
    """Per-element NB log-likelihood, shape ``(B, channels)``.

    Parameterization: ``y ~ NB(mean = library_size * mu, dispersion = theta)``;
    ``var = mean + mean^2 / theta``. The library size is treated as data
    (``stop_grad`` enforced via ``.detach()`` so the size factor is not
    differentiable through the network).
    """
    if y.shape != mu.shape:
        raise ValueError(f"NB shape mismatch: y={y.shape}, mu={mu.shape}")
    if mu.shape != theta.shape:
        raise ValueError(f"NB shape mismatch: mu={mu.shape}, theta={theta.shape}")
    if library_size.dim() == 1:
        library_size = library_size.unsqueeze(-1)  # (B,) -> (B, 1) for broadcast
    mu_eff = library_size.detach() * mu + eps  # > 0 because mu > 0 and lib >= 0
    log_theta = torch.log(theta)
    log_mu_eff = torch.log(mu_eff)
    log_theta_mu = torch.log(theta + mu_eff)
    return (
        torch.lgamma(y + theta)
        - torch.lgamma(theta)
        - torch.lgamma(y + 1.0)
        + theta * (log_theta - log_theta_mu)
        + y * (log_mu_eff - log_theta_mu)
    )


def nb_neg_log_likelihood(
    y: Tensor,
    mu: Tensor,
    theta: Tensor,
    library_size: Tensor,
    eps: float = 1e-8,
) -> Tensor:
    """Mean NB negative log-likelihood over (batch, channels)."""
    return -_nb_log_likelihood(y, mu, theta, library_size, eps=eps).mean()


def nb_neg_log_likelihood_per_spot(
    y: Tensor,
    mu: Tensor,
    theta: Tensor,
    library_size: Tensor,
    eps: float = 1e-8,
    feat_mask: Tensor | None = None,
) -> Tensor:
    """Per-spot mean NB negative log-likelihood, shape ``(B,)``.

    Mean is taken over the feature dimension only; the spot dim is kept so the
    caller can mask spots whose source modality is unavailable (e.g. the joint
    embedding for RNA-protein-only spots).

    ``feat_mask`` (a ``(B, C)`` bool/float mask) restricts the per-feature mean
    to observed features: with a union vocabulary a sample may not measure every
    gene, and its unobserved columns carry a zero placeholder that must not be
    scored. When ``None`` the mean is over all features (today's behavior).
    """
    nll = -_nb_log_likelihood(y, mu, theta, library_size, eps=eps)
    if feat_mask is None:
        return nll.mean(dim=-1)
    fm = feat_mask.to(nll.dtype)
    denom = fm.sum(dim=-1).clamp_min(1.0)
    return (nll * fm).sum(dim=-1) / denom


def masked_mean(per_spot_loss: Tensor, mask: Tensor) -> Tensor:
    """Mean of ``per_spot_loss`` restricted to ``mask=True`` spots.

    Returns a 0-d tensor. If no spots are unmasked, returns 0 (with grad-free
    zero) — the caller is responsible for skipping the corresponding decoder
    pass when the whole batch lacks the source modality.
    """
    if per_spot_loss.shape != mask.shape:
        raise ValueError(
            f"masked_mean shape mismatch: loss={per_spot_loss.shape}, mask={mask.shape}"
        )
    mask_f = mask.to(per_spot_loss.dtype)
    denom = mask_f.sum().clamp_min(1.0)
    return (per_spot_loss * mask_f).sum() / denom


def symmetric_info_nce(
    zhat_a: Tensor,
    zhat_b: Tensor,
    log_tau: Tensor,
) -> Tensor:
    """Symmetric InfoNCE between two L2-normalized batches with learnable τ.

    CLIP convention: the learnable parameter ``log_tau`` is ``log(logit_scale)``;
    the effective temperature in the conventional "divide by temperature" form
    is ``1/exp(log_tau)``. With the plan's init ``log_tau = log(1/0.07) ≈ 2.659``
    we get ``logit_scale ≈ 14.3``, i.e., the standard SimCLR/CLIP τ = 0.07.

    Returns the average of the two cross-entropies (a→b and b→a) using the
    diagonal as the positive pair. Skipped (zero loss) for batches of size <2.
    """
    if zhat_a.shape != zhat_b.shape:
        raise ValueError(f"InfoNCE shape mismatch: a={zhat_a.shape}, b={zhat_b.shape}")
    n = zhat_a.size(0)
    if n < 2:
        # InfoNCE needs ≥2 spots to have any negatives; skip silently with zero loss.
        return zhat_a.new_zeros(())
    logit_scale = torch.exp(log_tau)
    logits = zhat_a @ zhat_b.t() * logit_scale
    targets = torch.arange(n, device=zhat_a.device)
    loss_ab = F.cross_entropy(logits, targets)
    loss_ba = F.cross_entropy(logits.t(), targets)
    return 0.5 * (loss_ab + loss_ba)
