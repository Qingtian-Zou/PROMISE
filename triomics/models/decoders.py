"""Decoders: Dec_R (RNA NB) and Dec_P (protein NB)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class DecROutputs:
    """RNA decoder outputs (NB parameters on raw count scale, pre-library-size)."""

    mu: Tensor       # (B, n_genes) >0
    theta: Tensor    # (B, n_genes) >0


@dataclass
class DecPOutputs:
    """Protein decoder outputs (NB parameters on raw count scale)."""

    mu: Tensor       # (B, n_protein) >0
    theta: Tensor    # (B, n_protein) >0


class _NBHead(nn.Module):
    """Shared trunk D→hidden plus per-feature softplus(μ, θ).

    The library-size factor is applied externally (in the loss) so this module
    stays agnostic of the per-batch normalization. θ is softplus + clamped to
    ``theta_min`` for numerical stability.
    """

    def __init__(
        self, D: int, n_out: int, hidden: int, theta_min: float, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.theta_min = theta_min
        trunk: list[nn.Module] = [nn.Linear(D, hidden), nn.GELU(), nn.LayerNorm(hidden)]
        if dropout > 0.0:
            trunk.append(nn.Dropout(dropout))
        self.trunk = nn.Sequential(*trunk)
        self.log_mu_head = nn.Linear(hidden, n_out)
        self.log_theta_head = nn.Linear(hidden, n_out)

    def forward(self, z: Tensor) -> tuple[Tensor, Tensor]:
        h = self.trunk(z)
        mu = torch.nn.functional.softplus(self.log_mu_head(h)) + 1e-8
        theta = torch.nn.functional.softplus(self.log_theta_head(h)).clamp_min(self.theta_min)
        return mu, theta


class DecR(nn.Module):
    """RNA NB decoder: latent ``z`` → per-spot NB (μ, θ) over ``n_genes``."""

    def __init__(
        self, D: int, n_genes: int, hidden: int = 256, theta_min: float = 1e-4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_genes = n_genes
        self.theta_min = theta_min
        self.head = _NBHead(D, n_genes, hidden=hidden, theta_min=theta_min, dropout=dropout)

    def forward(self, z: Tensor) -> DecROutputs:
        mu, theta = self.head(z)
        return DecROutputs(mu=mu, theta=theta)


class DecP(nn.Module):
    """Protein NB decoder: latent ``z`` → per-spot NB (μ, θ) over ``n_protein``."""

    def __init__(
        self, D: int, n_protein: int, hidden: int = 256, theta_min: float = 1e-4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_protein = n_protein
        self.theta_min = theta_min
        self.head = _NBHead(D, n_protein, hidden=hidden, theta_min=theta_min, dropout=dropout)

    def forward(self, z: Tensor) -> DecPOutputs:
        mu, theta = self.head(z)
        return DecPOutputs(mu=mu, theta=theta)
