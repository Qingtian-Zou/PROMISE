"""Phase-4 encoders: joint RNA+image projection head, protein encoder, RNA encoder."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def _mlp_block(in_dim: int, out_dim: int, dropout: float) -> list[nn.Module]:
    """Linear→GELU→LayerNorm(→Dropout) block used by the EncP/EncR backbones."""
    block: list[nn.Module] = [nn.Linear(in_dim, out_dim), nn.GELU(), nn.LayerNorm(out_dim)]
    if dropout > 0.0:
        block.append(nn.Dropout(dropout))
    return block


def _projection_head(D: int, dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = [nn.Linear(D, D), nn.GELU()]
    if dropout > 0.0:
        layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(D, D))
    return nn.Sequential(*layers)


class MlpRI(nn.Module):
    """Joint RNA+image projection head: Linear(n_joint→D)→GELU→LN→Linear(D→D).

    Input is the per-feature-standardized joint vector of width ``n_joint``.
    Output: raw ``z_RI`` (for reconstruction) and L2-normalized ``zhat_RI`` (for InfoNCE).
    """

    def __init__(self, D: int, n_joint: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.D = D
        self.n_joint = n_joint
        layers: list[nn.Module] = [nn.Linear(n_joint, D), nn.GELU(), nn.LayerNorm(D)]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(D, D))
        self.backbone = nn.Sequential(*layers)
        self.proj = _projection_head(D, dropout)

    def forward(self, e_RI: Tensor) -> tuple[Tensor, Tensor]:
        z = self.backbone(e_RI)
        zhat = torch.nn.functional.normalize(self.proj(z), dim=-1)
        return z, zhat


class EncP(nn.Module):
    """Protein encoder (trained from scratch), feature-mask aware.

    Input: standardized log1p protein vector of width ``n_protein`` over the union
    Ensembl vocabulary, plus a per-protein presence mask. The mask is concatenated
    as extra channels so the encoder can tell a measured zero from an unobserved
    antibody; the first layer therefore takes ``2*n_protein`` inputs.
    Backbone: Linear(2·n_protein→h1)→GELU→LN→Linear(h1→h2)→GELU→LN→Linear(h2→D).
    """

    def __init__(
        self, D: int, n_protein: int, hidden: tuple[int, int] = (256, 256),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.D = D
        self.n_protein = n_protein
        h1, h2 = hidden
        self.backbone = nn.Sequential(
            *_mlp_block(2 * n_protein, h1, dropout),
            *_mlp_block(h1, h2, dropout),
            nn.Linear(h2, D),
        )
        self.proj = _projection_head(D, dropout)

    def forward(self, protein_std: Tensor, feat_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if feat_mask is None:
            # No mask supplied → treat every antibody as observed (fully-observed
            # single-panel input or a synthetic batch).
            feat_mask = torch.ones_like(protein_std)
        else:
            feat_mask = feat_mask.to(protein_std.dtype)
            # Zero unobserved columns so the encoder is invariant to whatever
            # value sits there (apply_standardize_* usually pre-zeroes, but this
            # guarantees the invariant for any caller — see test_protein_mask).
            protein_std = protein_std * feat_mask
        x = torch.cat([protein_std, feat_mask], dim=-1)
        z = self.backbone(x)
        zhat = torch.nn.functional.normalize(self.proj(z), dim=-1)
        return z, zhat


class EncR(nn.Module):
    """RNA encoder (trained from scratch), feature-mask aware.

    Input: standardized log1p RNA vector of width ``n_genes`` over the union gene
    vocabulary, plus a per-gene presence mask. The mask is concatenated as extra
    channels so the encoder can tell a measured zero from an unobserved gene; the
    first layer therefore takes ``2*n_genes`` inputs.
    Backbone: Linear(2·n_genes→h1)→GELU→LN→Linear(h1→h2)→GELU→LN→Linear(h2→D).
    """

    def __init__(
        self, D: int, n_genes: int, hidden: tuple[int, int] = (256, 256),
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.D = D
        self.n_genes = n_genes
        h1, h2 = hidden
        self.backbone = nn.Sequential(
            *_mlp_block(2 * n_genes, h1, dropout),
            *_mlp_block(h1, h2, dropout),
            nn.Linear(h2, D),
        )
        self.proj = _projection_head(D, dropout)

    def forward(self, rna_std: Tensor, feat_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if feat_mask is None:
            # No mask supplied → treat every gene as observed (fully-observed
            # single-panel input or a synthetic batch).
            feat_mask = torch.ones_like(rna_std)
        else:
            feat_mask = feat_mask.to(rna_std.dtype)
            # Zero unobserved columns so the encoder is invariant to whatever
            # value sits there (apply_standardize_* usually pre-zeroes, but this
            # guarantees the invariant for any caller — see test_gene_mask).
            rna_std = rna_std * feat_mask
        x = torch.cat([rna_std, feat_mask], dim=-1)
        z = self.backbone(x)
        zhat = torch.nn.functional.normalize(self.proj(z), dim=-1)
        return z, zhat
