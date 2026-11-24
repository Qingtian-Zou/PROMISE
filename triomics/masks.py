"""Shared per-direction modality-availability masks.

Single source of truth for *which spots* each cross-modality direction is
allowed to touch. The training loss (``TriOmicsFM.compute_step``) and the eval
metrics (``triomics.eval``) must restrict every direction to the **same** spot
population to stay comparable; spelling the intersections out twice invites
silent drift where one is updated (new modality, dropout interaction) but the
other is not. Keep the rule here, used by both.

Every flow latent and every count target is gated by exactly one per-spot
availability flag:

    ri → has_joint,   p → has_protein,   r → has_rna

From that single table both kinds of direction fall out:

* A recon/NB direction ``X_from_Y`` (decode modality X from the flow-Y latent)
  is valid only where flow Y's latent is real (``FLOW_FLAG[Y]``) **and** the
  modality-X count target is real (``FLOW_FLAG[X]``) — i.e. ``mask(X, Y)``.
* A retrieval/align pair ``A_B`` is valid only where both flows' projections
  are real — i.e. ``mask(A, B)``.

When the two tokens coincide (``r_from_r``, ``p_from_p``) the intersection
collapses to that single flag, matching the hand-written behavior these
constants replace.
"""

from __future__ import annotations

from typing import Mapping

from torch import Tensor

# flow / modality token -> name of its per-spot availability flag
FLOW_FLAG: dict[str, str] = {
    "ri": "has_joint",
    "p": "has_protein",
    "r": "has_rna",
}

# recon/NB directions, as ``X_from_Y`` -> (target modality X, source flow Y)
RECON_DIRECTIONS: dict[str, tuple[str, str]] = {
    "r_from_ri": ("r", "ri"),
    "r_from_p": ("r", "p"),
    "r_from_r": ("r", "r"),
    "p_from_ri": ("p", "ri"),
    "p_from_p": ("p", "p"),
    "p_from_r": ("p", "r"),
}

# retrieval/align pairs, as ``A_B`` -> (flow A, flow B)
PAIR_DIRECTIONS: dict[str, tuple[str, str]] = {
    "ri_p": ("ri", "p"),
    "ri_r": ("ri", "r"),
    "p_r": ("p", "r"),
}


def direction_mask(flags: Mapping[str, Tensor], a: str, b: str) -> Tensor:
    """Per-spot boolean mask for the direction relating tokens ``a`` and ``b``.

    ``flags`` maps flag name (``has_joint`` / ``has_protein`` / ``has_rna``) to
    its per-spot bool tensor. ``a`` / ``b`` are tokens from :data:`FLOW_FLAG`:
    pass ``(X, Y)`` for a recon direction ``X_from_Y`` or ``(A, B)`` for a
    retrieval pair ``A_B``. The result is the intersection of the two tokens'
    availability flags (a single flag when ``a == b``).
    """
    return flags[FLOW_FLAG[a]] & flags[FLOW_FLAG[b]]
