"""Top-level tri-omics FM with modality-dropout-aware compute_step()."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn

from ..losses import (
    masked_mean,
    nb_neg_log_likelihood_per_spot,
    symmetric_info_nce,
)
from ..masks import direction_mask
from .decoders import DecP, DecPOutputs, DecR, DecROutputs
from .encoders import EncP, EncR, MlpRI

StepMode = Literal["joint", "drop_ri", "drop_p", "drop_r"]


@dataclass
class StepIntermediates:
    """Joint-mode encoder/decoder outputs, kept so eval can avoid a second forward.

    Only populated when ``compute_step(..., collect_intermediates=True)`` is
    called on ``step_mode='joint'``. All tensors are detached and on the input
    device. Latents (and projections) for any flow that is disabled in the
    current branch — or that lacks data for the full batch (``has_joint`` all
    False) — are ``None``. ``r_from_*`` / ``p_from_*`` carry NB ``mu`` / ``theta``
    over the modeled gene / protein vocab.

    ``has_joint`` / ``has_protein`` / ``has_rna`` are the per-spot availability
    masks consumed by the model; downstream consumers (eval, retrieval) use
    them to slice each flow's latents / projections to the spots that actually
    carry that modality.
    """

    z_ri: Tensor | None
    zhat_ri: Tensor | None
    z_p: Tensor | None
    zhat_p: Tensor | None
    z_r: Tensor | None
    zhat_r: Tensor | None
    r_from_ri: "DecROutputs | None"
    r_from_p: "DecROutputs | None"
    r_from_r: "DecROutputs | None"
    p_from_ri: "DecPOutputs | None"
    p_from_p: "DecPOutputs | None"
    p_from_r: "DecPOutputs | None"
    has_joint: Tensor | None
    has_protein: Tensor | None
    has_rna: Tensor | None


@dataclass
class StepOutputs:
    """One training/validation step's loss components.

    All loss tensors are 0-d (scalar). ``total`` is the weighted sum used for
    backprop. ``align`` is the mean of the active alignment pairs (zero when
    no pair has ≥2 spots). ``intermediates`` is only populated when
    ``collect_intermediates=True`` (joint mode).

    Loss-name backstory: ``recon_r`` is the RNA NB term and ``nb`` is the
    protein NB term — kept under the historical name so existing logs/checkpoints
    parse without translation.
    """

    total: Tensor
    recon_r: Tensor
    nb: Tensor
    align: Tensor
    step_mode: str
    batch_size: int
    intermediates: "StepIntermediates | None" = None

    def as_metrics_dict(self, include_batch_size: bool = False) -> dict[str, float]:
        """Flatten the loss components to a plain dict of Python floats.

        This forces a GPU->CPU sync (one per scalar); callers on the hot training
        path should prefer ``loss_vector`` to accumulate on device and sync once
        per epoch instead of once per step.
        """
        out: dict[str, float] = {
            "total": float(self.total.item()),
            "recon_r": float(self.recon_r.item()),
            "nb": float(self.nb.item()),
            "align": float(self.align.item()),
        }
        if include_batch_size:
            out["batch_size"] = self.batch_size
        return out

    def loss_vector(self) -> Tensor:
        """The four loss components stacked into one detached ``(4,)`` tensor.

        Order matches ``triomics.train._LOSS_KEYS`` (total, recon_r, nb, align).
        Stays on device so the trainer can accumulate a weighted sum without a
        per-step sync; the single ``.item()``/``.tolist()`` happens at epoch end.
        """
        return torch.stack([self.total, self.recon_r, self.nb, self.align]).detach()


@dataclass(frozen=True)
class LossWeights:
    lambda_R_NB: float = 1.0
    lambda_P_NB: float = 1.0
    lambda_align: float = 0.5


class TriOmicsFM(nn.Module):
    """Three-flow tri-omics FM: joint RI projection + protein encoder + RNA encoder + 2 NB decoders.

    Four forward modes — joint / drop_ri / drop_p / drop_r — implement the
    modality-dropout schedule. Sampling lives in the training loop (this module
    stays deterministic given an explicit ``step_mode``).

    Per-spot ``has_joint`` / ``has_protein`` / ``has_rna`` flags mask data
    availability of each flow independently of the dropout schedule. A spot
    missing a modality contributes 0 to every NB term sourced from or targeting
    it and is excluded from InfoNCE pairs that involve it. Training samples
    always carry rna + protein, so only ``has_joint`` varies during training;
    the protein/rna flags fire only on held-out test samples.
    """

    def __init__(
        self,
        D: int,
        n_joint: int,
        n_protein: int,
        n_genes: int,
        enc_p_hidden: tuple[int, int] = (256, 256),
        enc_r_hidden: tuple[int, int] = (256, 256),
        dec_r_hidden: int = 256,
        dec_p_hidden: int = 256,
        dropout: float = 0.0,
        tau_init: float = 0.07,
        theta_min: float = 1e-4,
        loss_weights: LossWeights | None = None,
        rna_mu=None,
        rna_sigma=None,
    ) -> None:
        super().__init__()
        self.D = D
        self.n_joint = n_joint
        self.n_protein = n_protein
        self.n_genes = n_genes
        self.weights = loss_weights or LossWeights()

        # Per-gene log1p standardization stats (from PreprocStats). Registered as
        # buffers so they ride the model's .to(device) / state_dict and let
        # ``compute_step`` standardize raw RNA counts *on device* — the dataset no
        # longer materializes a dense (n_spots, n_genes) ``rna_std`` array. Default
        # to identity (mu=0, sigma=1) when not supplied so a model built without
        # stats and then ``load_state_dict``-ed (eval / infer) picks them up from
        # the checkpoint.
        mu = torch.zeros(n_genes, dtype=torch.float32) if rna_mu is None else torch.as_tensor(rna_mu, dtype=torch.float32)
        sigma = torch.ones(n_genes, dtype=torch.float32) if rna_sigma is None else torch.as_tensor(rna_sigma, dtype=torch.float32)
        self.register_buffer("rna_mu", mu)
        self.register_buffer("rna_sigma", sigma)

        self.enc_ri = MlpRI(D, n_joint=n_joint, dropout=dropout)
        self.enc_p = EncP(D, n_protein=n_protein, hidden=enc_p_hidden, dropout=dropout)
        self.enc_r = EncR(D, n_genes=n_genes, hidden=enc_r_hidden, dropout=dropout)
        self.dec_r = DecR(D, n_genes=n_genes, hidden=dec_r_hidden, theta_min=theta_min, dropout=dropout)
        self.dec_p = DecP(D, n_protein=n_protein, hidden=dec_p_hidden, theta_min=theta_min, dropout=dropout)

        # CLIP-style logit-scale (named log_tau per Phase-2 plan).
        self.log_tau = nn.Parameter(torch.tensor(math.log(1.0 / tau_init), dtype=torch.float32))

    def forward(
        self,
        batch: dict[str, Tensor],
        step_mode: StepMode = "joint",
        collect_intermediates: bool = False,
    ) -> StepOutputs:
        """Alias for ``compute_step`` so the training step runs through
        ``nn.Module.__call__``.

        Routing the step through ``forward`` is what lets
        ``DistributedDataParallel`` (and ``torch.compile``) wrap the model: DDP
        installs its gradient-allreduce hooks on the module's ``forward``, so the
        trainer must call ``model(batch, ...)`` rather than ``compute_step``
        directly. Eval / inference keep calling ``compute_step`` (no DDP there).
        """
        return self.compute_step(
            batch, step_mode=step_mode, collect_intermediates=collect_intermediates
        )

    # --- Encoding ---------------------------------------------------------

    def encode_ri(self, joint_emb: Tensor) -> tuple[Tensor, Tensor]:
        return self.enc_ri(joint_emb)

    def encode_p(self, protein_std: Tensor, feat_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        return self.enc_p(protein_std, feat_mask)

    def encode_r(self, rna_std: Tensor, feat_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        return self.enc_r(rna_std, feat_mask)

    # --- Step computation -------------------------------------------------

    def compute_step(
        self,
        batch: dict[str, Tensor],
        step_mode: StepMode = "joint",
        collect_intermediates: bool = False,
    ) -> StepOutputs:
        """Run one training step under a given modality-dropout branch.

        Branch contracts (subject to per-spot availability masking on
        ``has_joint`` / ``has_protein`` / ``has_rna``):
        * ``joint``   — all three encoders, both decoders fired on each latent,
                        InfoNCE active for every modality pair that has ≥2
                        spots with both observations available.
        * ``drop_ri`` — Enc_RI skipped; Enc_P + Enc_R only. (P↔R) InfoNCE only.
        * ``drop_p``  — Enc_P skipped; Enc_RI + Enc_R only. (RI↔R) InfoNCE on
                        the joint∧rna sub-batch.
        * ``drop_r``  — Enc_R skipped; Enc_RI + Enc_P only. (RI↔P) InfoNCE on
                        the joint∧protein sub-batch.

        For every recon term, the loss is the mean over the *active source
        latents* (e.g. 3 in joint mode, 2 in any drop_* mode). Each
        ``X_from_Y`` NB term is masked to the spots carrying both the source
        modality Y and the target modality X (``has_joint`` / ``has_protein`` /
        ``has_rna`` intersected); a term over zero surviving spots is dropped
        from the average rather than folded in as a hard zero. The encoders /
        decoders still run on the full batch so ``intermediates`` carries
        full-shape tensors. Each InfoNCE pair is likewise restricted to spots
        carrying both modalities and guarded by ``>= 2`` surviving spots.

        Training samples always carry rna + protein, so ``has_protein`` /
        ``has_rna`` are all-True there and the masking reduces to the prior
        ``has_joint``-only behavior; the protein/rna masks only ever fire on
        held-out test samples that lack a modality.

        When ``collect_intermediates=True`` and ``step_mode='joint'``, the
        encoder/decoder outputs are attached to ``StepOutputs.intermediates``
        so eval can compute retrieval + recon metrics without a second forward.
        Flows disabled by ``step_mode`` show up as ``None`` in the
        intermediates; flows active in the current ``step_mode`` always have
        full-shape ``(B, ...)`` tensors there.
        """
        e_RI = batch["joint_emb"]
        protein_std = batch["protein_std"]
        protein_raw = batch["protein_raw"]
        rna_raw = batch["rna_raw"]
        # Per-feature presence masks over the union RNA / protein vocabularies.
        # Absent (legacy / synthetic single-panel batches) → encode_* / the NB
        # loss treat every feature as observed, reducing to pre-union behavior.
        rna_feat_mask = batch.get("rna_feat_mask")
        protein_feat_mask = batch.get("protein_feat_mask")
        # Standardize RNA on device from the raw counts (log1p + per-gene z-score,
        # zeroing unobserved genes) — identical math to
        # ``triomics.data.preprocess.apply_standardize_rna`` but computed here so
        # the dataset only carries sparse raw counts. A batch that still ships a
        # precomputed ``rna_std`` (legacy / hand-built test batches) is honored.
        rna_std = batch.get("rna_std")
        if rna_std is None:
            rna_std = (torch.log1p(rna_raw) - self.rna_mu) / self.rna_sigma
            if rna_feat_mask is not None:
                rna_std = rna_std * rna_feat_mask.to(rna_std.dtype)
        batch_size = e_RI.size(0)
        protein_libsize = protein_raw.sum(dim=-1)
        rna_libsize = rna_raw.sum(dim=-1)

        def _avail(name: str) -> Tensor:
            # Strict: collate_spots always supplies has_joint/has_protein/has_rna.
            # A missing key is a loader-contract violation, not a back-compat case
            # — defaulting it to all-True would silently train per-modality losses
            # over zero-placeholder rows as if they were real data. Surface it.
            if name not in batch:
                raise KeyError(
                    f"batch is missing required availability flag {name!r}; "
                    "the data loader (collate_spots) must supply has_joint / "
                    "has_protein / has_rna for every batch"
                )
            return batch[name].to(dtype=torch.bool, device=e_RI.device)

        # Per-spot data-availability masks. Training samples always carry both
        # rna and protein, so has_protein / has_rna are all-True there and the
        # masking below reduces to today's has_joint-only behavior; they only
        # ever go False on held-out test samples that lack a modality.
        has_joint = _avail("has_joint")
        has_protein = _avail("has_protein")
        has_rna = _avail("has_rna")

        if step_mode == "joint":
            use_ri, use_p, use_r = True, True, True
        elif step_mode == "drop_ri":
            use_ri, use_p, use_r = False, True, True
        elif step_mode == "drop_p":
            use_ri, use_p, use_r = True, False, True
        elif step_mode == "drop_r":
            use_ri, use_p, use_r = True, True, False
        else:
            raise ValueError(f"unknown step_mode {step_mode!r}")

        # Availability masks gate z_ri-sourced losses; they do NOT short-circuit
        # use_ri. Keeping use_ri active even when no spot has joint data means
        # the RI intermediates always have full-batch shape so eval/dump
        # consumers can index them with the same masks they use for rna_raw /
        # protein_raw (otherwise concatenating per-batch intermediates loses
        # rows for any batch whose has_joint sum is 0). The RI-bearing losses
        # are still masked to zero and InfoNCE pairs are guarded by a masked
        # pair-count >= 2 below.

        # --- Encoders --------------------------------------------------------
        z_ri = zhat_ri = None
        z_p = zhat_p = None
        z_r = zhat_r = None
        if use_ri:
            z_ri, zhat_ri = self.encode_ri(e_RI)
        if use_p:
            z_p, zhat_p = self.encode_p(protein_std, protein_feat_mask)
        if use_r:
            z_r, zhat_r = self.encode_r(rna_std, rna_feat_mask)

        # --- Decoders + per-source NB losses --------------------------------
        r_terms: list[Tensor] = []
        r_incs: list[Tensor] = []
        p_terms: list[Tensor] = []
        p_incs: list[Tensor] = []
        r_from_ri = p_from_ri = None
        r_from_p = p_from_p = None
        r_from_r = p_from_r = None

        # Each ``X_from_Y`` NB term is meaningful only for spots that carry both
        # the *source* modality Y (so its latent is real, not a zero
        # placeholder) and the *target* modality X (so the count target is
        # real). The term must be averaged over only the *non-empty* directions.
        # Rather than ``int(mask.sum().item()) == 0`` — a per-direction GPU->CPU
        # sync that serialized the step ~6×/batch — we keep this branchless: always
        # compute the masked-mean (``masked_mean`` already returns 0 when no spot
        # survives) plus a 0/1 inclusion weight, then divide the summed terms by
        # the summed weights. With all-True availability (training) every weight is
        # 1 and this reduces to the prior mean-over-directions exactly. Masks come
        # from the shared ``triomics.masks`` table so the loss and the eval metrics
        # tracking it can never drift apart.
        flags = {"has_joint": has_joint, "has_protein": has_protein, "has_rna": has_rna}

        def _add_nb(terms, incs, y, dec_out, libsize, mask, feat_mask=None) -> None:
            per_spot = nb_neg_log_likelihood_per_spot(
                y, dec_out.mu, dec_out.theta, libsize, feat_mask=feat_mask
            )
            terms.append(masked_mean(per_spot, mask))
            incs.append((mask.sum() > 0).to(per_spot.dtype))

        # RNA / protein targets score only the features each spot measured, via
        # ``rna_feat_mask`` / ``protein_feat_mask``; the union vocabularies' zero
        # placeholders for unobserved features are excluded from the NB mean.
        if use_ri:
            r_from_ri = self.dec_r(z_ri)
            p_from_ri = self.dec_p(z_ri)
            _add_nb(r_terms, r_incs, rna_raw, r_from_ri, rna_libsize, direction_mask(flags, "r", "ri"), rna_feat_mask)
            _add_nb(p_terms, p_incs, protein_raw, p_from_ri, protein_libsize, direction_mask(flags, "p", "ri"), protein_feat_mask)
        if use_p:
            r_from_p = self.dec_r(z_p)
            p_from_p = self.dec_p(z_p)
            _add_nb(r_terms, r_incs, rna_raw, r_from_p, rna_libsize, direction_mask(flags, "r", "p"), rna_feat_mask)
            _add_nb(p_terms, p_incs, protein_raw, p_from_p, protein_libsize, direction_mask(flags, "p", "p"), protein_feat_mask)
        if use_r:
            r_from_r = self.dec_r(z_r)
            p_from_r = self.dec_p(z_r)
            _add_nb(r_terms, r_incs, rna_raw, r_from_r, rna_libsize, direction_mask(flags, "r", "r"), rna_feat_mask)
            _add_nb(p_terms, p_incs, protein_raw, p_from_r, protein_libsize, direction_mask(flags, "p", "r"), protein_feat_mask)

        zero = e_RI.new_zeros(())

        def _weighted(terms, incs):
            if not terms:
                return zero
            return torch.stack(terms).sum() / torch.stack(incs).sum().clamp_min(1.0)

        loss_recon_r = _weighted(r_terms, r_incs)
        loss_nb = _weighted(p_terms, p_incs)

        # --- Alignment (3 pairs in joint, 1 pair in drop_* modes) -----------
        # Each InfoNCE pair (A, B) is restricted to spots carrying *both*
        # modalities, so a placeholder-encoded projection can't become a false
        # positive in the contrastive matrix. With all-True availability these
        # reduce to has_joint (RI pairs) / the full batch (P↔R), as before.
        # Branchless like the NB terms: ``symmetric_info_nce`` already returns 0
        # for a sub-batch of <2 spots, and the ``>= 2`` inclusion weight matches
        # that threshold, so summing terms / summing weights reproduces the prior
        # "mean over pairs with ≥2 spots" without an ``.item()`` sync per pair.
        # (The boolean indexing ``zhat[mask]`` keeps its intrinsic device gather,
        # unchanged from before.) ``use_*`` are plain Python bools — no sync.
        align_terms: list[Tensor] = []
        align_incs: list[Tensor] = []
        ri_p_mask = direction_mask(flags, "ri", "p")
        ri_r_mask = direction_mask(flags, "ri", "r")
        p_r_mask = direction_mask(flags, "p", "r")

        def _add_align(active: bool, za, zb, mask) -> None:
            if not active:
                return
            align_terms.append(symmetric_info_nce(za[mask], zb[mask], self.log_tau))
            align_incs.append((mask.sum() >= 2).to(self.log_tau.dtype))

        _add_align(use_ri and use_p, zhat_ri, zhat_p, ri_p_mask)
        _add_align(use_ri and use_r, zhat_ri, zhat_r, ri_r_mask)
        _add_align(use_p and use_r, zhat_p, zhat_r, p_r_mask)

        loss_align = _weighted(align_terms, align_incs)

        intermediates: StepIntermediates | None = None
        if collect_intermediates:
            intermediates = StepIntermediates(
                z_ri=z_ri.detach() if z_ri is not None else None,
                zhat_ri=zhat_ri.detach() if zhat_ri is not None else None,
                z_p=z_p.detach() if z_p is not None else None,
                zhat_p=zhat_p.detach() if zhat_p is not None else None,
                z_r=z_r.detach() if z_r is not None else None,
                zhat_r=zhat_r.detach() if zhat_r is not None else None,
                r_from_ri=_detach_dec(r_from_ri),
                r_from_p=_detach_dec(r_from_p),
                r_from_r=_detach_dec(r_from_r),
                p_from_ri=_detach_dec(p_from_ri),
                p_from_p=_detach_dec(p_from_p),
                p_from_r=_detach_dec(p_from_r),
                has_joint=has_joint.detach(),
                has_protein=has_protein.detach(),
                has_rna=has_rna.detach(),
            )

        w = self.weights
        total = (
            w.lambda_R_NB * loss_recon_r
            + w.lambda_P_NB * loss_nb
            + w.lambda_align * loss_align
        )

        return StepOutputs(
            total=total,
            recon_r=loss_recon_r.detach(),
            nb=loss_nb.detach(),
            align=loss_align.detach(),
            step_mode=step_mode,
            batch_size=batch_size,
            intermediates=intermediates,
        )

    def sample_step_mode(self, p_dropout: float, generator: torch.Generator | None = None) -> StepMode:
        """Sample one of joint / drop_ri / drop_p / drop_r with a uniform-drop schedule.

        ``p_dropout`` is the total single-modality probability, split equally
        across the three drop branches (so ``p_dropout=0.30`` → 10% drop_ri,
        10% drop_p, 10% drop_r, 70% joint).
        """
        if not 0.0 <= p_dropout <= 1.0:
            raise ValueError(f"p_dropout must be in [0,1]; got {p_dropout}")
        r = torch.rand((), generator=generator).item()
        third = p_dropout / 3.0
        if r < third:
            return "drop_ri"
        if r < 2.0 * third:
            return "drop_p"
        if r < p_dropout:
            return "drop_r"
        return "joint"


def _detach_dec(x):
    if x is None:
        return None
    return type(x)(mu=x.mu.detach(), theta=x.theta.detach())
