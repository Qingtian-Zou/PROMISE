"""Unit tests for triomics.models — shapes, gradient flow, modality-dropout branches."""

from __future__ import annotations

import math

import pytest
import torch

from triomics.models import DecP, DecR, EncP, EncR, MlpRI, TriOmicsFM


D = 64                # small dim for fast tests
N_JOINT_T = 512       # matches the real Visium embeddings used in fixtures
N_PROTEIN_T = 35
N_GENES_T = 128


def _fake_batch(B: int = 8, all_has_joint: bool = True) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    has_joint = torch.ones(B, dtype=torch.bool) if all_has_joint else torch.zeros(B, dtype=torch.bool)
    return {
        "joint_emb": torch.randn(B, N_JOINT_T, generator=g),
        "has_joint": has_joint,
        "protein_std": torch.randn(B, N_PROTEIN_T, generator=g),
        "protein_raw": torch.randint(0, 50, (B, N_PROTEIN_T), generator=g).float(),
        "has_protein": torch.ones(B, dtype=torch.bool),
        "rna_std": torch.randn(B, N_GENES_T, generator=g),
        "rna_raw": torch.randint(0, 50, (B, N_GENES_T), generator=g).float(),
        # Fully-observed gene mask (single-panel synthetic batch); exercises the
        # union-vocab masked path with an all-True mask.
        "rna_feat_mask": torch.ones(B, N_GENES_T, dtype=torch.bool),
        "has_rna": torch.ones(B, dtype=torch.bool),
    }


def _make_model(**kwargs) -> TriOmicsFM:
    return TriOmicsFM(
        D=D, n_joint=N_JOINT_T, n_protein=N_PROTEIN_T, n_genes=N_GENES_T, **kwargs
    )


# --- Component shapes --------------------------------------------------------


def test_mlp_ri_shapes_and_normalization():
    enc = MlpRI(D, n_joint=N_JOINT_T)
    e = torch.randn(4, N_JOINT_T)
    z, zhat = enc(e)
    assert z.shape == (4, D)
    assert zhat.shape == (4, D)
    norms = zhat.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(4), atol=1e-5)


def test_enc_p_shapes_and_normalization():
    enc = EncP(D, n_protein=N_PROTEIN_T)
    protein = torch.randn(3, N_PROTEIN_T)
    z, zhat = enc(protein)
    assert z.shape == (3, D)
    assert zhat.shape == (3, D)
    norms = zhat.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(3), atol=1e-5)


def test_enc_r_shapes_and_normalization():
    enc = EncR(D, n_genes=N_GENES_T)
    rna = torch.randn(3, N_GENES_T)
    z, zhat = enc(rna)
    assert z.shape == (3, D)
    assert zhat.shape == (3, D)
    norms = zhat.norm(dim=-1)
    assert torch.allclose(norms, torch.ones(3), atol=1e-5)


def test_dec_r_shapes_and_positivity():
    dec = DecR(D, n_genes=N_GENES_T)
    z = torch.randn(5, D)
    out = dec(z)
    assert out.mu.shape == (5, N_GENES_T)
    assert out.theta.shape == (5, N_GENES_T)
    assert (out.mu > 0).all()
    assert (out.theta >= 1e-4 - 1e-8).all()


def test_dec_p_shapes_and_positivity():
    dec = DecP(D, n_protein=N_PROTEIN_T)
    z = torch.randn(5, D)
    out = dec(z)
    assert out.mu.shape == (5, N_PROTEIN_T)
    assert out.theta.shape == (5, N_PROTEIN_T)
    assert (out.mu > 0).all()
    assert (out.theta >= 1e-4 - 1e-8).all()


# --- Full forward in all step modes -----------------------------------------


@pytest.mark.parametrize("mode", ["joint", "drop_ri", "drop_p", "drop_r"])
def test_compute_step_finite_loss(mode):
    model = _make_model()
    batch = _fake_batch(B=8)
    out = model.compute_step(batch, step_mode=mode)
    assert torch.isfinite(out.total)
    assert out.total.requires_grad
    assert out.total.shape == ()
    assert out.step_mode == mode


@pytest.mark.parametrize("mode", ["joint", "drop_ri", "drop_p", "drop_r"])
def test_compute_step_gradients_propagate(mode):
    model = _make_model()
    batch = _fake_batch(B=8)
    out = model.compute_step(batch, step_mode=mode)
    out.total.backward()
    has_grad = [p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters()]
    # At least the modules that should be active in this branch must have grads.
    assert any(has_grad)


def test_drop_ri_skips_enc_ri_grad():
    """In drop_ri, Enc_RI must not receive any gradient."""
    model = _make_model()
    batch = _fake_batch(B=8)
    out = model.compute_step(batch, step_mode="drop_ri")
    out.total.backward()
    for p in model.enc_ri.parameters():
        assert p.grad is None or torch.all(p.grad == 0)


def test_drop_p_skips_enc_p_grad():
    """In drop_p, Enc_P must not receive any gradient."""
    model = _make_model()
    batch = _fake_batch(B=8)
    out = model.compute_step(batch, step_mode="drop_p")
    out.total.backward()
    for p in model.enc_p.parameters():
        assert p.grad is None or torch.all(p.grad == 0)


def test_drop_r_skips_enc_r_grad():
    """In drop_r, Enc_R must not receive any gradient."""
    model = _make_model()
    batch = _fake_batch(B=8)
    out = model.compute_step(batch, step_mode="drop_r")
    out.total.backward()
    for p in model.enc_r.parameters():
        assert p.grad is None or torch.all(p.grad == 0)


def test_all_joint_false_skips_enc_ri_grad():
    """When the entire batch lacks joint data, Enc_RI must not receive any gradient."""
    model = _make_model()
    batch = _fake_batch(B=8, all_has_joint=False)
    out = model.compute_step(batch, step_mode="joint")
    out.total.backward()
    for p in model.enc_ri.parameters():
        assert p.grad is None or torch.all(p.grad == 0)


@pytest.mark.parametrize("mode", ["joint", "drop_ri", "drop_p", "drop_r"])
def test_compute_step_finite_losses_with_all_joint_false(mode):
    """A batch with has_joint all-False must produce finite losses in every
    step_mode, populate intermediates with full-shape tensors when
    collect_intermediates=True, and report the requested mode unchanged.

    Regression: compute_step used to silently flip use_ri=False when
    n_has_joint==0, breaking downstream consumers that assume the
    intermediates' RI tensors share the batch dimension with rna_raw.
    """
    model = _make_model()
    batch = _fake_batch(B=4, all_has_joint=False)
    out = model.compute_step(
        batch, step_mode=mode, collect_intermediates=(mode == "joint")
    )
    assert torch.isfinite(out.total)
    assert torch.isfinite(out.recon_r)
    assert torch.isfinite(out.nb)
    assert torch.isfinite(out.align)
    # step_mode must reflect the request, not a silent downgrade.
    assert out.step_mode == mode
    if mode == "joint":
        inter = out.intermediates
        assert inter is not None
        # RI flow ran on the zero placeholder, so its intermediates are
        # full-shape (not None) — eval/dump can index them with has_joint.
        assert inter.zhat_ri is not None and inter.zhat_ri.shape == (4, D)
        assert inter.r_from_ri is not None
        assert inter.r_from_ri.mu.shape == (4, N_GENES_T)


def test_partial_has_joint_runs_without_nan():
    """A mixed has_joint batch must produce finite losses with non-zero grads."""
    model = _make_model()
    batch = _fake_batch(B=8)
    batch["has_joint"] = torch.tensor([True, True, True, True, False, False, False, False])
    out = model.compute_step(batch, step_mode="joint")
    assert torch.isfinite(out.total)
    out.total.backward()
    # Enc_RI received gradient only from the has_joint=True sub-batch — but the
    # gradient should still be non-zero somewhere in its parameters.
    grads = [p.grad for p in model.enc_ri.parameters() if p.grad is not None]
    assert grads and any(g.abs().sum().item() > 0 for g in grads)


def test_align_zero_on_single_modality_steps():
    """A drop-mode batch without joint data should still leave align ≥ 0 (zero when
    no pair has both encoders active and ≥2 spots)."""
    # drop_ri leaves P + R → align is the (P, R) pair, which is active on B≥2.
    model = _make_model()
    batch = _fake_batch(B=8)
    out = model.compute_step(batch, step_mode="drop_ri")
    assert out.align.item() >= 0.0


def test_align_skipped_below_min_batch():
    """Batch of size 1 must not produce InfoNCE losses (need ≥2 spots)."""
    model = _make_model()
    batch = _fake_batch(B=1)
    out = model.compute_step(batch, step_mode="joint")
    assert out.align.item() == 0.0


def test_intermediates_populated_in_joint_mode():
    model = _make_model()
    batch = _fake_batch(B=4)
    out = model.compute_step(batch, step_mode="joint", collect_intermediates=True)
    inter = out.intermediates
    assert inter is not None
    for name in ("z_ri", "z_p", "z_r", "zhat_ri", "zhat_p", "zhat_r"):
        assert getattr(inter, name) is not None, f"{name} should be populated"
    for name in (
        "r_from_ri", "r_from_p", "r_from_r",
        "p_from_ri", "p_from_p", "p_from_r",
    ):
        assert getattr(inter, name) is not None, f"{name} should be populated"


def test_log_tau_init_value():
    """log_tau init should match log(1/0.07) ≈ 2.659 per Phase-2 plan."""
    model = _make_model(tau_init=0.07)
    assert torch.isclose(
        model.log_tau.detach(), torch.tensor(math.log(1.0 / 0.07)), atol=1e-6
    )


def test_sample_step_mode_distribution():
    """With p_dropout=0.30, each drop branch ~10%, joint ~70%."""
    model = _make_model()
    g = torch.Generator(device="cpu").manual_seed(0)
    counts = {"joint": 0, "drop_ri": 0, "drop_p": 0, "drop_r": 0}
    n = 6000
    for _ in range(n):
        counts[model.sample_step_mode(0.30, g)] += 1
    # Each drop branch ~0.10, joint ~0.70. Tolerances loose for n=6000.
    for mode in ("drop_ri", "drop_p", "drop_r"):
        assert 0.06 < counts[mode] / n < 0.14, f"{mode}: {counts[mode]/n:.3f}"
    assert 0.62 < counts["joint"] / n < 0.78


def test_sample_step_mode_disabled():
    """p_dropout=0 ⇒ always joint."""
    model = _make_model()
    g = torch.Generator(device="cpu").manual_seed(0)
    for _ in range(50):
        assert model.sample_step_mode(0.0, g) == "joint"
