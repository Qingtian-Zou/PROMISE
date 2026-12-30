"""CLI entry point: apply a trained tri-omics FM to a new h5ad.

Usage:
    pyenv exec python scripts/run_infer.py \
        --model-dir runs/triomics_v1 \
        --input-h5ad data/h5ad/Human_Tonsil_RNA-Protein-HE.h5ad \
        --joint-cache data/embeddings/Human_Tonsil_RNA-Protein-HE/joint.npz \
        --output-h5ad runs/triomics_v1/infer/tonsil.h5ad

The input h5ad is auto-inspected:
  * obsm["protein"]  (n, 35)          -> protein flow         (Enc_P)
  * adata.X w/ stats.gene_vocab genes -> RNA flow             (Enc_R)
The joint RNA+image flow (Enc_RI) is fed by one of three mutually exclusive
sources:
  * --joint-cache         a joint.npz written by scripts/compute_joint_embeddings.py
                          (two arrays ``embeddings`` and ``barcodes``)
  * --force-embeddings    an h5ad with obsm["X_stpath"]
  * --recompute-embeddings  recompute the STPath embedding in-process from the
                          input h5ad's H&E image (needs STPath/Gigapath weights;
                          reuses a cached gigapath_features.h5 when present)
Barcodes from the chosen source are joined on adata.obs_names; every input
barcode must be present. At least one of joint / protein / RNA must be available.

Outputs (toggleable; obs/var/uns from the input are always carried over):
  * latents (default on):   z_ri, z_p, z_r, zhat_ri, zhat_p, zhat_r
  * cross   (default on):   reconstructions from a *different* source modality
                            (r_from_ri, r_from_p, p_from_ri, p_from_r, ...)
  * self    (default off):  reconstructions from the matching source latent
                            (r_from_r, p_from_p)
Predicted counts use the input's per-spot library size when the matching raw
modality is available; otherwise the obsm entry is the raw NB ``mu`` (relative).

The imputed reconstruction columns are labeled (when any r_from_* / p_from_* is
written) via two uns dicts aligned to the trained vocab:
  * uns["triomics_rna_names"]     = {ensembl_id, symbol}  -> r_from_* columns
  * uns["triomics_protein_names"] = {ensembl_id, symbol}  -> p_from_* columns
``symbol`` is a best-effort reverse-map (id fallback); the ``*_id`` lists are the
authoritative, perfectly-aligned labels.
"""

from __future__ import annotations

import argparse
import gc
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import anndata as ad
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from triomics.data import (  # noqa: E402
    PreprocStats,
    apply_standardize_joint,
    apply_standardize_protein,
    apply_standardize_rna,
)
from triomics.data.gene_ids import get_stpath_ensembl_set, get_symbol2ensembl  # noqa: E402
from triomics.data.protein import protein_presence_mask, slice_protein  # noqa: E402
from triomics.data.rna import _sample_ensembl_columns, gene_presence_mask, slice_rna_counts  # noqa: E402
from triomics.models import TriOmicsFM  # noqa: E402
from triomics.models.triomics_fm import LossWeights  # noqa: E402
from triomics.train import load_config  # noqa: E402


# --- Loading -----------------------------------------------------------------


# Builds a (n_obs, 512) float32 joint embedding for an input adata, aligned to a
# given barcode order. Used to inject the in-process STPath recompute into
# load_input without threading the heavy stpath/gigapath deps through it.
JointProvider = Callable[[ad.AnnData, np.ndarray], np.ndarray]


@dataclass
class InferInputs:
    adata: ad.AnnData
    joint: np.ndarray | None      # (n, 512) float32, or None
    protein: np.ndarray | None    # (n, n_protein) float32 raw counts, or None
    rna: np.ndarray | None        # (n, n_genes) int32 raw counts, or None
    rna_present: np.ndarray | None = None  # (n_genes,) bool — observed vocab genes
    protein_present: np.ndarray | None = None  # (n_protein,) bool — observed vocab proteins


def _read_force_embeddings(path: Path, barcodes: np.ndarray) -> np.ndarray:
    src = ad.read_h5ad(path)
    if "X_stpath" not in src.obsm:
        raise ValueError(
            f"--force-embeddings file {path} has no obsm['X_stpath']"
        )
    src_joint = np.asarray(src.obsm["X_stpath"], dtype=np.float32)
    src_index = {b: i for i, b in enumerate(src.obs_names.to_numpy().astype(str))}
    missing = [b for b in barcodes if b not in src_index]
    if missing:
        raise ValueError(
            f"--force-embeddings file is missing {len(missing)} barcode(s) "
            f"present in the input h5ad (e.g. {missing[:3]})"
        )
    order = np.array([src_index[b] for b in barcodes], dtype=np.int64)
    return src_joint[order]


def _read_joint_cache(path: Path, barcodes: np.ndarray) -> np.ndarray:
    """Load a joint.npz sidecar and reorder it to match ``barcodes``."""
    with np.load(path, allow_pickle=False) as z:
        cache_emb = z["embeddings"].astype(np.float32)
        cache_barcodes = z["barcodes"].astype(str)
    cache_index = {b: i for i, b in enumerate(cache_barcodes)}
    missing = [b for b in barcodes if b not in cache_index]
    if missing:
        raise ValueError(
            f"--joint-cache {path} is missing {len(missing)} barcode(s) "
            f"present in the input h5ad (e.g. {missing[:3]})"
        )
    order = np.array([cache_index[b] for b in barcodes], dtype=np.int64)
    return cache_emb[order]


def _ensure_single_joint_source(*sources: object) -> None:
    """Reject more than one joint-embedding source (single invariant definition).

    Called both from ``main()`` — before the heavy recompute provider is built, so
    a conflicting flag set fails fast without loading STPath weights — and from
    ``load_input``. Adding a future source means extending one call, not two raises.
    """
    if sum(x is not None for x in sources) > 1:
        raise ValueError(
            "--joint-cache, --force-embeddings, and --recompute-embeddings are "
            "mutually exclusive (supply at most one joint-embedding source)"
        )


def load_input(
    input_h5ad: Path,
    force_embeddings: Path | None,
    gene_vocab: list[str],
    protein_vocab: list[str],
    joint_cache: Path | None = None,
    recompute_joint: "JointProvider | None" = None,
    symbol2ensembl_path: Path | str | None = None,
) -> InferInputs:
    adata = ad.read_h5ad(input_h5ad)
    barcodes = adata.obs_names.to_numpy().astype(str)

    # The joint flow has at most one source: a precomputed sidecar
    # (--joint-cache), an h5ad obsm (--force-embeddings), or an in-process
    # recompute (--recompute-embeddings).
    _ensure_single_joint_source(force_embeddings, joint_cache, recompute_joint)
    if force_embeddings is not None:
        joint = _read_force_embeddings(force_embeddings, barcodes)
    elif joint_cache is not None:
        joint = _read_joint_cache(joint_cache, barcodes)
    elif recompute_joint is not None:
        joint = recompute_joint(adata, barcodes)
    else:
        joint = None

    # Scatter the raw antibody panel into the trained UniProt vocab (summing
    # clone collisions, zero-filling unobserved accessions) and carry the
    # presence mask, mirroring the RNA path. A panel with zero overlap is treated
    # as no protein flow.
    protein: np.ndarray | None = None
    protein_present: np.ndarray | None = None
    if "protein" in adata.obsm:
        if not protein_vocab:
            # Symmetric with SpotDataset, which hard-raises on an empty
            # protein_vocab: a stats.npz predating the Ensembl-vocab pipeline can't
            # scatter this sample's antibodies, so fail loudly instead of silently
            # dropping a modality the input actually carries.
            raise ValueError(
                f"{input_h5ad} carries obsm['protein'] but the loaded stats has an "
                "empty protein_vocab — the protein flow cannot be scattered into the "
                "trained Ensembl vocabulary. Recompute preprocessing stats with the "
                "current pipeline (scripts/compute_preproc_stats.py)."
            )
        p_present = protein_presence_mask(adata, protein_vocab)
        if bool(p_present.any()):
            protein = slice_protein(adata, protein_vocab)
            protein_present = p_present

    # slice_rna_counts pads missing genes with zero, so a vocab with zero
    # overlap with adata.var_names silently returns an all-zero matrix.
    # Require at least one vocab gene to be present before declaring RNA usable.
    rna: np.ndarray | None = None
    rna_present: np.ndarray | None = None
    if gene_vocab:
        mapping = get_symbol2ensembl(symbol2ensembl_path)
        ensembl_set = get_stpath_ensembl_set(symbol2ensembl_path)
        col_map = _sample_ensembl_columns(adata, mapping, ensembl_set=ensembl_set)
        present = gene_presence_mask(adata, gene_vocab, col_map=col_map)
        if bool(present.any()):
            rna = slice_rna_counts(adata, gene_vocab, col_map=col_map)
            rna_present = present

    if joint is None and protein is None and rna is None:
        raise ValueError(
            f"{input_h5ad} has no usable modalities (no obsm['protein'], "
            "var_names share no genes with the trained gene_vocab, and no "
            "--joint-cache / --force-embeddings / --recompute-embeddings supplied)."
        )
    if joint is not None and joint.shape[0] != adata.n_obs:
        raise ValueError("joint emb row count does not match input n_obs")
    if protein is not None and protein.shape[0] != adata.n_obs:
        raise ValueError("protein row count does not match input n_obs")
    if rna is not None and rna.shape[0] != adata.n_obs:
        raise ValueError("rna row count does not match input n_obs")

    return InferInputs(
        adata=adata, joint=joint, protein=protein, rna=rna,
        rna_present=rna_present, protein_present=protein_present,
    )


def validate_input_dims(inputs: InferInputs, stats: PreprocStats) -> None:
    if inputs.joint is not None and inputs.joint.shape[1] != stats.n_joint:
        raise ValueError(
            f"joint emb width {inputs.joint.shape[1]} != stats.n_joint {stats.n_joint}"
        )
    if inputs.protein is not None and inputs.protein.shape[1] != stats.n_protein:
        raise ValueError(
            f"protein width {inputs.protein.shape[1]} != stats.n_protein {stats.n_protein}"
        )
    if inputs.rna is not None and inputs.rna.shape[1] != stats.n_genes:
        raise ValueError(
            f"rna width {inputs.rna.shape[1]} != stats.n_genes {stats.n_genes}"
        )


def load_model(
    ckpt_path: Path, cfg: dict[str, Any], n_joint: int, n_protein: int, n_genes: int
) -> tuple[TriOmicsFM, dict[str, Any]]:
    model_cfg = cfg["model"]
    loss_cfg = cfg.get("loss", {})
    weights = LossWeights(
        lambda_R_NB=float(loss_cfg.get("lambda_R_NB", 1.0)),
        lambda_P_NB=float(loss_cfg.get("lambda_P_NB", 1.0)),
        lambda_align=float(loss_cfg.get("lambda_align", 0.5)),
    )
    model = TriOmicsFM(
        D=int(model_cfg["D"]),
        n_joint=n_joint,
        n_protein=n_protein,
        n_genes=n_genes,
        enc_p_hidden=tuple(model_cfg["enc_p_hidden"]),
        enc_r_hidden=tuple(model_cfg.get("enc_r_hidden", model_cfg["enc_p_hidden"])),
        dec_r_hidden=int(model_cfg.get("dec_r_hidden", model_cfg.get("dec_p_hidden", 256))),
        dec_p_hidden=int(model_cfg["dec_p_hidden"]),
        dropout=float(model_cfg.get("dropout", 0.0)),
        tau_init=float(loss_cfg.get("tau_init", 0.07)),
        theta_min=float(loss_cfg.get("theta_min", 1e-4)),
        loss_weights=weights,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if not isinstance(ckpt, dict) or "model_state" not in ckpt:
        raise ValueError(
            f"checkpoint {ckpt_path} is not in the expected format "
            "(dict with 'model_state' key — see Trainer.save_checkpoint)"
        )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def resolve_stats_path(
    cli_arg: Path | None, model_dir: Path, cfg: dict[str, Any]
) -> Path:
    if cli_arg is not None:
        return cli_arg
    co_located = model_dir / "preproc_stats.npz"
    if co_located.exists():
        return co_located
    return Path(cfg["data"]["stats_path"])


# --- Feature names -----------------------------------------------------------


def _invert_symbol_map(symbol2id: dict[str, str]) -> dict[str, str]:
    """Invert a ``symbol -> id`` map to ``id -> symbol`` (first symbol wins)."""
    id2symbol: dict[str, str] = {}
    for sym, ident in symbol2id.items():
        id2symbol.setdefault(str(ident), str(sym))  # many symbols -> one id
    return id2symbol


def resolve_vocab_symbols(vocab: list[str], loader) -> list[str]:
    """Best-effort human-readable symbol per vocab id.

    ``loader`` is a zero-arg callable returning the ``symbol -> id`` map
    (e.g. ``get_symbol2ensembl``). Each vocab id falls back to itself when it
    has no symbol, or when the map file is unavailable (inference may run
    outside the full repo).
    """
    try:
        id2symbol = _invert_symbol_map(loader())
    except (FileNotFoundError, OSError, ValueError):
        return list(vocab)
    return [id2symbol.get(v, v) for v in vocab]


# --- Inference loop ----------------------------------------------------------


@dataclass
class InferOutputs:
    # All arrays float32; rows aligned with input adata.obs.
    z_ri: np.ndarray | None = None
    zhat_ri: np.ndarray | None = None
    z_p: np.ndarray | None = None
    zhat_p: np.ndarray | None = None
    z_r: np.ndarray | None = None
    zhat_r: np.ndarray | None = None
    # Reconstructions, keyed by ``<target>_from_<source>``.
    r_from_ri: np.ndarray | None = None
    r_from_p: np.ndarray | None = None
    r_from_r: np.ndarray | None = None
    p_from_ri: np.ndarray | None = None
    p_from_p: np.ndarray | None = None
    p_from_r: np.ndarray | None = None
    rna_scale: str = "none"            # "counts" | "mu_relative" | "none"
    protein_scale: str = "none"

    def all_named_arrays(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for name in (
            "z_ri", "zhat_ri", "z_p", "zhat_p", "z_r", "zhat_r",
            "r_from_ri", "r_from_p", "r_from_r",
            "p_from_ri", "p_from_p", "p_from_r",
        ):
            arr = getattr(self, name)
            if arr is not None:
                out[name] = arr
        return out


@torch.no_grad()
def run_inference(
    model: TriOmicsFM,
    joint: np.ndarray | None,
    protein_raw: np.ndarray | None,
    rna_raw: np.ndarray | None,
    stats: PreprocStats,
    *,
    batch_size: int,
    device: torch.device,
    include_latents: bool,
    include_cross: bool,
    include_self: bool,
    rna_present: np.ndarray | None = None,
    protein_present: np.ndarray | None = None,
) -> InferOutputs:
    model.to(device)
    n: int
    if joint is not None:
        n = joint.shape[0]
    elif protein_raw is not None:
        n = protein_raw.shape[0]
    else:
        assert rna_raw is not None
        n = rna_raw.shape[0]
    has_ri = joint is not None
    has_p = protein_raw is not None
    has_r = rna_raw is not None

    # (A) Library sizes are pure per-row reductions, independent of how the rows
    # are later chunked, so compute them once for ALL rows here — same expression
    # and dtype conversions as before (sum over the feature axis -> float32),
    # which is bitwise-identical because each row reduces independently — and
    # index [start:end] per batch inside the loop instead of rescanning slices.
    lib_r_np = (
        rna_raw.sum(axis=1, keepdims=True).astype(np.float32) if has_r else None
    )
    lib_p_np = (
        protein_raw.sum(axis=1, keepdims=True).astype(np.float32) if has_p else None
    )

    # (B) The standardized inputs are no longer precomputed for the full matrix:
    # apply_standardize_* is row-wise/elementwise with fixed column stats, so
    # standardizing each batch slice yields bitwise-identical values while one
    # fewer full-width f32 copy stays resident for the whole run. The raw arrays
    # (joint / protein_raw / rna_raw) MUST stay alive through the loop — they
    # feed the per-batch standardization below; releasing them here is neither
    # possible nor safe within this file's scope.

    out = InferOutputs()
    buffers: dict[str, np.ndarray] = {}

    def stash(name: str, arr: torch.Tensor, start: int, end: int) -> None:
        buf = buffers.get(name)
        if buf is None:
            # (C) First use of this name: allocate the single full n x width f32
            # output array lazily, then slice-fill it every batch. Replaces the
            # old per-batch chunk list + final np.concatenate, which briefly
            # doubled peak by materializing a second full-size copy at write time.
            buf = np.zeros((n,) + tuple(arr.shape[1:]), dtype=np.float32)
            buffers[name] = buf
        buf[start:end] = arr.detach().cpu().numpy()

    def _emit(
        decoder,
        lib: torch.Tensor | None,
        target: str,
        z: torch.Tensor,
        source: str,
        is_self: bool,
    ) -> None:
        if is_self and not include_self:
            return
        if not is_self and not include_cross:
            return
        mu = decoder(z).mu
        stash(
            f"{target}_from_{source}",
            (lib * mu) if lib is not None else mu,
            start,
            end,
        )

    # (F) The per-batch feature masks are one constant row vector broadcast to
    # every batch row, so allocate a single reusable max-batch-sized copy up
    # front instead of a fresh B×vocab bool array each iteration. Every row of
    # the buffer already holds the identical values, so slicing [:end - start]
    # reproduces today's per-iteration broadcast exactly; the encoders consume
    # feat_mask immediately (no retention), so sharing it across iterations is
    # safe.
    p_mask_buf = None
    if has_p and protein_present is not None:
        p_mask_buf = np.broadcast_to(
            protein_present,
            (max(min(batch_size, n), 0), protein_present.shape[0]),
        ).copy()
    r_mask_buf = None
    if has_r and rna_present is not None:
        r_mask_buf = np.broadcast_to(
            rna_present,
            (max(min(batch_size, n), 0), rna_present.shape[0]),
        ).copy()

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        lib_r = None
        if has_r:
            lib_r = torch.from_numpy(lib_r_np[start:end]).to(device)
        lib_p = None
        if has_p:
            lib_p = torch.from_numpy(lib_p_np[start:end]).to(device)

        if has_ri:
            j_t = torch.from_numpy(apply_standardize_joint(joint[start:end], stats)).to(device)
            z_ri, zhat_ri = model.encode_ri(j_t)
            if include_latents:
                stash("z_ri", z_ri, start, end)
                stash("zhat_ri", zhat_ri, start, end)
            # RI sources both RNA (cross) and Protein (cross).
            _emit(model.dec_r, lib_r, "r", z_ri, source="ri", is_self=False)
            _emit(model.dec_p, lib_p, "p", z_ri, source="ri", is_self=False)
        if has_p:
            p_t = torch.from_numpy(
                apply_standardize_protein(protein_raw[start:end], stats, protein_present)
            ).to(device)
            p_mask_t = None
            if p_mask_buf is not None:
                p_mask_t = torch.from_numpy(p_mask_buf[:end - start]).to(device)
            z_p, zhat_p = model.encode_p(p_t, p_mask_t)
            if include_latents:
                stash("z_p", z_p, start, end)
                stash("zhat_p", zhat_p, start, end)
            # P sources RNA (cross) and Protein (self).
            _emit(model.dec_r, lib_r, "r", z_p, source="p", is_self=False)
            _emit(model.dec_p, lib_p, "p", z_p, source="p", is_self=True)
        if has_r:
            r_t = torch.from_numpy(
                apply_standardize_rna(rna_raw[start:end], stats, rna_present)
            ).to(device)
            mask_t = None
            if r_mask_buf is not None:
                mask_t = torch.from_numpy(r_mask_buf[:end - start]).to(device)
            z_r, zhat_r = model.encode_r(r_t, mask_t)
            if include_latents:
                stash("z_r", z_r, start, end)
                stash("zhat_r", zhat_r, start, end)
            # R sources RNA (self) and Protein (cross).
            _emit(model.dec_r, lib_r, "r", z_r, source="r", is_self=True)
            _emit(model.dec_p, lib_p, "p", z_r, source="r", is_self=False)

    # Fill InferOutputs from the single preallocated arrays directly — dict
    # iteration order matches the old chunks insertion order (first stash wins),
    # so attribute-fill and all_named_arrays() ordering semantics are unchanged.
    for name, buf in buffers.items():
        setattr(out, name, buf)

    if include_cross or include_self:
        out.rna_scale = "counts" if has_r else "mu_relative"
        out.protein_scale = "counts" if has_p else "mu_relative"

    return out


# --- Output ------------------------------------------------------------------


def write_output(
    adata_in: ad.AnnData,
    infer_out: InferOutputs,
    out_path: Path,
    *,
    provenance: dict[str, Any],
    gene_ids: list[str],
    gene_symbols: list[str],
    protein_ids: list[str],
    protein_symbols: list[str],
) -> None:
    adata_out = adata_in.copy()
    named = infer_out.all_named_arrays()
    for name, arr in named.items():
        adata_out.obsm[name] = arr
    # Label the imputed columns. r_from_* all share gene columns and p_from_*
    # all share protein columns, so one dict per modality covers every matrix.
    # Namespaced keys avoid clobbering the input's carried-over
    # uns["protein_names"] (the input antibody panel, a different width).
    if any(k.startswith("r_from_") for k in named):
        adata_out.uns["triomics_rna_names"] = {
            "ensembl_id": list(gene_ids),
            "symbol": list(gene_symbols),
        }
    if any(k.startswith("p_from_") for k in named):
        adata_out.uns["triomics_protein_names"] = {
            "ensembl_id": list(protein_ids),
            "symbol": list(protein_symbols),
        }
    adata_out.uns["triomics_infer"] = {
        **provenance,
        "rna_scale": infer_out.rna_scale,
        "protein_scale": infer_out.protein_scale,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    adata_out.write_h5ad(out_path)


# --- CLI ---------------------------------------------------------------------


def _resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is not available")
        return torch.device("cuda")
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _build_recompute_provider(
    cfg: dict[str, Any], input_h5ad: Path, device: torch.device
) -> JointProvider:
    """Build a joint-embedding provider that recomputes via the frozen STPath FM.

    The STPath weights load eagerly (fail-fast on a missing weights dir) but the
    heavy stpath/gigapath imports live here so plain --joint-cache inference never
    needs them. STPath/Gigapath settings come from the training config's
    ``stpath`` / ``gigapath`` / ``data`` sections, exactly as
    scripts/compute_joint_embeddings.py reads them; the library_id (for the
    Gigapath cache path + organ inference) is the input h5ad's stem.
    """
    from triomics.data.joint_encoder import (  # noqa: PLC0415 — lazy heavy deps
        DEFAULT_STPATH_WEIGHTS_DIR,
        DEFAULT_TECH_TYPE,
        JointEncoder,
        compute_sample_joint,
        infer_organ_type,
    )

    data_cfg = cfg.get("data", {}) or {}
    stpath_cfg = cfg.get("stpath", {}) or {}
    gigapath_cfg = cfg.get("gigapath", {}) or {}
    organ_overrides = data_cfg.get("organ_overrides") or {}
    fullres_overrides = dict(gigapath_cfg.get("fullres_images", {}) or {})
    cache_root = Path(data_cfg.get("embeddings_cache_root", "data/embeddings"))
    weights_dir = Path(stpath_cfg.get("weights_dir", DEFAULT_STPATH_WEIGHTS_DIR))
    tech_type = stpath_cfg.get("tech_type", DEFAULT_TECH_TYPE)
    gp_batch_size = int(gigapath_cfg.get("batch_size", 32))
    gp_num_workers = int(gigapath_cfg.get("num_workers", 2))
    gp_precision = str(gigapath_cfg.get("precision", "fp32"))

    # The Gigapath tile cache is keyed only by library_id (= input h5ad stem), so a
    # different image whose stem collides with a prior sample would otherwise hit a
    # stale sidecar. --recompute-embeddings is an explicit "recompute everything"
    # request, so force the tiles to be recomputed rather than trusting the cache.
    library_id = input_h5ad.stem
    organ_type = infer_organ_type(library_id, organ_overrides)
    gigapath_h5 = cache_root / library_id / "gigapath_features.h5"
    print(
        f"[infer] recomputing STPath embedding for {library_id!r} "
        f"(organ={organ_type!r}, tech={tech_type!r}, weights={weights_dir}, device={device})"
    )
    encoder = JointEncoder(weights_dir=weights_dir, device=device)

    def provider(adata: ad.AnnData, barcodes: np.ndarray) -> np.ndarray:
        result = compute_sample_joint(
            adata=adata,
            library_id=library_id,
            gigapath_h5=gigapath_h5,
            encoder=encoder,
            h5ad_path=input_h5ad,
            fullres_image=fullres_overrides.get(library_id),
            organ_type=organ_type,
            tech_type=tech_type,
            device=device,
            gp_batch_size=gp_batch_size,
            gp_num_workers=gp_num_workers,
            gp_precision=gp_precision,
            force_gigapath=True,  # never trust the stem-keyed tile cache on explicit recompute
        )
        emb = result["embeddings"]
        index = {b: i for i, b in enumerate(result["barcodes"])}
        missing = [b for b in barcodes if b not in index]
        if missing:
            raise ValueError(
                f"recomputed STPath embedding is missing {len(missing)} barcode(s) "
                f"present in the input h5ad (e.g. {missing[:3]}); the Gigapath/STPath "
                "pass dropped these spots (no shared barcodes / off-tissue)."
            )
        order = np.array([index[b] for b in barcodes], dtype=np.int64)
        return emb[order]

    return provider


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Apply a trained tri-omics FM to a new h5ad and write one output h5ad.",
    )
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="Folder with config.yaml + ckpt_best.pt (defaults).")
    parser.add_argument("--input-h5ad", type=Path, required=True,
                        help="Input h5ad to run inference on.")
    parser.add_argument("--output-h5ad", type=Path, required=True,
                        help="Output h5ad path (parent dirs are created).")
    parser.add_argument("--ckpt", type=Path, default=None,
                        help="Checkpoint path (default: <model-dir>/ckpt_best.pt).")
    parser.add_argument("--config", type=Path, default=None,
                        help="Config path (default: <model-dir>/config.yaml).")
    parser.add_argument("--stats-path", type=Path, default=None,
                        help="Preproc stats .npz path (default: <model-dir>/preproc_stats.npz, "
                             "falling back to cfg.data.stats_path).")
    parser.add_argument("--joint-cache", type=Path, default=None,
                        help="joint.npz sidecar (embeddings + barcodes) from "
                             "scripts/compute_joint_embeddings.py. Mutually exclusive with "
                             "--force-embeddings.")
    parser.add_argument("--force-embeddings", type=Path, default=None,
                        help="h5ad with obsm['X_stpath'] used as the joint emb source. "
                             "Barcodes are joined on obs_names; every input barcode must be present. "
                             "Mutually exclusive with --joint-cache.")
    parser.add_argument("--recompute-embeddings", action="store_true",
                        help="Recompute the joint RNA+image (STPath) embedding in-process from the "
                             "input h5ad's H&E image instead of reading a cache. Requires the STPath "
                             "and Gigapath weights to be available (weights dir / settings come from "
                             "the config's stpath/gigapath sections); a cached gigapath_features.h5 "
                             "under cfg.data.embeddings_cache_root/<stem>/ is reused when present. "
                             "Mutually exclusive with --joint-cache / --force-embeddings.")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Inference batch size (default: cfg.train.batch_size).")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--include-latents", action=argparse.BooleanOptionalAction, default=True,
                        help="Write z_*/zhat_* to obsm for every active encoder.")
    parser.add_argument("--include-cross", action=argparse.BooleanOptionalAction, default=True,
                        help="Write reconstructions from a different source modality (e.g. r_from_p).")
    parser.add_argument("--include-self", action=argparse.BooleanOptionalAction, default=False,
                        help="Write self-reconstructions (e.g. r_from_r, p_from_p).")
    args = parser.parse_args()

    model_dir: Path = args.model_dir
    config_path: Path = args.config if args.config is not None else model_dir / "config.yaml"
    ckpt_path: Path = args.ckpt if args.ckpt is not None else model_dir / "ckpt_best.pt"
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    cfg = load_config(config_path)
    stats_path = resolve_stats_path(args.stats_path, model_dir, cfg)
    if not stats_path.exists():
        raise FileNotFoundError(f"preproc stats not found: {stats_path}")
    stats = PreprocStats.load(stats_path)

    device = _resolve_device(args.device)
    recompute_joint = None
    if args.recompute_embeddings:
        # Fail fast on a conflicting joint source before loading STPath weights.
        # The same invariant is re-checked in load_input (one definition).
        _ensure_single_joint_source(
            args.force_embeddings, args.joint_cache, args.recompute_embeddings or None
        )
        recompute_joint = _build_recompute_provider(cfg, args.input_h5ad, device)

    inputs = load_input(
        args.input_h5ad,
        args.force_embeddings,
        stats.gene_vocab,
        stats.protein_vocab,
        joint_cache=args.joint_cache,
        recompute_joint=recompute_joint,
        symbol2ensembl_path=stats.symbol2ensembl_path,
    )
    validate_input_dims(inputs, stats)
    print(
        f"[infer] loaded {args.input_h5ad}: n_obs={inputs.adata.n_obs}  "
        f"has_joint={inputs.joint is not None}  has_protein={inputs.protein is not None}  "
        f"has_rna={inputs.rna is not None}"
    )

    model, ckpt = load_model(ckpt_path, cfg, stats.n_joint, stats.n_protein, stats.n_genes)
    batch_size = int(args.batch_size if args.batch_size is not None else cfg["train"]["batch_size"])
    print(f"[infer] model loaded from {ckpt_path} (epoch={ckpt.get('epoch')})  device={device}")

    infer_out = run_inference(
        model, inputs.joint, inputs.protein, inputs.rna, stats,
        batch_size=batch_size, device=device,
        include_latents=args.include_latents,
        include_cross=args.include_cross,
        include_self=args.include_self,
        rna_present=inputs.rna_present,
        protein_present=inputs.protein_present,
    )

    # Snapshot everything the provenance dict needs BEFORE releasing the large
    # numeric arrays: provenance stores only strings/ints/bools (modalities_used
    # is derived from the presence flags here), so building it up front keeps
    # uns["triomics_infer"] identical while letting the big modality arrays and
    # the model go before the write-phase peak.
    provenance = {
        "model_dir": str(model_dir),
        "ckpt_path": str(ckpt_path),
        "ckpt_epoch": int(ckpt["epoch"]) if ckpt.get("epoch") is not None else None,
        "config_path": str(config_path),
        "stats_path": str(stats_path),
        "input_h5ad": str(args.input_h5ad),
        "joint_cache": str(args.joint_cache) if args.joint_cache else None,
        "force_embeddings": str(args.force_embeddings) if args.force_embeddings else None,
        "recompute_embeddings": bool(args.recompute_embeddings),
        "modalities_used": [
            *(["ri"] if inputs.joint is not None else []),
            *(["p"]  if inputs.protein is not None else []),
            *(["r"]  if inputs.rna is not None else []),
        ],
        "include_latents": bool(args.include_latents),
        "include_cross": bool(args.include_cross),
        "include_self": bool(args.include_self),
    }

    # Drop the large per-modality arrays and the model so they do not coexist
    # with the h5ad copy/write peak. The AnnData itself MUST stay alive:
    # write_output carries its obs/var/uns over into the output and no streaming
    # writer exists, so that copy is an unavoidable residual within this file's
    # scope. Nothing after this point reads inputs' joint/protein/rna fields.
    input_adata = inputs.adata
    inputs.joint = None
    inputs.protein = None
    inputs.rna = None
    del model, ckpt
    gc.collect()

    gene_symbols = resolve_vocab_symbols(
        stats.gene_vocab,
        lambda: get_symbol2ensembl(stats.symbol2ensembl_path),
    )
    # Protein vocab is now Ensembl ids (the gene encoding each antibody target),
    # so the RNA symbol2ensembl inverse resolves readable target names too.
    protein_symbols = resolve_vocab_symbols(
        stats.protein_vocab,
        lambda: get_symbol2ensembl(stats.symbol2ensembl_path),
    )
    write_output(
        input_adata, infer_out, args.output_h5ad, provenance=provenance,
        gene_ids=stats.gene_vocab, gene_symbols=gene_symbols,
        protein_ids=stats.protein_vocab, protein_symbols=protein_symbols,
    )
    print(f"[done] wrote {args.output_h5ad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
