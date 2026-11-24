"""Frozen STPath wrapper that produces 512-d joint RNA+image embeddings.

Mirrors the full-context forward pass at
``spatialFMs/src/adapters/stpath.py:run`` but as a callable class loaded once
and reused across samples. The model stays in ``eval`` mode under
``torch.no_grad()``; this module is never trained.

Gigapath features (1536-d, one per spot) are expected as a sidecar .h5 written
by upstream's ``compute_gigapath_features`` — see
[triomics/models/stpath/gigapath.py](../models/stpath/gigapath.py). The whole
sample is encoded in a single forward pass so the spatial-transformer attention
context matches the original cached embeddings.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Mapping, Optional

import numpy as np
import scipy.sparse
import torch
from anndata import AnnData

from ..models.stpath.hest_utils import read_assets_from_h5
from ..models.stpath.inference import STPathInference
from ..models.stpath.utils.constants import organ_voc


_MIN_GENES_MAPPED = 100

# Defaults that used to live in the YAML `stpath:` section. Kept in code so the
# config stays minimal; `device` is now driven by the shared `train.device` key.
DEFAULT_DEVICE = "cuda"
DEFAULT_STPATH_WEIGHTS_DIR = "model_weights/stpath"
DEFAULT_TECH_TYPE = "Visium"

# Special tokens / catch-all that must never be matched against a library name.
# "Others" is the catch-all bucket — never matched by name, but a valid explicit
# assignment; the angle-bracket entries are reserved tokenizer specials and are
# never an acceptable organ for a sample.
_RESERVED_TOKENS = {"<pad>", "<mask>", "<unk>"}
_NON_ORGAN_TOKENS = _RESERVED_TOKENS | {"Others"}


def _valid_organ_tokens() -> list[str]:
    """``organ_voc`` members that may be explicitly assigned (incl. ``"Others"``)."""
    return [name for name in organ_voc if name not in _RESERVED_TOKENS]


def infer_organ_type(
    library_id: str,
    organ_overrides: Optional[Mapping[str, str]] = None,
    *,
    warn: bool = True,
) -> str:
    """Derive the STPath organ token for a library from its name.

    An explicit, auditable ``organ_overrides`` mapping (``library_id -> organ``)
    always wins: this is the supported escape hatch for samples whose organ is a
    typo, abbreviation, non-English word, or otherwise not a literal ``organ_voc``
    token, and for disambiguating multi-organ names. The override value is
    validated against ``organ_voc`` (a typo there raises rather than silently
    mis-conditioning the frozen FM).

    When no override applies, ``library_id`` is scanned for whole-word matches
    against the STPath organ vocabulary (case-insensitively) and the organ that
    appears **leftmost in the name** is returned — not the first in ``organ_voc``
    iteration order. Thus ``Human_Liver_Breast_Metastasis`` -> ``"Liver"`` and
    ``Human_Breast_Cancer_RNA-Protein-IF`` -> ``"Breast"``. Ties (same start
    position) prefer the longer, more specific token.

    Falls back to ``"Others"`` when nothing matches (e.g. ``Tonsil``). The
    returned string is always a member of ``organ_voc`` so the organ tokenizer
    encodes it directly.

    Because the resulting organ token is baked into the cached ``joint.npz``
    embedding, two cases that would otherwise pass silently emit a
    ``UserWarning`` (suppressible via ``warn=False``): (1) the ``"Others"``
    fallback, and (2) an ambiguous name where more than one organ word matched.
    Resolve either by adding the sample to ``data.organ_overrides``.
    """
    if organ_overrides and library_id in organ_overrides:
        organ = organ_overrides[library_id]
        if organ not in organ_voc or organ in _RESERVED_TOKENS:
            raise ValueError(
                f"organ_overrides[{library_id!r}] = {organ!r} is not a valid STPath "
                f"organ token. Valid tokens: {_valid_organ_tokens()}."
            )
        return organ

    normalized = re.sub(r"[^a-z0-9]+", " ", library_id.lower())
    # Collect every whole-word organ match together with where it occurs in the
    # *name*, so we can pick the leftmost (sort key: position, then longer token,
    # then vocab order for a fully deterministic tiebreak).
    matches: list[tuple[int, int, int, str]] = []
    for idx, name in enumerate(organ_voc):
        if name in _NON_ORGAN_TOKENS:
            continue
        m = re.search(rf"\b{re.escape(name.lower())}\b", normalized)
        if m is not None:
            matches.append((m.start(), -len(name), idx, name))

    if not matches:
        if warn:
            warnings.warn(
                f"infer_organ_type({library_id!r}): no organ word matched the STPath "
                f"vocabulary; falling back to 'Others'. If this sample has a known "
                f"organ, set data.organ_overrides[{library_id!r}] to one of "
                f"{_valid_organ_tokens()} so the frozen FM is conditioned correctly.",
                stacklevel=2,
            )
        return "Others"

    matches.sort()
    chosen = matches[0][3]
    if warn and len(matches) > 1:
        found = [m[3] for m in matches]
        warnings.warn(
            f"infer_organ_type({library_id!r}): multiple organ words matched {found}; "
            f"choosing {chosen!r} (leftmost in the name). Set "
            f"data.organ_overrides[{library_id!r}] to disambiguate explicitly.",
            stacklevel=2,
        )
    return chosen


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


def _to_dense_float32(x) -> np.ndarray:
    if scipy.sparse.issparse(x):
        x = x.toarray()
    return np.asarray(x, dtype=np.float32)


def _load_gigapath_assets(path: Path) -> dict:
    assets, _ = read_assets_from_h5(str(path))
    if "embeddings" not in assets or "barcodes" not in assets:
        raise ValueError(
            f"Gigapath sidecar at {path} must contain 'embeddings' and "
            f"'barcodes' datasets; got keys: {sorted(assets.keys())}"
        )
    embeddings = np.asarray(assets["embeddings"])
    raw_bc = np.asarray(assets["barcodes"]).flatten()
    barcodes = np.array(
        [b.decode("utf-8") if isinstance(b, (bytes, bytearray)) else str(b) for b in raw_bc]
    )
    if embeddings.ndim != 2 or embeddings.shape[0] != len(barcodes):
        raise ValueError(
            f"Gigapath sidecar shape mismatch at {path}: embeddings {embeddings.shape}, "
            f"barcodes {len(barcodes)}"
        )
    return {"embeddings": embeddings, "barcodes": barcodes}


class JointEncoder:
    """STPath embedding generator. Loads ``stfm.pth`` once; reused per sample."""

    def __init__(
        self,
        weights_dir: Path | str,
        device: str | torch.device = "cuda",
    ) -> None:
        weights_dir = Path(weights_dir)
        weights_path = weights_dir / "stfm.pth"
        if not weights_path.exists():
            legacy = weights_dir / "stpath.pkl"
            if legacy.exists():
                weights_path = legacy
            else:
                raise FileNotFoundError(
                    f"STPath weights not found. Expected {weights_dir / 'stfm.pth'} "
                    f"or legacy {legacy}."
                )
        vocab_path = weights_dir / "symbol2ensembl.json"
        if not vocab_path.exists():
            raise FileNotFoundError(f"STPath gene vocabulary not found: {vocab_path}")

        self.device = _resolve_device(device)
        self.agent = STPathInference(
            gene_voc_path=str(vocab_path),
            model_weight_path=str(weights_path),
            device=self.device,
        )

    @torch.no_grad()
    def encode(
        self,
        adata: AnnData,
        gigapath_h5: Path | str,
        organ_type: str = "Others",
        tech_type: Optional[str] = "Visium",
    ) -> dict:
        """Run STPath's full-context forward pass and return the 512-d hidden state.

        Returns a dict with::

            embeddings : (n_obs_kept, 512) float32
            barcodes   : (n_obs_kept,) str — gigapath-order, intersected with adata

        ``adata`` is sliced (returned indirectly via ``barcodes``) to the
        intersection of its ``obs_names`` and the gigapath sidecar's barcodes.
        """
        if "spatial" not in adata.obsm:
            raise ValueError(
                "adata.obsm['spatial'] is required for STPath. Use scripts/convert_to_h5ad.py "
                "to materialize it."
            )
        spatial = np.asarray(adata.obsm["spatial"])
        if spatial.ndim != 2 or spatial.shape[1] != 2:
            raise ValueError(f"adata.obsm['spatial'] must be (n, 2); got {spatial.shape}")

        assets = _load_gigapath_assets(Path(gigapath_h5))
        gp_embeddings = assets["embeddings"]
        gp_barcodes = assets["barcodes"]

        adata_barcode_set = set(adata.obs_names.tolist())
        keep_mask = np.array([b in adata_barcode_set for b in gp_barcodes])
        if not keep_mask.any():
            raise ValueError(
                f"No shared barcodes between adata ({len(adata.obs_names)} spots) and "
                f"gigapath sidecar ({len(gp_barcodes)} spots)."
            )
        aligned_barcodes = gp_barcodes[keep_mask]
        aligned_gp = gp_embeddings[keep_mask]
        adata_view = adata[aligned_barcodes]

        coords_t = torch.from_numpy(
            np.ascontiguousarray(adata_view.obsm["spatial"])
        ).float().to(self.device)
        coords_t = self.agent._normalize_coords(coords_t)

        img_features_t = torch.from_numpy(np.ascontiguousarray(aligned_gp)).float().to(self.device)

        counts = _to_dense_float32(adata_view.X)
        context_gene_exps_t = torch.from_numpy(counts).to(self.device)
        context_gene_exps_t = self.agent._log1p(context_gene_exps_t)

        context_gene_names = adata_view.var_names.tolist()
        context_gene_ids, valid_ids = self.agent.tokenizer.ge_tokenizer.symbol2id(
            context_gene_names, return_valid_positions=True
        )
        if len(valid_ids) < _MIN_GENES_MAPPED:
            raise ValueError(
                f"Only {len(valid_ids)} input symbols mapped to STPath's vocabulary; "
                f"need ≥ {_MIN_GENES_MAPPED}. Are var_names HGNC symbols?"
            )
        context_gene_exps_t = context_gene_exps_t[:, valid_ids]
        context_gene_ids_t = torch.tensor(context_gene_ids, dtype=torch.long, device=self.device)
        n_tokens = self.agent.tokenizer.ge_tokenizer.n_tokens
        ge_tokens = self.agent.tokenizer.ge_tokenizer.convert_gene_exp_to_one_hot_tensor(
            n_tokens, context_gene_exps_t, context_gene_ids_t
        )

        organ_id = self.agent.tokenizer.organ_tokenizer.encode(organ_type, align_first=True)
        organ_ids_t = torch.full(
            (adata_view.n_obs,), organ_id, dtype=torch.long, device=self.device
        )
        if tech_type is None:
            tech_id = self.agent.tokenizer.tech_tokenizer.pad_token_id
        else:
            tech_id = self.agent.tokenizer.tech_tokenizer.encode(tech_type, align_first=True)
        tech_ids_t = torch.full(
            (adata_view.n_obs,), tech_id, dtype=torch.long, device=self.device
        )
        batch_idx_t = torch.zeros(adata_view.n_obs, dtype=torch.long, device=self.device)

        _, hidden_state = self.agent.model.prediction_head(
            img_tokens=img_features_t,
            coords=coords_t,
            ge_tokens=ge_tokens,
            batch_idx=batch_idx_t,
            tech_tokens=tech_ids_t,
            organ_tokens=organ_ids_t,
            return_all=True,
        )
        embeddings = hidden_state.cpu().numpy().astype(np.float32)

        # Whole-sample forward: img/ge/coord tensors scale with n_obs and the
        # transformer's activation peak sets the run's VRAM high-water mark.
        # Drop them and flush the caching allocator so each sample's reservation
        # doesn't carry over to the next one (the model weights stay resident).
        del (
            hidden_state,
            img_features_t,
            coords_t,
            ge_tokens,
            context_gene_exps_t,
            context_gene_ids_t,
            organ_ids_t,
            tech_ids_t,
            batch_idx_t,
        )
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return {"embeddings": embeddings, "barcodes": aligned_barcodes}


def compute_sample_joint(
    *,
    adata: AnnData,
    library_id: str,
    gigapath_h5: Path | str,
    encoder: JointEncoder,
    h5ad_path: Optional[Path | str] = None,
    fullres_image: Optional[str] = None,
    organ_type: str = "Others",
    tech_type: Optional[str] = DEFAULT_TECH_TYPE,
    device: str | torch.device = DEFAULT_DEVICE,
    gp_batch_size: int = 32,
    gp_num_workers: int = 2,
    gp_precision: str = "fp32",
    force_gigapath: bool = False,
    progress: bool = True,
) -> dict:
    """Compute one sample's 512-d joint RNA+image embedding via the STPath FM.

    Mirrors the per-sample body of ``scripts/compute_joint_embeddings.py`` as a
    reusable call: ensure the Gigapath tile sidecar at ``gigapath_h5`` exists
    (compute it in-process from the sample's H&E image when missing or
    ``force_gigapath``), then run the frozen STPath forward pass through
    ``encoder``.

    The image-source arguments only matter when the Gigapath sidecar has to be
    (re)computed. ``fullres_image`` (a microscope TIFF) takes priority; otherwise
    the Visium ``spatial/`` folder is located from
    ``adata.uns['spatial'][library_id]['metadata']['source_image_path']`` (a
    relative path is resolved against ``h5ad_path``'s parent). Returns
    ``{embeddings: (n_kept, 512) f32, barcodes: (n_kept,) str}`` in Gigapath
    order, intersected with ``adata``.

    ``progress=False`` suppresses the Gigapath tile encoder's per-batch tqdm bar
    (pass it when several samples encode concurrently and the bars would clobber
    one another on the shared terminal).
    """
    from ..models.stpath.gigapath import (
        compute_gigapath_features,
        resolve_he_inputs,
        save_gigapath_h5,
    )

    gigapath_h5 = Path(gigapath_h5)
    torch_device = _resolve_device(device)

    if force_gigapath or not gigapath_h5.exists():
        spatial_dir: Optional[str] = None
        if fullres_image is None:
            try:
                src = adata.uns["spatial"][library_id]["metadata"]["source_image_path"]
            except KeyError as e:
                raise ValueError(
                    f"{library_id}: cannot locate the Visium spatial/ folder to "
                    f"(re)compute Gigapath features. Either populate "
                    f"adata.uns['spatial'][{library_id!r}]['metadata']"
                    f"['source_image_path'] in the h5ad, or pass an explicit "
                    f"fullres_image."
                ) from e
            src_path = Path(src)
            if not src_path.is_absolute():
                base = Path(h5ad_path).parent if h5ad_path is not None else Path.cwd()
                src_path = (base / src_path).resolve()
            spatial_dir = str(src_path.parent)
        image, coord_df, patch_px, _ = resolve_he_inputs(
            adata=adata,
            spatial_dir=spatial_dir,
            fullres_image=fullres_image,
            library_id=library_id,
            patch_px=None,
        )
        gp_embeddings, gp_barcodes = compute_gigapath_features(
            image=image,
            coord_df=coord_df,
            patch_px=patch_px,
            device=torch_device,
            batch_size=gp_batch_size,
            num_workers=gp_num_workers,
            precision=gp_precision,
            progress=progress,
        )
        gigapath_h5.parent.mkdir(parents=True, exist_ok=True)
        save_gigapath_h5(
            path=str(gigapath_h5),
            embeddings=gp_embeddings,
            barcodes=gp_barcodes,
            coords=coord_df[["pixel_x", "pixel_y"]].to_numpy(),
        )

    result = encoder.encode(
        adata=adata,
        gigapath_h5=gigapath_h5,
        organ_type=organ_type,
        tech_type=tech_type,
    )
    return {
        "embeddings": np.asarray(result["embeddings"], dtype=np.float32),
        "barcodes": np.asarray(result["barcodes"]).astype(str),
    }
