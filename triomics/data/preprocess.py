"""Preprocessing: train-split stats and standardization."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ._vocab_util import union_preserve_order
from .io import read_sample
from .schema import MODALITY_JOINT, MODALITY_PROTEIN, MODALITY_RNA, SampleSpec
from .splits import make_train_val_mask

_SIGMA_FLOOR = 1e-6


@dataclass
class PreprocStats:
    joint_mu: np.ndarray         # (n_joint,) float32
    joint_sigma: np.ndarray      # (n_joint,) float32
    prot_mu: np.ndarray          # (n_protein,) float32 — in log1p space
    prot_sigma: np.ndarray       # (n_protein,) float32
    rna_mu: np.ndarray           # (n_genes,) float32 — in log1p space
    rna_sigma: np.ndarray        # (n_genes,) float32
    train_library_ids: list[str]
    seed: int
    val_frac: float
    n_joint: int
    gene_vocab: list[str]        # ordered RNA gene symbols for Dec_R / Enc_R
    protein_vocab: list[str] = field(default_factory=list)  # ordered Ensembl ids for Dec_P / Enc_P
    sample_id_to_int: dict[str, int] = field(default_factory=dict)
    symbol2ensembl_path: str | None = None

    @property
    def n_genes(self) -> int:
        return len(self.gene_vocab)

    @property
    def n_protein(self) -> int:
        # Derived from protein_vocab (mirrors n_genes), so there is one source of
        # truth rather than a separately-stored, separately-loaded int.
        return len(self.protein_vocab)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(self.sample_id_to_int.keys())
        values = [self.sample_id_to_int[k] for k in keys]
        np.savez(
            path,
            joint_mu=self.joint_mu,
            joint_sigma=self.joint_sigma,
            prot_mu=self.prot_mu,
            prot_sigma=self.prot_sigma,
            rna_mu=self.rna_mu,
            rna_sigma=self.rna_sigma,
            train_library_ids=np.asarray(self.train_library_ids, dtype="<U128"),
            seed=np.int64(self.seed),
            val_frac=np.float64(self.val_frac),
            n_joint=np.int64(self.n_joint),
            gene_vocab=np.asarray(self.gene_vocab, dtype="<U64"),
            protein_vocab=np.asarray(self.protein_vocab, dtype="<U64"),
            sample_id_keys=np.asarray(keys, dtype="<U128"),
            sample_id_values=np.asarray(values, dtype=np.int64),
            symbol2ensembl_path=np.asarray(
                [self.symbol2ensembl_path or ""], dtype="<U512"
            ),
        )

    @classmethod
    def load(cls, path: Path) -> "PreprocStats":
        with np.load(Path(path), allow_pickle=False) as z:
            keys = [str(s) for s in z["sample_id_keys"].tolist()]
            values = [int(v) for v in z["sample_id_values"].tolist()]
            gene_vocab = (
                [str(s) for s in z["gene_vocab"].tolist()]
                if "gene_vocab" in z.files
                else []
            )
            protein_vocab = (
                [str(s) for s in z["protein_vocab"].tolist()]
                if "protein_vocab" in z.files
                else []
            )
            symbol2ensembl_path = None
            if "symbol2ensembl_path" in z.files:
                raw_path = str(z["symbol2ensembl_path"].reshape(-1)[0])
                symbol2ensembl_path = raw_path or None
            n_genes = len(gene_vocab)
            rna_mu = (
                z["rna_mu"].astype(np.float32)
                if "rna_mu" in z.files
                else np.zeros(n_genes, dtype=np.float32)
            )
            rna_sigma = (
                z["rna_sigma"].astype(np.float32)
                if "rna_sigma" in z.files
                else np.ones(n_genes, dtype=np.float32)
            )
            return cls(
                joint_mu=z["joint_mu"].astype(np.float32),
                joint_sigma=z["joint_sigma"].astype(np.float32),
                prot_mu=z["prot_mu"].astype(np.float32),
                prot_sigma=z["prot_sigma"].astype(np.float32),
                rna_mu=rna_mu,
                rna_sigma=rna_sigma,
                train_library_ids=[str(s) for s in z["train_library_ids"].tolist()],
                seed=int(z["seed"]),
                val_frac=float(z["val_frac"]),
                n_joint=int(z["n_joint"]),
                # n_protein is derived from protein_vocab (property); any n_protein
                # stored by an old stats.npz is ignored.
                gene_vocab=gene_vocab,
                protein_vocab=protein_vocab,
                sample_id_to_int=dict(zip(keys, values)),
                symbol2ensembl_path=symbol2ensembl_path,
            )


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    # First-seen dedup of a single list == union of one list; reuse the shared
    # helper so the order-preserving loop lives in one place (_vocab_util).
    return union_preserve_order([items])


def compute_stats(
    train_specs: list[SampleSpec],
    gene_vocab: list[str],
    protein_vocab: list[str],
    seed: int = 1337,
    val_frac: float = 0.10,
    test_specs: list[SampleSpec] | None = None,
    sample_order: list[str] | None = None,
    symbol2ensembl_path: Path | str | None = None,
) -> PreprocStats:
    """Compute per-feature stats over the requested training samples.

    Val rows are excluded — no leakage. The caller is responsible for passing
    only training specs (held-out test samples must not appear in
    ``train_specs``).

    ``gene_vocab`` is the ordered RNA gene-symbol list produced by
    ``triomics.data.rna.build_gene_vocab`` and is persisted in the stats file so
    that train and eval slice each sample's ``adata.X`` through the same
    columns. RNA stats (``rna_mu`` / ``rna_sigma``) are computed in log1p space
    over the same train mask. ``protein_vocab`` is the analogous ordered Ensembl
    id list from ``triomics.data.protein.build_protein_vocab``; protein stats are
    likewise presence-weighted per id so an antibody absent from a sample's panel
    (zero placeholder) doesn't pull its mean toward log1p(0).

    Samples whose ``modalities`` do not contain ``"joint"`` contribute to the
    protein and RNA stats but not to the joint stats. At least one training
    sample must contain ``"joint"``.

    ``test_specs`` are inspected for shape consistency only (their data is
    never read into the stats arrays). ``sample_order`` defines the persisted
    ``sample_id_to_int`` mapping; if omitted, it defaults to
    ``[s.library_id for s in train_specs] + [s.library_id for s in (test_specs or [])]``
    (deduped, order-preserving).

    Raises ``ValueError`` if any sample's joint/protein dim disagrees with the
    first joint/protein-bearing train spec's dims, or if no training sample
    contains a joint embedding.
    """
    joint_chunks: list[np.ndarray] = []
    # RNA and protein stats are both accumulated per feature with a presence
    # mask: only the samples that actually measured a feature contribute to its
    # mean/std, so a vocab feature absent from a sample's panel (zero placeholder)
    # does not pull its mean toward log1p(0). ``*_counts`` is the per-feature
    # denominator (# of rows).
    n_genes = len(gene_vocab)
    rna_sums = np.zeros(n_genes, dtype=np.float64)
    rna_sumsq = np.zeros(n_genes, dtype=np.float64)
    rna_counts = np.zeros(n_genes, dtype=np.float64)
    n_protein = len(protein_vocab)
    prot_sums = np.zeros(n_protein, dtype=np.float64)
    prot_sumsq = np.zeros(n_protein, dtype=np.float64)
    prot_counts = np.zeros(n_protein, dtype=np.float64)
    train_library_ids: list[str] = []
    n_joint: int | None = None

    def _check_joint_dim(lib: str, joint_dim: int | None) -> None:
        nonlocal n_joint
        if joint_dim is not None:
            if n_joint is None:
                n_joint = joint_dim
            elif joint_dim != n_joint:
                raise ValueError(
                    f"inconsistent joint dim across samples: {lib} has {joint_dim}, "
                    f"expected {n_joint}"
                )

    for spec in train_specs:
        has_joint = MODALITY_JOINT in spec.modalities
        rec = read_sample(
            spec.h5ad_path,
            joint_cache_path=spec.joint_cache_path if has_joint else None,
            gene_vocab=gene_vocab,
            protein_vocab=protein_vocab,
            require_joint=has_joint,
            symbol2ensembl_path=symbol2ensembl_path,
        )
        joint_dim = rec["joint"].shape[1] if rec["joint"] is not None else None
        _check_joint_dim(rec["library_id"], joint_dim)
        # ``slice_protein`` scatters into ``protein_vocab`` so every train sample's
        # protein matrix is ``len(protein_vocab)`` wide by construction; assert it.
        assert rec["protein"].shape[1] == n_protein, (
            f"{rec['library_id']}: sliced protein dim {rec['protein'].shape[1]} != "
            f"len(protein_vocab) {n_protein}"
        )
        n = rec["protein"].shape[0]
        train_mask, _ = make_train_val_mask(n, rec["library_id"], val_frac=val_frac, seed=seed)

        if rec["joint"] is not None:
            joint_chunks.append(rec["joint"][train_mask])
        prot_tr = rec["protein"][train_mask].astype(np.float64)
        prot_present = rec["protein_present"].astype(np.float64)  # (n_protein,)
        prot_log = np.log1p(prot_tr)
        prot_sums += prot_log.sum(axis=0)
        prot_sumsq += (prot_log * prot_log).sum(axis=0)
        prot_counts += prot_present * prot_tr.shape[0]
        if MODALITY_RNA in spec.modalities and rec["rna"] is not None:
            rna_tr = rec["rna"][train_mask].astype(np.float64)
            present = rec["rna_present"].astype(np.float64)  # (n_genes,)
            log = np.log1p(rna_tr)
            rna_sums += log.sum(axis=0)
            rna_sumsq += (log * log).sum(axis=0)
            rna_counts += present * rna_tr.shape[0]
        train_library_ids.append(rec["library_id"])

    # Enforce the joint-train-sample invariant *before* the test loop, so a
    # joint-bearing test sample can't silently set n_joint via _check_joint_dim
    # and bypass this guard. Without this, the script would later fail with an
    # opaque `np.concatenate(empty)` error.
    if n_joint is None:
        raise ValueError(
            "no training sample contains a joint embedding — the joint flow "
            "needs at least one sample with modalities containing 'joint'."
        )

    for spec in test_specs or []:
        has_joint = MODALITY_JOINT in spec.modalities
        has_protein = MODALITY_PROTEIN in spec.modalities
        # Test samples are read on their raw panel (no protein_vocab slicing) and
        # are never scattered into the model's vocab here, so only the joint dim
        # is consistency-checked — the protein flow tolerates a different raw panel.
        rec = read_sample(
            spec.h5ad_path,
            joint_cache_path=spec.joint_cache_path if has_joint else None,
            gene_vocab=None,
            require_joint=has_joint,
            require_protein=has_protein,
            symbol2ensembl_path=symbol2ensembl_path,
        )
        joint_dim = rec["joint"].shape[1] if rec["joint"] is not None else None
        _check_joint_dim(rec["library_id"], joint_dim)

    joint_all = np.concatenate(joint_chunks, axis=0)

    joint_mu = joint_all.mean(axis=0).astype(np.float32)
    joint_sigma = np.maximum(joint_all.std(axis=0, ddof=0), _SIGMA_FLOOR).astype(np.float32)

    have_prot = prot_counts > 0
    prot_denom = np.where(have_prot, prot_counts, 1.0)
    prot_mu_full = prot_sums / prot_denom
    prot_var = prot_sumsq / prot_denom - prot_mu_full * prot_mu_full
    prot_sigma_full = np.maximum(np.sqrt(np.maximum(prot_var, 0.0)), _SIGMA_FLOOR)
    # Antibodies measured by no train sample (not expected for a train-derived
    # union) get the neutral (0, 1) standardization.
    prot_mu = np.where(have_prot, prot_mu_full, 0.0).astype(np.float32)
    prot_sigma = np.where(have_prot, prot_sigma_full, 1.0).astype(np.float32)

    have_rna = rna_counts > 0
    denom = np.where(have_rna, rna_counts, 1.0)
    rna_mu_full = rna_sums / denom
    rna_var = rna_sumsq / denom - rna_mu_full * rna_mu_full
    rna_sigma_full = np.maximum(np.sqrt(np.maximum(rna_var, 0.0)), _SIGMA_FLOOR)
    # Genes measured by no train sample (not expected for a train-derived union)
    # get the neutral (0, 1) standardization.
    rna_mu = np.where(have_rna, rna_mu_full, 0.0).astype(np.float32)
    rna_sigma = np.where(have_rna, rna_sigma_full, 1.0).astype(np.float32)

    if sample_order is None:
        order_source = train_library_ids + [s.library_id for s in (test_specs or [])]
    else:
        order_source = list(sample_order)
    ordered = _dedupe_preserve_order(order_source)
    sample_id_to_int = {lib: i for i, lib in enumerate(ordered)}

    return PreprocStats(
        joint_mu=joint_mu,
        joint_sigma=joint_sigma,
        prot_mu=prot_mu,
        prot_sigma=prot_sigma,
        rna_mu=rna_mu,
        rna_sigma=rna_sigma,
        train_library_ids=train_library_ids,
        seed=seed,
        val_frac=val_frac,
        n_joint=n_joint,
        gene_vocab=list(gene_vocab),
        protein_vocab=list(protein_vocab),  # n_protein is derived from this
        sample_id_to_int=sample_id_to_int,
        symbol2ensembl_path=str(symbol2ensembl_path) if symbol2ensembl_path is not None else None,
    )


def apply_standardize_joint(joint: np.ndarray, stats: PreprocStats) -> np.ndarray:
    return ((joint - stats.joint_mu) / stats.joint_sigma).astype(np.float32)


def apply_standardize_protein(
    protein_raw: np.ndarray, stats: PreprocStats, present: np.ndarray | None = None
) -> np.ndarray:
    """log1p + per-protein z-score, mirroring ``apply_standardize_rna``.

    ``present`` (a ``(n_protein,)`` bool mask) marks accessions the sample
    actually measured. Unobserved accessions are forced to 0 after
    standardization so the encoder receives a clean zero (not ``-mu/sigma``) for a
    missing antibody, matching the zero placeholder stored for it and the
    per-protein mask the loss uses. ``present=None`` standardizes every column
    (legacy / fully-observed panel).
    """
    std = (
        (np.log1p(protein_raw.astype(np.float32)) - stats.prot_mu) / stats.prot_sigma
    ).astype(np.float32)
    if present is not None:
        std = std * present.astype(np.float32)
    return std


def apply_standardize_rna(
    rna_raw: np.ndarray, stats: PreprocStats, present: np.ndarray | None = None
) -> np.ndarray:
    """log1p + per-gene z-score, mirroring ``apply_standardize_protein``.

    ``present`` (a ``(n_genes,)`` bool mask) marks genes the sample actually
    measured. Unobserved genes are forced to 0 after standardization so the
    encoder receives a clean zero (not ``-mu/sigma``) for a missing gene,
    matching the zero placeholder stored for it and the per-gene mask the loss
    uses. ``present=None`` standardizes every column (legacy / fully-observed).
    """
    std = (
        (np.log1p(rna_raw.astype(np.float32)) - stats.rna_mu) / stats.rna_sigma
    ).astype(np.float32)
    if present is not None:
        std = std * present.astype(np.float32)
    return std
