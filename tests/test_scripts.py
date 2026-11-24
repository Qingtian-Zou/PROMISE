"""Tests for the CLI entry points under scripts/.

These scripts are imported as top-level modules via importlib because
``scripts/`` is not a Python package.
"""

from __future__ import annotations

import importlib.util
import gzip
import sys
import types
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.io
import scipy.sparse as sp

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_script_module(name: str):
    """Import ``scripts/<name>.py`` as a top-level module.

    The module must be registered in ``sys.modules`` BEFORE ``exec_module`` so
    ``@dataclass`` introspection (which looks up the module via
    ``sys.modules[cls.__module__]``) can resolve string-form type annotations
    like ``np.ndarray | None``.
    """
    if name in sys.modules:
        return sys.modules[name]
    path = _REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    finally:
        try:
            sys.path.remove(str(path.parent))
        except ValueError:
            pass
    return mod


def _load_tool_module(name: str):
    path = _REPO_ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return mod


# --- scripts/compute_joint_embeddings.py ------------------------------------


def _write_min_h5ad(path: Path) -> None:
    """Minimal .h5ad — folder discovery only reads filenames, not contents."""
    lib = path.stem
    X = np.zeros((3, 4), dtype=np.float32)
    obs = pd.DataFrame(index=[f"{lib}_b{i}" for i in range(3)])
    var = pd.DataFrame(index=[f"G{i}" for i in range(4)])
    ad.AnnData(X=X, obs=obs, var=var).write_h5ad(path)


def test_discover_h5ad_map_spans_train_and_test_folders(tmp_path: Path):
    """``_discover_h5ad_map`` maps library_id -> path across both folders."""
    mod = _load_script_module("compute_joint_embeddings")
    train = tmp_path / "train"
    test = tmp_path / "test"
    train.mkdir()
    test.mkdir()
    _write_min_h5ad(train / "lib_a.h5ad")
    _write_min_h5ad(test / "lib_c.h5ad")
    cfg = {"data": {"train_folder": str(train), "test_folder": str(test)}}
    m = mod._discover_h5ad_map(cfg)
    assert set(m) == {"lib_a", "lib_c"}
    assert m["lib_a"].name == "lib_a.h5ad"


def test_discover_h5ad_map_rejects_overlap(tmp_path: Path):
    """A library_id in both folders is a hard error (cache-key collision)."""
    mod = _load_script_module("compute_joint_embeddings")
    train = tmp_path / "train"
    test = tmp_path / "test"
    train.mkdir()
    test.mkdir()
    _write_min_h5ad(train / "dup.h5ad")
    _write_min_h5ad(test / "dup.h5ad")
    cfg = {"data": {"train_folder": str(train), "test_folder": str(test)}}
    with pytest.raises(SystemExit, match="multiple folders"):
        mod._discover_h5ad_map(cfg)


def test_joint_dropped_by_override():
    """A modality_overrides entry without 'joint' opts the sample out of the joint flow."""
    mod = _load_script_module("compute_joint_embeddings")
    overrides = {"rp_only": ["rna", "protein"], "keeps_joint": ["rna", "joint"]}
    assert mod._joint_dropped_by_override("rp_only", overrides) is True
    # 'joint' still requested -> not dropped.
    assert mod._joint_dropped_by_override("keeps_joint", overrides) is False
    # No override at all -> not dropped (sample governed by image detection).
    assert mod._joint_dropped_by_override("unlisted", overrides) is False
    assert mod._joint_dropped_by_override("anything", {}) is False


def test_resolve_devices_non_cuda_config_is_single(monkeypatch):
    """A non-'cuda' config device is honored verbatim as a length-1 (sequential) list."""
    mod = _load_script_module("compute_joint_embeddings")
    assert mod._resolve_devices("cpu", None) == ["cpu"]
    # An explicit GPU pin in config bypasses auto-detect and stays length 1.
    assert mod._resolve_devices("cuda:1", None) == ["cuda:1"]


def test_resolve_devices_cuda_unavailable_falls_back_to_cpu(monkeypatch):
    """'cuda' config + no CUDA -> ['cpu'] (mirrors the original fallback)."""
    mod = _load_script_module("compute_joint_embeddings")
    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: False)
    assert mod._resolve_devices("cuda", None) == ["cpu"]


def test_resolve_devices_autodetects_all_visible_gpus(monkeypatch):
    """'cuda' config + N visible GPUs + no --devices -> cuda:0..N-1."""
    mod = _load_script_module("compute_joint_embeddings")
    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod.torch.cuda, "device_count", lambda: 3)
    assert mod._resolve_devices("cuda", None) == ["cuda:0", "cuda:1", "cuda:2"]


def test_resolve_devices_honors_and_dedupes_explicit(monkeypatch):
    """--devices is honored verbatim (order preserved) and deduped."""
    mod = _load_script_module("compute_joint_embeddings")
    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod.torch.cuda, "device_count", lambda: 4)
    assert mod._resolve_devices("cuda", ["cuda:2", "cuda:0"]) == ["cuda:2", "cuda:0"]
    # Duplicate GPU would put two workers on one device -> deduped.
    assert mod._resolve_devices("cuda", ["cuda:0", "cuda:0", "cuda:1"]) == ["cuda:0", "cuda:1"]


def test_resolve_devices_rejects_bad_devices(monkeypatch):
    """Out-of-range indices and non-cuda entries are hard errors."""
    mod = _load_script_module("compute_joint_embeddings")
    monkeypatch.setattr(mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(mod.torch.cuda, "device_count", lambda: 2)
    with pytest.raises(SystemExit, match="only 2 CUDA"):
        mod._resolve_devices("cuda", ["cuda:5"])
    with pytest.raises(SystemExit, match="must be CUDA devices"):
        mod._resolve_devices("cuda", ["cpu"])


def test_use_parallel_gate():
    """Fan out only with >=2 devices AND >=2 samples AND not --serial."""
    mod = _load_script_module("compute_joint_embeddings")
    assert mod._use_parallel(2, 2, serial=False) is True
    assert mod._use_parallel(4, 3, serial=False) is True
    assert mod._use_parallel(1, 5, serial=False) is False  # single GPU
    assert mod._use_parallel(2, 1, serial=False) is False  # one sample
    assert mod._use_parallel(2, 2, serial=True) is False   # forced serial


# --- scripts/convert_to_h5ad.py / scripts/_visium_io.py ---------------------


def _write_10x_matrix(matrix_dir: Path, features: list[tuple[str, str, str]]) -> None:
    matrix_dir.mkdir(parents=True)
    pd.Series(["BC0", "BC1"]).to_csv(
        matrix_dir / "barcodes.tsv.gz",
        sep="\t",
        header=False,
        index=False,
        compression="gzip",
    )
    # The pre-baked Ensembl table the converter overrides ids from.
    pd.DataFrame(features).to_csv(
        matrix_dir / "features_ensembl.tsv.gz",
        sep="\t",
        header=False,
        index=False,
        compression="gzip",
    )
    # The standard 10x features.tsv.gz scanpy.read_10x_mtx reads — same symbols and
    # feature types, raw (overridden) column-1 id — as in a real sample folder.
    standard = [(f"RAWID{i}", sym, ftype) for i, (_eid, sym, ftype) in enumerate(features)]
    pd.DataFrame(standard).to_csv(
        matrix_dir / "features.tsv.gz",
        sep="\t",
        header=False,
        index=False,
        compression="gzip",
    )
    scipy.io.mmwrite(
        matrix_dir / "matrix.mtx",
        sp.coo_matrix(np.ones((len(features), 2), dtype=np.float32)),
    )
    with open(matrix_dir / "matrix.mtx", "rb") as src, gzip.open(
        matrix_dir / "matrix.mtx.gz", "wb"
    ) as dst:
        dst.write(src.read())
    (matrix_dir / "matrix.mtx").unlink()


def test_read_10x_mtx_ensembl_drops_lowercase_sentinel_ids(tmp_path: Path):
    """'na'/'nan' sentinel ids are dropped (both modalities); duplicate kept symbols
    are made unique by scanpy."""
    mod = _load_script_module("convert_to_h5ad")
    matrix_dir = tmp_path / "filtered_feature_bc_matrix"
    _write_10x_matrix(
        matrix_dir,
        [
            ("ENSG00000134215", "VAV3", "Gene Expression"),
            ("nan", "CD45", "Antibody Capture"),
            ("na", "CD163", "Antibody Capture"),
            ("ENSG00000177575", "CD163", "Antibody Capture"),
        ],
    )

    adata, n_dropped = mod.read_10x_mtx_ensembl(matrix_dir)

    assert n_dropped == 2
    assert adata.var_names.to_list() == ["VAV3", "CD163-1"]
    assert adata.var["gene_ids"].to_list() == ["ENSG00000134215", "ENSG00000177575"]


def test_read_10x_mtx_ensembl_gates_protein_by_wellformed_ensg_not_rna_panel(tmp_path: Path):
    """Antibody Capture targets accept any well-formed human ENSG (decoupled from
    STPath's RNA panel, since the protein head trains from scratch); Gene Expression
    still requires RNA-panel membership."""
    mod = _load_script_module("convert_to_h5ad")
    matrix_dir = tmp_path / "filtered_feature_bc_matrix"
    out_of_panel = "ENSG99999999999"  # well-formed human ENSG, NOT in STPath's RNA set
    _write_10x_matrix(
        matrix_dir,
        [
            ("ENSG00000134215", "VAV3", "Gene Expression"),   # in-set GE -> kept
            (out_of_panel, "GENE_X", "Gene Expression"),      # out-of-set GE -> dropped
            (out_of_panel, "AB_X", "Antibody Capture"),       # out-of-set AC -> KEPT
            ("nan", "AB_ctrl", "Antibody Capture"),           # sentinel id -> dropped
        ],
    )

    adata, n_dropped = mod.read_10x_mtx_ensembl(matrix_dir)

    assert n_dropped == 2
    assert adata.var_names.to_list() == ["VAV3", "AB_X"]
    assert adata.var["gene_ids"].to_list() == ["ENSG00000134215", out_of_panel]
    assert adata.var["feature_types"].to_list() == ["Gene Expression", "Antibody Capture"]


def test_read_10x_mtx_ensembl_missing_table_points_at_tool(tmp_path: Path):
    """Pointing the converter at a raw 10x output (only the standard
    ``features.tsv.gz`` present, not the pre-baked ``features_ensembl.tsv.gz``)
    must raise an actionable error naming the tool that generates the required
    table — not a bare "missing file" the user can't act on.
    """
    mod = _load_script_module("convert_to_h5ad")
    matrix_dir = tmp_path / "filtered_feature_bc_matrix"
    matrix_dir.mkdir(parents=True)
    # A raw 10x output ships the standard features.tsv.gz, not the *_ensembl one.
    pd.DataFrame([("ENSG00000134215", "VAV3", "Gene Expression")]).to_csv(
        matrix_dir / "features.tsv.gz",
        sep="\t",
        header=False,
        index=False,
        compression="gzip",
    )

    with pytest.raises(FileNotFoundError, match="features_to_ensembl"):
        mod.read_10x_mtx_ensembl(matrix_dir)


def test_split_antibody_capture_does_not_emit_truthy_nan_id():
    mod = _load_script_module("_visium_io")
    adata = ad.AnnData(
        X=np.ones((2, 2), dtype=np.float32),
        obs=pd.DataFrame(index=["BC0", "BC1"]),
        var=pd.DataFrame(
            {
                "feature_types": ["Gene Expression", "Antibody Capture"],
                "gene_ids": ["ENSG00000134215", np.nan],
            },
            index=["VAV3", "Mouse_IgG1"],
        ),
    )

    _, _, protein_names, protein_ids = mod.split_antibody_capture(adata)

    assert protein_names == []
    assert protein_ids == []


# --- tools/features_to_ensembl.py -------------------------------------------


def test_features_to_ensembl_handles_all_empty_first_column_and_controls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    fake_mygene = types.SimpleNamespace(MyGeneInfo=lambda: None)
    monkeypatch.setitem(sys.modules, "mygene", fake_mygene)
    mod = _load_tool_module("features_to_ensembl")

    class DummyMyGene:
        def querymany(self, queries, **kwargs):
            return [{"query": q, "ensembl": {"gene": "ENSG00000081237"}} for q in queries]

    monkeypatch.setattr(mod.mygene, "MyGeneInfo", DummyMyGene)
    features_path = tmp_path / "features.tsv.gz"
    pd.DataFrame(
        [
            ["", "Mouse_IgG1", "Antibody Capture"],
            ["", "CD45", "Antibody Capture"],
        ]
    ).to_csv(
        features_path,
        sep="\t",
        header=False,
        index=False,
        compression="gzip",
    )

    out = mod.features_to_ensembl(features_path)

    assert pd.isna(out.loc[0, "ensembl_id"])
    assert out.loc[1, "ensembl_id"] == "ENSG00000081237"


# --- scripts/compute_preproc_stats.py ---------------------------------------


def test_resolve_symbol2ensembl_path_is_cwd_independent():
    """With no stpath.weights_dir, persist None so the loader falls back to the
    absolute __file__-derived default (cwd- and relocation-independent), not a relative
    path baked into stats.npz. An explicit weights_dir resolves to an absolute path."""
    mod = _load_script_module("compute_preproc_stats")
    assert mod._resolve_symbol2ensembl_path({}) is None
    out = mod._resolve_symbol2ensembl_path({"weights_dir": "model_weights/stpath"})
    assert out is not None and out.is_absolute()
    assert out.name == "symbol2ensembl.json"


# --- scripts/run_infer.py ---------------------------------------------------


def _make_unrelated_h5ad(path: Path, n: int = 4, n_genes: int = 5) -> None:
    """h5ad with no obsm['X_stpath']/'protein'/'IF_intensity' and var_names
    that share no genes with any plausible gene_vocab."""
    rng = np.random.default_rng(0)
    X = rng.integers(0, 5, (n, n_genes), dtype=np.int32).astype(np.float32)
    var = pd.DataFrame(index=[f"UNRELATED_{i}" for i in range(n_genes)])
    obs = pd.DataFrame(index=[f"BC_{i}" for i in range(n)])
    ad.AnnData(X=X, obs=obs, var=var).write_h5ad(path)


def test_load_input_rejects_unrelated_h5ad_with_no_overlap(tmp_path: Path):
    """An h5ad with no obsm modalities AND zero gene overlap with the
    trained vocab must raise — not silently slice an all-zero RNA matrix.
    """
    run_infer = _load_script_module("run_infer")
    path = tmp_path / "unrelated.h5ad"
    _make_unrelated_h5ad(path, n=4, n_genes=5)

    with pytest.raises(ValueError, match="no usable modalities"):
        run_infer.load_input(
            input_h5ad=path,
            force_embeddings=None,
            gene_vocab=["DIFFERENT_GENE_A", "DIFFERENT_GENE_B"],
            protein_vocab=[],
        )


def test_load_input_refuses_protein_without_protein_ids(tmp_path: Path):
    """An input carrying obsm['protein'] but no uns['protein_ids'] cannot be
    scattered into the trained Ensembl protein vocab. The Ensembl-id migration
    deliberately removed the symbol->UniProt fallback, so this must fail loudly
    (pointing the user to re-convert) rather than silently drop the protein
    modality the input actually carries.
    """
    run_infer = _load_script_module("run_infer")
    n, n_ab = 4, 3
    rng = np.random.default_rng(0)
    adata = ad.AnnData(
        X=np.zeros((n, 1), dtype=np.float32),
        obs=pd.DataFrame(index=[f"BC_{i}" for i in range(n)]),
        var=pd.DataFrame(index=["g0"]),
    )
    adata.obsm["protein"] = rng.random((n, n_ab)).astype(np.float32)
    adata.uns["protein_names"] = [f"AB_{i}" for i in range(n_ab)]
    # deliberately NO adata.uns["protein_ids"]. NB: the filename must not contain
    # "protein_ids" — load_input interpolates the input path into *both* the guard
    # message and the unrelated "no usable modalities" error, so a colliding name
    # would let this test pass even if the protein flow were silently dropped.
    path = tmp_path / "sample.h5ad"
    adata.write_h5ad(path)

    # Match a phrase unique to the protein-ids guard (not the path, not the
    # "no usable modalities" fallthrough) so the assertion proves the guard fired.
    with pytest.raises(ValueError, match="per-antibody Ensembl ids"):
        run_infer.load_input(
            input_h5ad=path,
            force_embeddings=None,
            gene_vocab=[],  # RNA flow off, so the protein guard is what fires
            protein_vocab=["ENSG00000081237"],  # non-empty -> protein flow active
        )


def test_load_input_accepts_h5ad_with_partial_gene_overlap(tmp_path: Path):
    """If at least one vocab gene (ENSG) resolves from adata.var_names, RNA
    counts as a usable modality and load_input succeeds with the missing genes
    zero-padded. The vocabulary is keyed by human ENSEMBL ids; each var_name is
    resolved through symbol2ensembl.json.
    """
    run_infer = _load_script_module("run_infer")
    n, n_genes = 4, 5
    rng = np.random.default_rng(0)
    X = rng.integers(0, 5, (n, n_genes), dtype=np.int32).astype(np.float32)
    # VAV3 -> ENSG00000134215 (present in symbol2ensembl); the rest don't matter.
    var = pd.DataFrame(index=["VAV3", "G_B", "G_C", "G_D", "G_E"])
    obs = pd.DataFrame(index=[f"BC_{i}" for i in range(n)])
    path = tmp_path / "overlap.h5ad"
    ad.AnnData(X=X, obs=obs, var=var).write_h5ad(path)

    inputs = run_infer.load_input(
        input_h5ad=path,
        force_embeddings=None,
        # one overlapping ENSG (VAV3), one absent ENSG.
        gene_vocab=["ENSG00000134215", "ENSG00000000000"],
        protein_vocab=[],
    )
    assert inputs.rna is not None
    assert inputs.rna.shape == (n, 2)
    assert inputs.rna_present is not None
    np.testing.assert_array_equal(inputs.rna_present, np.array([True, False]))
    # VAV3 (overlap) takes adata.X[:, 0]; the absent ENSG is zero-padded.
    np.testing.assert_array_equal(inputs.rna[:, 0], X[:, 0].astype(np.int32))
    np.testing.assert_array_equal(inputs.rna[:, 1], np.zeros(n, dtype=np.int32))


def test_resolve_vocab_symbols_roundtrips_and_falls_back():
    """A present vocab id resolves to a symbol that forward-maps back to that id;
    an absent id falls back to itself. Robust to the JSON map's key order.
    """
    run_infer = _load_script_module("run_infer")
    from triomics.data.gene_ids import get_symbol2ensembl

    # Genes: ENSG00000134215 (VAV3) present, ENSG00000000000 absent.
    sym2ens = get_symbol2ensembl()
    gene_syms = run_infer.resolve_vocab_symbols(
        ["ENSG00000134215", "ENSG00000000000"], get_symbol2ensembl
    )
    assert sym2ens[gene_syms[0]] == "ENSG00000134215"
    assert gene_syms[1] == "ENSG00000000000"  # no symbol -> id fallback

    # Proteins now share the target gene's Ensembl id, resolved via the same map.
    prot_id = sym2ens.get("PTPRC") or next(iter(sym2ens.values()))
    prot_syms = run_infer.resolve_vocab_symbols(
        [prot_id, "ENSG00000000000"], get_symbol2ensembl
    )
    assert sym2ens[prot_syms[0]] == prot_id
    assert prot_syms[1] == "ENSG00000000000"  # no symbol -> id fallback


def test_resolve_vocab_symbols_falls_back_when_map_unavailable():
    """If the loader raises (e.g. map file missing), every id maps to itself."""
    run_infer = _load_script_module("run_infer")

    def _broken_loader():
        raise FileNotFoundError("no map here")

    vocab = ["ENSG00000134215", "P08575"]
    assert run_infer.resolve_vocab_symbols(vocab, _broken_loader) == vocab


def test_write_output_labels_imputed_matrices(tmp_path: Path):
    """write_output attaches aligned id+symbol lists for emitted reconstructions
    and leaves an input-carried uns['protein_names'] untouched.
    """
    run_infer = _load_script_module("run_infer")
    n, n_genes, n_protein = 3, 2, 2
    rng = np.random.default_rng(0)
    adata_in = ad.AnnData(
        X=np.zeros((n, 1), dtype=np.float32),
        obs=pd.DataFrame(index=[f"BC_{i}" for i in range(n)]),
    )
    adata_in.uns["protein_names"] = ["INPUT_PANEL_A", "INPUT_PANEL_B", "INPUT_PANEL_C"]

    infer_out = run_infer.InferOutputs(
        r_from_ri=rng.standard_normal((n, n_genes)).astype(np.float32),
        p_from_p=rng.standard_normal((n, n_protein)).astype(np.float32),
    )
    out_path = tmp_path / "out.h5ad"
    run_infer.write_output(
        adata_in, infer_out, out_path, provenance={},
        gene_ids=["ENSG_A", "ENSG_B"], gene_symbols=["GENE_A", "GENE_B"],
        protein_ids=["P_A", "P_B"], protein_symbols=["PROT_A", "PROT_B"],
    )

    out = ad.read_h5ad(out_path)
    rna = out.uns["triomics_rna_names"]
    assert list(rna["ensembl_id"]) == ["ENSG_A", "ENSG_B"]
    assert list(rna["symbol"]) == ["GENE_A", "GENE_B"]
    assert len(rna["ensembl_id"]) == out.obsm["r_from_ri"].shape[1]
    prot = out.uns["triomics_protein_names"]
    assert list(prot["ensembl_id"]) == ["P_A", "P_B"]
    assert list(prot["symbol"]) == ["PROT_A", "PROT_B"]
    assert len(prot["ensembl_id"]) == out.obsm["p_from_p"].shape[1]
    # The input panel names are preserved, not clobbered by the imputed vocab.
    assert list(out.uns["protein_names"]) == [
        "INPUT_PANEL_A", "INPUT_PANEL_B", "INPUT_PANEL_C"
    ]


def test_write_output_omits_names_for_latents_only(tmp_path: Path):
    """A latents-only run (no r_from_*/p_from_*) writes neither name dict."""
    run_infer = _load_script_module("run_infer")
    n = 3
    adata_in = ad.AnnData(
        X=np.zeros((n, 1), dtype=np.float32),
        obs=pd.DataFrame(index=[f"BC_{i}" for i in range(n)]),
    )
    infer_out = run_infer.InferOutputs(
        z_ri=np.zeros((n, 4), dtype=np.float32),
    )
    out_path = tmp_path / "latents.h5ad"
    run_infer.write_output(
        adata_in, infer_out, out_path, provenance={},
        gene_ids=["ENSG_A"], gene_symbols=["GENE_A"],
        protein_ids=["P_A"], protein_symbols=["PROT_A"],
    )

    out = ad.read_h5ad(out_path)
    assert "triomics_rna_names" not in out.uns
    assert "triomics_protein_names" not in out.uns
