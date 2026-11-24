"""Regenerate per-sample joint RNA+image embeddings via the vendored STPath FM.

Discovers every ``.h5ad`` under ``data.train_folder`` + ``data.test_folder``,
keeps only the image-bearing samples (the joint embedding fuses RNA *and* an
H&E image, so image-less samples have no joint embedding to compute and are
logged + skipped), runs the frozen STPath FM over each kept sample's raw h5ad
and its Gigapath sidecar (under
``data.embeddings_cache_root/<library_id>/gigapath_features.h5``), and writes
``joint.npz`` under ``data.embeddings_cache_root/<library_id>/``. The sidecar
holds two arrays: ``embeddings`` ``(n_kept, 512)`` float32 and ``barcodes``
``(n_kept,)`` str. The data loader consumes this sidecar alongside the raw
h5ad — see ``triomics.data.io.read_sample``.

If the Gigapath sidecar is missing it is computed in-process via the vendored
Prov-Gigapath tile encoder (``triomics.models.stpath.gigapath``), so the
project is self-contained — no external feature-extraction step required.
On first run the encoder downloads Prov-Gigapath weights from HuggingFace
(gated repo: accept the EULA and run ``huggingface-cli login``).

On a multi-GPU host the samples are fanned out **one per GPU**, auto-detecting
every visible CUDA device (honors ``CUDA_VISIBLE_DEVICES``). Each GPU runs one
sample at a time, so its VRAM profile matches the single-process run. Pass
``--devices`` to restrict the GPU set or ``--serial`` to force the original
single-process loop. A failing sample is isolated (logged + skipped) so it
never sinks the rest of the batch; the script exits non-zero if any failed.

Usage:
    # auto-detect every visible GPU, one sample per GPU
    pyenv exec python scripts/compute_joint_embeddings.py --config configs/triomics_v1.yaml
    # restrict to two specific GPUs
    pyenv exec python scripts/compute_joint_embeddings.py --config configs/triomics_v1.yaml \
        --devices cuda:0 cuda:1
    # force the original single-process loop
    pyenv exec python scripts/compute_joint_embeddings.py --config configs/triomics_v1.yaml --serial
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import queue
import sys
import traceback
from pathlib import Path

import anndata as ad
import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from triomics.data import MODALITY_JOINT, h5ad_has_image  # noqa: E402
from triomics.data.joint_encoder import (  # noqa: E402
    DEFAULT_DEVICE,
    DEFAULT_STPATH_WEIGHTS_DIR,
    DEFAULT_TECH_TYPE,
    JointEncoder,
    compute_sample_joint,
    infer_organ_type,
)
from triomics.train import apply_overrides, load_config  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    p.add_argument(
        "--override",
        action="append",
        default=[],
        help="key.path=value override (yaml-parsed). Can be repeated.",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Recompute embeddings even if a cached joint.npz exists.",
    )
    p.add_argument(
        "--samples",
        nargs="+",
        default=None,
        help="Restrict to these library_ids (default: every image-bearing sample "
             "under data.train_folder + data.test_folder).",
    )
    p.add_argument(
        "--devices",
        nargs="+",
        default=None,
        help="GPU device strings to fan samples out across, e.g. "
             "--devices cuda:0 cuda:1 (one sample per GPU at a time). Default: "
             "auto-detect every visible CUDA device when train.device is 'cuda'.",
    )
    p.add_argument(
        "--serial",
        action="store_true",
        help="Force single-process loop even on a multi-GPU host.",
    )
    return p.parse_args()


def _discover_h5ad_map(cfg: dict) -> dict[str, Path]:
    """Map ``library_id -> h5ad path`` across ``data.train_folder`` + ``data.test_folder``.

    A stem present in both folders is a hard error (the embeddings cache is
    keyed by library_id, so a collision would clobber one sample's cache).
    """
    data_cfg = cfg["data"]
    folders: list[Path] = [Path(data_cfg["train_folder"])]
    if data_cfg.get("test_folder"):
        folders.append(Path(data_cfg["test_folder"]))
    found: dict[str, Path] = {}
    for folder in folders:
        if not folder.exists():
            continue
        for path in sorted(folder.iterdir()):
            if not (path.is_file() and path.suffix == ".h5ad"):
                continue
            lib = path.stem
            if lib in found:
                raise SystemExit(
                    f"library_id {lib!r} appears in multiple folders "
                    f"({found[lib]} and {path}); train_folder / test_folder must be disjoint."
                )
            found[lib] = path
    return found


def _joint_dropped_by_override(lib: str, modality_overrides: dict) -> bool:
    """True iff ``data.modality_overrides`` restricts ``lib`` to a set without ``joint``.

    Such a sample has explicitly opted out of the joint flow, so there is no
    joint embedding to compute — mirrors ``triomics.data.discover_sample_specs``.
    """
    if lib not in modality_overrides:
        return False
    requested = {str(m) for m in modality_overrides[lib]}
    return MODALITY_JOINT not in requested


def _resolve_devices(config_device: str, cli_devices: list[str] | None) -> list[str]:
    """Resolve the list of device strings the run will use.

    - ``config_device`` is not ``"cuda"`` → ``[config_device]`` (length 1 →
      sequential; honors an explicit ``"cuda:0"``/``"cpu"`` pinned in config).
    - ``config_device == "cuda"`` but CUDA unavailable → print the fallback line
      and return ``["cpu"]``.
    - ``config_device == "cuda"`` with CUDA available:
        - ``cli_devices`` given → validate each is ``cuda:<i>`` with
          ``i < device_count()`` (else ``SystemExit``), dedupe preserving order
          (two workers on one GPU would break the one-sample-per-GPU invariant),
          and return it.
        - else → auto-detect every visible GPU: ``["cuda:0", …, f"cuda:{n-1}"]``.
    """
    if config_device != "cuda":
        return [config_device]
    if not torch.cuda.is_available():
        print("[compute_joint] CUDA requested but unavailable; falling back to CPU.")
        return ["cpu"]
    n = torch.cuda.device_count()
    if not cli_devices:
        return [f"cuda:{i}" for i in range(n)]

    resolved: list[str] = []
    seen: set[str] = set()
    for dev in cli_devices:
        if not dev.startswith("cuda"):
            raise SystemExit(
                f"--devices entries must be CUDA devices (e.g. cuda:0); got {dev!r}."
            )
        if ":" in dev:
            try:
                idx = int(dev.split(":", 1)[1])
            except ValueError:
                raise SystemExit(f"--devices: cannot parse a GPU index from {dev!r}.")
        else:
            idx = 0
        if idx >= n:
            raise SystemExit(
                f"--devices names {dev!r} but only {n} CUDA device(s) are visible "
                f"(valid indices 0..{n - 1}). Check CUDA_VISIBLE_DEVICES."
            )
        norm = f"cuda:{idx}"
        if norm not in seen:
            seen.add(norm)
            resolved.append(norm)
    return resolved


def _use_parallel(n_devices: int, n_samples: int, serial: bool) -> bool:
    """True iff we should fan out across GPUs (≥2 devices, ≥2 samples, not --serial)."""
    return (not serial) and n_devices >= 2 and n_samples >= 2


def _log_status(st: dict) -> None:
    """Print one sample's outcome — shared by the sequential and parallel paths.

    Called in real time as each sample finishes (the parallel collector receives
    statuses as workers report them), so progress is visible while the run is in
    flight. Full tracebacks for failures are dumped together at the end of
    ``main`` instead.
    """
    lib, device, status = st["lib"], st["device"], st["status"]
    if status == "cached":
        print(
            f"[compute_joint][{device}] {lib}: cache exists → {st['path']} "
            "(use --force to recompute)."
        )
    elif status == "computed":
        print(
            f"[compute_joint][{device}] {lib}: wrote {st['path']} "
            f"(shape={st['shape']}, n_dropped={st['n_dropped']})."
        )
    elif status == "error":
        print(
            f"[compute_joint][{device}] {lib}: ERROR → {st['error']}",
            file=sys.stderr,
        )


def compute_one_sample(
    *,
    lib: str,
    h5ad_path: Path,
    encoder: JointEncoder,
    device: str,
    cfg_static: dict,
) -> dict:
    """Compute + cache one sample's ``joint.npz`` and return a status dict.

    The single unit of work for both the sequential loop and the parallel
    workers. The Gigapath-sidecar + STPath forward pass is delegated to
    ``triomics.data.joint_encoder.compute_sample_joint``; this wrapper owns only
    the ``joint.npz`` cache policy and the status dict the callers log + tally.
    """
    cache_root = Path(cfg_static["cache_root"])
    out_dir = cache_root / lib
    out_dir.mkdir(parents=True, exist_ok=True)
    cached = out_dir / "joint.npz"
    if cached.exists() and not cfg_static["force"]:
        return {"lib": lib, "device": device, "status": "cached", "path": str(cached)}

    organ_overrides = cfg_static["organ_overrides"]
    organ_type = infer_organ_type(lib, organ_overrides)
    organ_src = "override" if lib in organ_overrides else "inferred"
    print(
        f"[compute_joint][{device}] {lib}: computing "
        f"(organ={organ_type!r} [{organ_src}], tech={cfg_static['tech_type']!r})",
        flush=True,
    )

    adata = ad.read_h5ad(h5ad_path)
    adata.var_names_make_unique()
    gp_h5 = out_dir / "gigapath_features.h5"

    result = compute_sample_joint(
        adata=adata,
        library_id=lib,
        gigapath_h5=gp_h5,
        encoder=encoder,
        h5ad_path=h5ad_path,
        fullres_image=cfg_static["gp_fullres_overrides"].get(lib),
        organ_type=organ_type,
        tech_type=cfg_static["tech_type"],
        device=device,
        gp_batch_size=cfg_static["gp_batch_size"],
        gp_num_workers=cfg_static["gp_num_workers"],
        gp_precision=cfg_static["gp_precision"],
        force_gigapath=cfg_static["force"],
        progress=cfg_static["show_progress"],
    )
    embeddings = result["embeddings"]      # (n_kept, 512) f32, already cast upstream
    kept_barcodes = result["barcodes"]     # (n_kept,) str
    np.savez(cached, embeddings=embeddings, barcodes=kept_barcodes)

    n_dropped = int(adata.n_obs - embeddings.shape[0])
    shape = tuple(int(x) for x in embeddings.shape)

    # Release this sample's host + device memory before the next one so VRAM
    # (and RAM for the loaded h5ad) doesn't accumulate across a worker's samples.
    del adata, result, embeddings, kept_barcodes
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()

    return {
        "lib": lib,
        "device": device,
        "status": "computed",
        "path": str(cached),
        "shape": shape,
        "n_dropped": n_dropped,
        "organ": organ_type,
        "organ_src": organ_src,
    }


def _worker_loop(device, task_q, result_q, weights_dir, cfg_static):
    """One GPU's worker process: build the encoder once, then drain the queue.

    Runs in a spawned subprocess bound to ``device``. Builds a single
    ``JointEncoder`` (STPath weights resident for the worker's lifetime) and
    processes ``(lib, h5ad_path)`` items until the ``None`` sentinel. Per-sample
    exceptions are isolated and reported via ``result_q`` so one bad sample never
    sinks the batch. If the encoder itself fails to build, the remaining tasks
    are drained as errors so the parent's result count still closes (no deadlock).
    """
    try:
        encoder = JointEncoder(weights_dir=weights_dir, device=device)
    except Exception as e:  # noqa: BLE001 — report, don't crash the whole run
        err = f"encoder build failed on {device}: {e!r}"
        tb = traceback.format_exc()
        while True:
            item = task_q.get()
            if item is None:
                break
            lib = item[0]
            result_q.put(
                {"lib": lib, "device": device, "status": "error", "error": err, "traceback": tb}
            )
        return

    while True:
        item = task_q.get()
        if item is None:  # sentinel → this worker is done
            break
        lib, h5ad_path = item
        try:
            st = compute_one_sample(
                lib=lib,
                h5ad_path=Path(h5ad_path),
                encoder=encoder,
                device=device,
                cfg_static=cfg_static,
            )
        except Exception as e:  # noqa: BLE001 — isolate this sample, keep going
            st = {
                "lib": lib,
                "device": device,
                "status": "error",
                "error": repr(e),
                "traceback": traceback.format_exc(),
            }
        result_q.put(st)


def _run_parallel(devices: list[str], libs: dict[str, Path], weights_dir: Path,
                  cfg_static: dict) -> list[dict]:
    """Fan samples out across ``devices`` — one worker process per GPU.

    Returns one status dict per sample (order not guaranteed). Uses a *local*
    spawn context for the GPU-owning workers (CUDA-safe) without touching the
    global start method, so the inner Gigapath ``DataLoader`` keeps forking its
    CPU-only workers (fast, and the same fork-after-CUDA-init the single-process
    path already relies on). Workers are non-daemonic ``ctx.Process`` (never a
    ``multiprocessing.Pool``, whose daemonic workers forbid the DataLoader's
    child processes).

    Note: a worker that hard-crashes (segfault / OOM-killer) can't report a
    status; the collector therefore polls with a timeout and stops once every
    worker has exited, synthesizing error statuses for any unreported sample so
    the parent never blocks forever.
    """
    ctx = mp.get_context("spawn")
    task_q = ctx.Queue()
    result_q = ctx.Queue()

    items = list(libs.items())
    n_workers = min(len(devices), len(items))
    for lib, path in items:
        task_q.put((lib, str(path)))
    for _ in range(n_workers):
        task_q.put(None)  # one sentinel per worker

    procs = []
    for i in range(n_workers):
        p = ctx.Process(
            target=_worker_loop,
            args=(devices[i], task_q, result_q, str(weights_dir), cfg_static),
            daemon=False,  # non-daemon: the inner Gigapath DataLoader may fork
        )
        p.start()
        procs.append(p)
    print(
        f"[compute_joint] Dispatched {len(items)} sample(s) across "
        f"{n_workers} GPU worker(s): {devices[:n_workers]}",
        flush=True,
    )

    results: list[dict] = []
    try:
        remaining = len(items)
        while remaining > 0:
            try:
                st = result_q.get(timeout=5.0)
            except queue.Empty:
                if not any(p.is_alive() for p in procs):
                    break  # all workers gone but results outstanding → hard crash
                continue
            _log_status(st)
            results.append(st)
            remaining -= 1
        for p in procs:
            p.join()
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()

    reported = {st["lib"] for st in results}
    for lib in libs:
        if lib not in reported:
            st = {
                "lib": lib,
                "device": "?",
                "status": "error",
                "error": "worker exited without reporting (hard crash / OOM-killed?)",
                "traceback": "",
            }
            _log_status(st)
            results.append(st)
    return results


def _run_sequential(devices: list[str], libs: dict[str, Path], weights_dir: Path,
                    cfg_static: dict, serial_flag: bool) -> list[dict]:
    """Original single-process path: one encoder, loop the samples on ``devices[0]``.

    Behaviour matches the pre-parallel script except that a per-sample runtime
    error is isolated (logged + skipped) instead of aborting the whole run.
    """
    device = devices[0]
    if serial_flag and len(devices) >= 2:
        print(f"[compute_joint] --serial set: using a single device ({device}).")
    print(f"[compute_joint] Loading STPath FM from {weights_dir} on {device} …")
    encoder = JointEncoder(weights_dir=weights_dir, device=device)

    results: list[dict] = []
    for lib, h5ad_path in libs.items():
        try:
            st = compute_one_sample(
                lib=lib,
                h5ad_path=h5ad_path,
                encoder=encoder,
                device=device,
                cfg_static=cfg_static,
            )
        except Exception as e:  # noqa: BLE001 — isolate this sample, keep going
            st = {
                "lib": lib,
                "device": device,
                "status": "error",
                "error": repr(e),
                "traceback": traceback.format_exc(),
            }
        _log_status(st)
        results.append(st)
    return results


def main() -> int:
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args.override)

    data_cfg = cfg["data"]
    stpath_cfg = cfg.get("stpath", {}) or {}
    gigapath_cfg = cfg.get("gigapath", {}) or {}
    modality_overrides = data_cfg.get("modality_overrides") or {}
    organ_overrides = data_cfg.get("organ_overrides") or {}
    cache_root = Path(data_cfg["embeddings_cache_root"])
    weights_dir = Path(stpath_cfg.get("weights_dir", DEFAULT_STPATH_WEIGHTS_DIR))
    config_device = cfg.get("train", {}).get("device", DEFAULT_DEVICE)
    tech_type = stpath_cfg.get("tech_type", DEFAULT_TECH_TYPE)

    gp_batch_size = int(gigapath_cfg.get("batch_size", 32))
    gp_num_workers = int(gigapath_cfg.get("num_workers", 2))
    gp_precision = str(gigapath_cfg.get("precision", "fp32"))
    gp_fullres_overrides: dict[str, str] = dict(gigapath_cfg.get("fullres_images", {}) or {})

    devices = _resolve_devices(config_device, args.devices)

    h5ad_map = _discover_h5ad_map(cfg)
    if not h5ad_map:
        raise SystemExit(
            "No .h5ad files found under data.train_folder / data.test_folder."
        )
    unknown_organ_keys = sorted(k for k in organ_overrides if k not in h5ad_map)
    if unknown_organ_keys:
        raise SystemExit(
            f"data.organ_overrides names library_ids that don't exist under "
            f"data.train_folder / data.test_folder: {unknown_organ_keys} "
            f"(known: {sorted(h5ad_map)}). Fix the typo so the override actually applies."
        )
    if args.samples:
        unknown = [s for s in args.samples if s not in h5ad_map]
        if unknown:
            raise SystemExit(
                f"--samples not found under the configured folders: {unknown} "
                f"(known: {sorted(h5ad_map)})."
            )
        dropped = [s for s in args.samples if _joint_dropped_by_override(s, modality_overrides)]
        if dropped:
            raise SystemExit(
                f"--samples names {dropped} but data.modality_overrides drops the "
                f"'joint' modality for them, so their joint embedding must not be "
                "computed. Remove them from --samples or from data.modality_overrides."
            )
        libs = {s: h5ad_map[s] for s in args.samples}
    else:
        libs = {}
        for lib, path in h5ad_map.items():
            if _joint_dropped_by_override(lib, modality_overrides):
                print(
                    f"[compute_joint] {lib}: data.modality_overrides drops 'joint' "
                    "→ skipping (joint flow opted out for this sample)."
                )
                continue
            if h5ad_has_image(path, lib):
                libs[lib] = path
            else:
                print(
                    f"[compute_joint] {lib}: no image data → skipping "
                    "(no joint embedding for image-less samples)."
                )
        if not libs:
            print("[compute_joint] No image-bearing samples found; nothing to compute.")
            return 0

    use_parallel = _use_parallel(len(devices), len(libs), args.serial)

    # Picklable bundle handed to each worker (spawn pickles it): every leaf is a
    # plain str / int / dict — no Path, torch.device, or encoder crosses the
    # process boundary. Encoders are built inside each worker; embeddings are
    # written to disk in the worker and never returned over the queue.
    cfg_static = {
        "cache_root": str(cache_root),
        "tech_type": tech_type,
        "organ_overrides": dict(organ_overrides),
        "gp_batch_size": gp_batch_size,
        "gp_num_workers": gp_num_workers,
        "gp_precision": gp_precision,
        "gp_fullres_overrides": gp_fullres_overrides,
        "force": bool(args.force),
        # Suppress the Gigapath tile encoder's per-batch tqdm bar when fanning
        # out — N workers' bars would clobber one another on the same terminal.
        # The per-sample log lines (and gigapath's "Encoding N spots" line) still
        # mark progress; the sequential path keeps its bar.
        "show_progress": not use_parallel,
    }
    if use_parallel:
        print(
            f"[compute_joint] Parallel mode: {len(libs)} sample(s) across "
            f"{len(devices)} device(s) {devices} (one sample per GPU at a time)."
        )
        # The Gigapath DataLoader forks gp_num_workers CPU workers per sample, so
        # the host runs up to len(devices) * gp_num_workers cropping processes at
        # once — watch for CPU oversubscription on hosts with many GPUs / few cores.
        # The first run's Prov-Gigapath HF download is filelock-serialized across
        # workers, so concurrent first-time downloads are safe (no pre-warm needed).
        results = _run_parallel(devices, libs, weights_dir, cfg_static)
    else:
        results = _run_sequential(devices, libs, weights_dir, cfg_static, args.serial)

    n_computed = sum(r["status"] == "computed" for r in results)
    n_cached = sum(r["status"] == "cached" for r in results)
    n_error = sum(r["status"] == "error" for r in results)
    n_dev = len(devices) if use_parallel else 1
    print(
        f"[compute_joint] Done. computed={n_computed} cached={n_cached} "
        f"errored={n_error} across {n_dev} device(s)."
    )
    if n_error:
        print("[compute_joint] Failures (tracebacks):", file=sys.stderr)
        for r in results:
            if r["status"] == "error":
                print(f"--- {r['lib']} on {r['device']}: {r['error']}", file=sys.stderr)
                if r.get("traceback"):
                    print(r["traceback"], file=sys.stderr)
    return 1 if n_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
