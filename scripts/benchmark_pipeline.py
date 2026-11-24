"""End-to-end benchmark harness for the tri-omics pipeline (offline, synthetic).

Synthesizes a self-contained dataset (``scripts/_synth_data.py``) and times every
stage of the pipeline as a subprocess — capturing wall-clock, peak process-tree
RSS, and (when CUDA is present) peak GPU utilization + memory — so a baseline run
and a post-change run can be diffed stage by stage:

    compute_joint_embeddings → compute_preproc_stats → run_train → run_eval → run_infer

This is the measuring stick for the efficiency tiers in plans/. Capture a baseline
first, apply a change, re-run, and compare the per-stage JSON.

Embedding-stage modes (``--embeddings``):
  * ``synthetic`` — write the joint cache directly; never needs Gigapath/STPath
    weights or network. The embeddings stage is reported as "skipped".
  * ``real``      — run ``compute_joint_embeddings.py`` against synthetic H&E
    images (requires local STPath weights + Gigapath weights).
  * ``auto``      — ``real`` iff both weight sources resolve locally, else
    ``synthetic`` (logged).

Usage:
    pyenv exec python scripts/benchmark_pipeline.py
    pyenv exec python scripts/benchmark_pipeline.py --n-spots 5000 --n-genes 18000 --epochs 3
    pyenv exec python scripts/benchmark_pipeline.py --embeddings real --keep-temp
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import _synth_data  # noqa: E402


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _gigapath_weights_cached() -> bool:
    """True iff Prov-Gigapath weights resolve in the local HF cache (no download)."""
    try:
        from huggingface_hub import try_to_load_from_cache

        hit = try_to_load_from_cache("prov-gigapath/prov-gigapath", "pytorch_model.bin")
        return isinstance(hit, str) and Path(hit).exists()
    except Exception:
        return False


def _resolve_embeddings_mode(requested: str) -> str:
    if requested != "auto":
        return requested
    from triomics.data.joint_encoder import DEFAULT_STPATH_WEIGHTS_DIR

    stpath_ok = (Path(DEFAULT_STPATH_WEIGHTS_DIR) / "stfm.pth").exists()
    if stpath_ok and _gigapath_weights_cached():
        print("[bench] auto → real (STPath + Gigapath weights found locally)")
        return "real"
    print("[bench] auto → synthetic (gated weights not found locally)")
    return "synthetic"


class _ResourceMonitor:
    """Background sampler of process-tree RSS and GPU util/mem during a stage."""

    def __init__(self, pid: int, sample_gpu: bool, interval: float = 0.1) -> None:
        self.pid = pid
        self.sample_gpu = sample_gpu
        self.interval = interval
        self.peak_rss_mb = 0.0
        self.gpu_util_max = 0.0
        self.gpu_mem_max_mb = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        try:
            import psutil  # noqa: F401

            self._have_psutil = True
        except Exception:
            self._have_psutil = False

    def __enter__(self) -> "_ResourceMonitor":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)

    def _sample_rss(self) -> None:
        if not self._have_psutil:
            return
        import psutil

        try:
            proc = psutil.Process(self.pid)
            procs = [proc] + proc.children(recursive=True)
            rss = sum(p.memory_info().rss for p in procs if p.is_running())
            self.peak_rss_mb = max(self.peak_rss_mb, rss / 1e6)
        except Exception:
            pass

    def _sample_gpu(self) -> None:
        if not self.sample_gpu:
            return
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"],
                text=True, stderr=subprocess.DEVNULL, timeout=2.0,
            )
            for line in out.strip().splitlines():
                util, mem = (x.strip() for x in line.split(","))
                self.gpu_util_max = max(self.gpu_util_max, float(util))
                self.gpu_mem_max_mb = max(self.gpu_mem_max_mb, float(mem))
        except Exception:
            self.sample_gpu = False  # nvidia-smi unavailable; stop trying

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample_rss()
            self._sample_gpu()
            self._stop.wait(self.interval)


def run_stage(name: str, cmd: list[str], *, sample_gpu: bool, log_dir: Path) -> dict:
    """Run one pipeline stage as a subprocess, timing + monitoring resources."""
    print(f"\n[bench] === {name} ===\n[bench] $ {' '.join(cmd)}")
    log_path = log_dir / f"{name}.log"
    t0 = time.time()
    with open(log_path, "w") as logf:
        proc = subprocess.Popen(
            cmd, cwd=str(_REPO_ROOT), stdout=logf,
            stderr=subprocess.STDOUT,
        )
        with _ResourceMonitor(proc.pid, sample_gpu) as mon:
            ret = proc.wait()
    seconds = time.time() - t0
    status = "ok" if ret == 0 else "FAILED"
    result = {
        "stage": name,
        "status": status,
        "returncode": ret,
        "seconds": round(seconds, 3),
        "peak_rss_mb": round(mon.peak_rss_mb, 1),
        "gpu_util_max": round(mon.gpu_util_max, 1),
        "gpu_mem_max_mb": round(mon.gpu_mem_max_mb, 1),
        "log": str(log_path),
    }
    flag = "" if ret == 0 else "  <-- see log"
    print(f"[bench] {name}: {status} in {seconds:.2f}s  "
          f"rss={result['peak_rss_mb']}MB  gpu_util={result['gpu_util_max']}%  "
          f"gpu_mem={result['gpu_mem_max_mb']}MB{flag}")
    if ret != 0:
        print(f"[bench] stage failed; tail of {log_path}:")
        tail = "\n".join(log_path.read_text().splitlines()[-25:])
        print(tail)
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-samples", type=int, default=1000, help="Number of train samples.")
    p.add_argument("--n-spots", type=int, default=20000, help="Spots per sample.")
    p.add_argument("--n-genes", type=int, default=100000, help="Genes in the synthetic panel.")
    p.add_argument("--n-proteins", type=int, default=200, help="Antibodies in the panel.")
    p.add_argument("--rna-density", type=float, default=0.1, help="Sparsity of RNA counts.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--embeddings", choices=("auto", "real", "synthetic"), default="auto")
    p.add_argument("--epochs", type=int, default=3, help="Training epochs (kept small).")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--config", type=Path, default=_REPO_ROOT / "configs" / "triomics_v1.yaml",
                   help="Base config to derive the temp config from.")
    p.add_argument("--root", type=Path, default=None,
                   help="Where to synthesize data (default: a temp dir).")
    p.add_argument("--out", type=Path, default=None,
                   help="Results JSON path (default: <root>/benchmark_results.json).")
    p.add_argument("--keep-temp", action="store_true",
                   help="Keep the synthesized data dir after the run.")
    p.add_argument("--label", type=str, default="baseline",
                   help="Tag stored in the results for diffing runs.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if _cuda_available() else "cpu"
    sample_gpu = device == "cuda"
    embeddings_mode = _resolve_embeddings_mode(args.embeddings)

    root = Path(args.root).resolve() if args.root else Path(tempfile.mkdtemp(prefix="triomics_bench_"))
    print(f"[bench] synthesizing data under {root} (device={device}, embeddings={embeddings_mode})")

    try:
        manifest = _synth_data.synthesize(
            root,
            n_samples=args.n_samples,
            n_spots=args.n_spots,
            n_genes=args.n_genes,
            n_proteins=args.n_proteins,
            rna_density=args.rna_density,
            seed=args.seed,
            embeddings_mode=embeddings_mode,
            base_config_path=args.config,
            epochs=args.epochs,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
        )
        config_path = manifest["config_path"]
        out_dir = root / "runs" / "bench"
        test_lib = manifest["test_library_id"]
        test_h5ad = root / "h5ad" / "test" / f"{test_lib}.h5ad"
        test_cache = root / "embeddings" / test_lib / "joint.npz"
        infer_out = root / "infer" / "out.h5ad"
        log_dir = root / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        py = sys.executable

        stages: list[dict] = []

        if embeddings_mode == "real":
            stages.append(run_stage(
                "compute_joint_embeddings",
                [py, "scripts/compute_joint_embeddings.py", "--config", config_path],
                sample_gpu=sample_gpu, log_dir=log_dir,
            ))
        else:
            stages.append({"stage": "compute_joint_embeddings", "status": "skipped",
                           "reason": "synthetic cache written directly"})
            print("[bench] compute_joint_embeddings: skipped (synthetic cache)")

        stages.append(run_stage(
            "compute_preproc_stats",
            [py, "scripts/compute_preproc_stats.py", "--config", config_path],
            sample_gpu=sample_gpu, log_dir=log_dir,
        ))
        stages.append(run_stage(
            "run_train",
            [py, "scripts/run_train.py", "--config", config_path],
            sample_gpu=sample_gpu, log_dir=log_dir,
        ))
        stages.append(run_stage(
            "run_eval",
            [py, "scripts/run_eval.py", "--run-dir", str(out_dir), "--split", "test"],
            sample_gpu=sample_gpu, log_dir=log_dir,
        ))
        stages.append(run_stage(
            "run_infer",
            [py, "scripts/run_infer.py",
             "--model-dir", str(out_dir),
             "--input-h5ad", str(test_h5ad),
             "--output-h5ad", str(infer_out),
             "--joint-cache", str(test_cache),
             "--device", device],
            sample_gpu=sample_gpu, log_dir=log_dir,
        ))

        report = {
            "label": args.label,
            "device": device,
            "embeddings_mode": embeddings_mode,
            "params": {
                "n_samples": args.n_samples, "n_spots": args.n_spots,
                "n_genes": args.n_genes, "n_proteins": args.n_proteins,
                "rna_density": args.rna_density, "epochs": args.epochs,
                "batch_size": args.batch_size, "num_workers": args.num_workers,
            },
            "manifest": manifest,
            "stages": stages,
        }
        out_path = Path(args.out) if args.out else root / "benchmark_results.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))

        _print_summary(report, out_path)
        failed = [s for s in stages if s.get("status") == "FAILED"]
        return 1 if failed else 0
    finally:
        if not args.keep_temp and args.root is None:
            shutil.rmtree(root, ignore_errors=True)
            print(f"[bench] removed temp dir {root} (use --keep-temp to retain)")


def _print_summary(report: dict, out_path: Path) -> None:
    print("\n[bench] ===== SUMMARY =====")
    print(f"label={report['label']}  device={report['device']}  "
          f"embeddings={report['embeddings_mode']}")
    hdr = f"{'stage':<26}{'status':<9}{'sec':>9}{'rss_MB':>10}{'gpu%':>7}{'gpu_MB':>9}"
    print(hdr)
    print("-" * len(hdr))
    for s in report["stages"]:
        print(f"{s['stage']:<26}{s.get('status',''):<9}"
              f"{s.get('seconds',''):>9}{s.get('peak_rss_mb',''):>10}"
              f"{s.get('gpu_util_max',''):>7}{s.get('gpu_mem_max_mb',''):>9}")
    print(f"\n[bench] results → {out_path}")


if __name__ == "__main__":
    raise SystemExit(main())
