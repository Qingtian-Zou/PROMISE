"""CLI entry point: evaluate a trained tri-omics FM checkpoint.

Usage:
    pyenv exec python scripts/run_eval.py --run-dir runs/triomics_v1
    pyenv exec python scripts/run_eval.py --run-dir runs/triomics_v1 --split test
    pyenv exec python scripts/run_eval.py --run-dir runs/triomics_v1 --dump-embeddings
    pyenv exec python scripts/run_eval.py --run-dir runs/triomics_v1 \
        --override 'data.test_folder=data/h5ad/test'

Splits: ``train`` / ``val`` partition the samples under ``data.train_folder``
via ``data.val_frac`` (same masks used during training); ``test`` consumes every
spot of every sample under ``data.test_folder`` (whole-sample holdout).

Defaults are taken from the run directory: --config -> <run-dir>/config.yaml,
--ckpt -> <run-dir>/ckpt_best.pt. --out-dir defaults to <run-dir>/eval/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from triomics.eval import (  # noqa: E402
    build_evaluator_from_config,
    format_summary_lines,
    write_outputs,
)
from triomics.train import apply_overrides, load_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained tri-omics FM checkpoint.")
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Run directory: defaults --config to <run-dir>/config.yaml, "
             "--ckpt to <run-dir>/ckpt_best.pt, --out-dir to <run-dir>/eval/.",
    )
    parser.add_argument("--config", type=Path, default=None,
                        help="Override config path (default: <run-dir>/config.yaml).")
    parser.add_argument("--ckpt", type=Path, default=None,
                        help="Override checkpoint path (default: <run-dir>/ckpt_best.pt).")
    parser.add_argument("--override", action="append", default=[],
                        help="key.path=value (yaml-parsed). Can be repeated.")
    parser.add_argument("--split", choices=("val", "train", "test"), default="test",
                        help="Which split to evaluate on (default: test). "
                             "'train'/'val' are partitions of data.train_folder; "
                             "'test' uses every spot under data.test_folder.")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output directory (default: <run-dir>/eval/).")
    parser.add_argument("--dump-embeddings", action="store_true",
                        help="Write per-spot z/zhat to <out-dir>/embeddings.h5ad.")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override train.batch_size for the eval loader.")
    args = parser.parse_args()

    run_dir: Path = args.run_dir
    config_path: Path = args.config if args.config is not None else run_dir / "config.yaml"
    ckpt_path: Path = args.ckpt if args.ckpt is not None else run_dir / "ckpt_best.pt"
    out_dir: Path = args.out_dir if args.out_dir is not None else run_dir / "eval"

    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

    cfg = load_config(config_path)
    cfg = apply_overrides(cfg, args.override)

    evaluator = build_evaluator_from_config(
        cfg,
        ckpt_path=ckpt_path,
        out_dir=out_dir,
        split=args.split,
        dump_embeddings=args.dump_embeddings,
        batch_size=args.batch_size,
    )
    result = evaluator.run()
    write_outputs(result, out_dir)

    for line in format_summary_lines(result):
        print(line)
    print(f"[done] wrote {out_dir / 'summary.json'}")
    if args.dump_embeddings:
        print(f"[done] wrote {out_dir / 'embeddings.h5ad'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
