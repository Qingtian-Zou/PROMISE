"""CLI entry point: train the tri-omics FM from a YAML config.

Usage (single GPU / CPU):
    pyenv exec python scripts/run_train.py --config configs/triomics_v1.yaml
    pyenv exec python scripts/run_train.py --config configs/triomics_v1.yaml \
        --override train.epochs=5 'data.train_folder=data/h5ad/train'

Usage (multi-GPU, one process per GPU via torchrun):
    pyenv exec torchrun --standalone --nproc_per_node=<N_GPUS> \
        scripts/run_train.py --config configs/triomics_v1.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the project root importable when running this script directly.
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from triomics.distributed import cleanup_distributed  # noqa: E402
from triomics.train import apply_overrides, build_trainer_from_config, load_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the tri-omics FM (Phase 4 / Phase 5).")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="key.path=value (yaml-parsed). Can be repeated.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="If set, overrides train.epochs (convenience shortcut).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg = apply_overrides(cfg, args.override)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs

    trainer = build_trainer_from_config(cfg)
    try:
        summary = trainer.fit(int(cfg["train"]["epochs"]))
        if trainer.is_main:
            print(f"[done] best_val_total={summary['best_val']:.4f}")
    finally:
        # Tear down the process group on every rank (no-op single-process).
        cleanup_distributed()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
