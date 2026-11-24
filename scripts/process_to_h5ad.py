#!/usr/bin/env python3
"""Stage and convert raw 10x Visium/Xenium samples into .h5ad files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure repository root is on sys.path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from convert_to_h5ad import convert_sample, discover_samples, sanitize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert raw spatial samples into staged .h5ad files."
    )
    # Manual directory specification
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Direct path to raw samples directory (e.g. data/human_predict).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Direct path to output .h5ad destination directory (defaults to --input-dir if not specified).",
    )

    # Legacy / Preset split support
    parser.add_argument(
        "--raw-data-root",
        type=Path,
        default=Path("data"),
        help="Root directory containing raw sample folders (default: data).",
    )
    parser.add_argument(
        "--train-folder",
        type=Path,
        default=None,
        help="Target folder for train h5ad files (default: <raw-data-root>/human_train).",
    )
    parser.add_argument(
        "--test-folder",
        type=Path,
        default=None,
        help="Target folder for test h5ad files (default: <raw-data-root>/human_test).",
    )
    parser.add_argument(
        "--split",
        choices=["train", "test", "both"],
        default=None,
        help="Preset split to convert (train, test, or both).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing staged .h5ad files.",
    )
    return parser.parse_args()


def already_placed(library_id: str, search_folders: list[Path]) -> Path | None:
    """Check if the sanitized library already exists as an .h5ad in destination folders."""
    for folder in search_folders:
        candidate = folder / f"{library_id}.h5ad"
        if candidate.exists():
            return candidate
    return None


def process_split(
    raw_subfolder: Path,
    out_dir: Path,
    dest_folders: list[Path],
    force: bool = False,
) -> None:
    if not raw_subfolder.exists():
        print(f"[warning] Folder does not exist: {raw_subfolder}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_samples = discover_samples(raw_subfolder)
    print(f"Discovered {len(raw_samples)} raw sample(s) under {raw_subfolder}")

    for sample_dir in raw_samples:
        library_id = sanitize(sample_dir.name)
        staged_file = out_dir / f"{library_id}.h5ad"

        if not force:
            placed = already_placed(library_id, dest_folders)
            if placed is not None:
                print(f"[skip] {sample_dir.name}: already placed at {placed}")
                continue

        if staged_file.exists() and not force:
            print(f"[skip] {sample_dir.name}: {staged_file} already exists")
            continue

        print(f"[converting] {sample_dir.name} -> {staged_file}")
        convert_sample(sample_dir, out_dir)


def main() -> int:
    args = parse_args()

    # Manual mode: user supplied --input-dir directly
    if args.input_dir is not None:
        in_dir = args.input_dir
        out_dir = args.output_dir or in_dir
        print(f"\n--- Processing Custom Folder: {in_dir} -> {out_dir} ---")
        process_split(
            raw_subfolder=in_dir,
            out_dir=out_dir,
            dest_folders=[out_dir],
            force=args.force,
        )
        print("\nDone.")
        return 0

    # Default / Split mode
    split = args.split or "both"
    raw_root: Path = args.raw_data_root
    train_folder = args.train_folder or (raw_root / "human_train")
    test_folder = args.test_folder or (raw_root / "human_test")
    dest_folders = [f for f in (train_folder, test_folder) if f is not None]

    if split in ("train", "both"):
        print("\n--- Processing Train Samples ---")
        process_split(
            raw_subfolder=raw_root / "human_train",
            out_dir=train_folder,
            dest_folders=dest_folders,
            force=args.force,
        )

    if split in ("test", "both"):
        print("\n--- Processing Test Samples ---")
        process_split(
            raw_subfolder=raw_root / "human_test",
            out_dir=test_folder,
            dest_folders=dest_folders,
            force=args.force,
        )

    print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())