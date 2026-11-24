#!/usr/bin/env python
# coding: utf-8

import argparse
import subprocess
import sys
from pathlib import Path


def process_datasets(
    base_dirs: list[Path],
    script_path: Path = Path("tools/features_to_ensembl.py"),
) -> None:
    # 1. Validate the conversion script exists
    if not script_path.exists():
        print(f"Error: Cannot find conversion script at '{script_path}'.")
        print("Please ensure you specify the correct path or working directory.")
        return

    print(f"Using conversion tool: {script_path.resolve()}\n")

    # 2. Iterate through provided base directories
    for base in base_dirs:
        if not base.exists():
            print(f"Skipping missing root path: {base.resolve()}")
            continue

        print(f"Scanning directory: {base.resolve()}")
        print("-" * 50)

        # Auto-detect subfolders inside the current base folder
        subfolders = [x for x in base.iterdir() if x.is_dir()]
        if not subfolders:
            print(f"No subfolders found inside {base.name}.\n")
            continue

        for folder in subfolders:
            # Construct standard 10x Genomics path
            target_dir = folder / "filtered_feature_bc_matrix"
            input_file = target_dir / "features.tsv.gz"

            if input_file.exists():
                print(f"Processing dataset [{folder.name}]...")

                # Use sys.executable to preserve the active Python environment
                cmd = [sys.executable, str(script_path), str(target_dir)]

                try:
                    subprocess.run(cmd, check=True)
                except subprocess.CalledProcessError as e:
                    print(f"Error while processing {folder.name}: {e}\n")
            else:
                pass


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch process 10x feature matrices to Ensembl format across base directories."
    )
    parser.add_argument(
        "--base_paths",
        "-b",
        nargs="+",
        type=Path,
        default=[Path("data/human_train"),
            Path("data/human_test"),
            Path("data/human_pred")],
        help="One or more base directories to scan (e.g. data/human_train data/human_test).",
    )
    parser.add_argument(
        "--script_path",
        "-s",
        type=Path,
        default=Path("tools/features_to_ensembl.py"),
        help="Path to the features_to_ensembl.py conversion script.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_datasets(base_dirs=args.base_paths, script_path=args.script_path)