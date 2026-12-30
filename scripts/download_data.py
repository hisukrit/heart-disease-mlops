#!/usr/bin/env python3
"""Download and clean the UCI Cleveland heart disease dataset."""

import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root))
    from src.data_processing import build_clean_dataset, processed_data_path, raw_data_path

    df = build_clean_dataset(root=root, download=True)
    print(f"Raw file: {raw_data_path(root)}")
    print(f"Cleaned file: {processed_data_path(root)} ({len(df)} rows)")


if __name__ == "__main__":
    main()
