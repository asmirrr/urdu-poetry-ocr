#!/usr/bin/env python3
"""Compute dataset statistics and save EDA figures to results/."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from urdu_ocr.eda import run_eda


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-csv", default="data/splits.csv")
    parser.add_argument("--image-root", default="data/raw/poetry/Urdu_poetry_ocr_dataset")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    df = pd.read_csv(args.splits_csv, encoding="utf-8")
    stats = run_eda(df, args.image_root, args.out_dir)
    print(json.dumps({k: v for k, v in stats.items() if k != "vocabulary"}, indent=2))


if __name__ == "__main__":
    main()
