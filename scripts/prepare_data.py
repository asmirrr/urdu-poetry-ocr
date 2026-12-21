#!/usr/bin/env python3
"""Verify raw dataset files, extract images and build page-grouped splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import pandas as pd

from urdu_ocr.data import load_metadata, make_splits, split_summary

EXPECTED_HASHES = {
    "annotations_13july24.csv": "68df32e9f993ab9a28853ce240a28bc1c9648a562d1ed8ee686e82565474897b",
    "Urdu_poetry_ocr_dataset-13july24.zip": "c4b1af717310828590e18726af0e498217878de293e7b9ed82df429ac551f203",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--processed-dir", default="data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--test-frac", type=float, default=0.1)
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    csv_path = raw_dir / "annotations_13july24.csv"
    zip_path = raw_dir / "Urdu_poetry_ocr_dataset-13july24.zip"
    for path in (csv_path, zip_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run scripts/download_data.py first.")
        actual = sha256(path)
        if actual != EXPECTED_HASHES[path.name]:
            raise ValueError(f"Checksum mismatch for {path}: {actual}")
        print(f"[ok] {path.name} checksum verified")

    image_root = raw_dir / "poetry" / "Urdu_poetry_ocr_dataset"
    if not (image_root / "annotations.csv").exists():
        print("Extracting line images ...")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(raw_dir / "poetry")

    df = load_metadata(csv_path)
    missing = [f for f in df["file"] if not (image_root / f).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images listed in the CSV are missing, e.g. {missing[:3]}")
    print(f"[ok] {len(df)} annotations with matching images in {image_root}")

    splits = make_splits(df, seed=args.seed, val_frac=args.val_frac, test_frac=args.test_frac)
    splits_path = processed_dir / "splits.csv"
    splits.to_csv(splits_path, index=False, encoding="utf-8")
    stats = {
        "seed": args.seed,
        "val_frac": args.val_frac,
        "test_frac": args.test_frac,
        "group": "book + page (whole pages never cross splits)",
        "conflicting_annotations_removed": list(df.attrs.get("conflicting_files", [])),
        "splits": split_summary(splits),
    }
    (processed_dir / "split_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Saved {splits_path}")


if __name__ == "__main__":
    main()
