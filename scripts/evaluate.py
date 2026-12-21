#!/usr/bin/env python3
"""Evaluate a trained checkpoint and write metrics, predictions and figures."""

from __future__ import annotations

import argparse

from urdu_ocr.evaluate import main


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--run-name", default=None)
    p.add_argument("--splits-csv", default="data/splits.csv")
    p.add_argument("--image-root", default="data/raw/poetry/Urdu_poetry_ocr_dataset")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--out-dir", default="results")
    p.add_argument("--batch-size", type=int, default=32)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
