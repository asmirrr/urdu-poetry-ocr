#!/usr/bin/env python3
"""Train a CRNN-CTC model on the Urdu Poetry OCR dataset."""

from __future__ import annotations

import argparse

from urdu_ocr.train import main


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--splits-csv", default="data/splits.csv")
    p.add_argument("--image-root", default="data/raw/poetry/Urdu_poetry_ocr_dataset")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=160)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--channels", type=int, nargs=4, default=[32, 64, 128, 192])
    p.add_argument("--height", type=int, default=64)
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit-train", type=int, default=0, help="Debug: use only N training lines")
    p.add_argument("--limit-val", type=int, default=0, help="Debug: use only N validation lines")
    p.add_argument("--resume-from", default=None, help="Checkpoint (.pt) to resume from")
    p.add_argument("--lr-on-resume", type=float, default=None, help="Learning rate for a resumed run")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
