#!/usr/bin/env python3
"""Download the Urdu Poetry OCR dataset (Mendeley Data, CC BY 4.0).

Source: Ijaz et al. (2024), "Urdu Poetry OCR", Mendeley Data, V1,
DOI: 10.17632/5mxjh6h5db.1

Mendeley may show a browser check for direct file downloads. If the automatic
download is blocked, the script prints the two files to fetch manually.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

DATASET_ID = "5mxjh6h5db"
DATASET_PAGE = f"https://data.mendeley.com/datasets/{DATASET_ID}/1"
FILES_API = (
    f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}/files"
    "?folder_id=root&version=1&$start=0&$limit=1000"
)
EXPECTED = {
    "annotations_13july24.csv": "68df32e9f993ab9a28853ce240a28bc1c9648a562d1ed8ee686e82565474897b",
    "Urdu_poetry_ocr_dataset-13july24.zip": "c4b1af717310828590e18726af0e498217878de293e7b9ed82df429ac551f203",
}
UA = "Mozilla/5.0 (X11; Linux x86_64) urdu-poetry-ocr data fetcher"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, timeout: int = 120) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


def is_verified(path: Path) -> bool:
    return path.exists() and sha256(path) == EXPECTED[path.name]


def print_manual_help() -> None:
    print("\nAutomatic download did not finish.", file=sys.stderr)
    print(f"1. Open {DATASET_PAGE} in a browser.", file=sys.stderr)
    print("2. Download these two files into data/raw/:", file=sys.stderr)
    for name in EXPECTED:
        print(f"   - {name}", file=sys.stderr)
    print("3. Re-run this script to verify the SHA-256 checksums.", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data/raw", help="Destination folder for raw files")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if all(is_verified(out_dir / name) for name in EXPECTED):
        print(f"All dataset files are already present and verified in {out_dir}")
        return 0

    try:
        req = urllib.request.Request(FILES_API, headers={"User-Agent": UA, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            entries = json.loads(resp.read().decode("utf-8"))
        by_name = {e["filename"]: e["content_details"]["download_url"] for e in entries}
    except Exception as exc:  # noqa: BLE001
        print(f"Could not query the Mendeley file list: {exc}", file=sys.stderr)
        by_name = {}

    failed = False
    for name, expected_hash in EXPECTED.items():
        dest = out_dir / name
        if is_verified(dest):
            print(f"[ok] {name} already verified")
            continue
        url = by_name.get(name)
        if not url:
            failed = True
            break
        try:
            print(f"Downloading {name} ...", flush=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            fetch(url, tmp)
            head = tmp.read_bytes()[:64].lstrip().lower()
            if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
                tmp.unlink(missing_ok=True)
                raise RuntimeError("Mendeley returned an HTML browser check instead of the file")
            actual = sha256(tmp)
            if actual != expected_hash:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"Checksum mismatch for {name}: {actual} != {expected_hash}")
            tmp.replace(dest)
            print(f"[ok] {name} verified ({dest.stat().st_size / 1e6:.1f} MB)")
        except Exception as exc:  # noqa: BLE001
            print(f"Download failed for {name}: {exc}", file=sys.stderr)
            failed = True

    if failed:
        print_manual_help()
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
