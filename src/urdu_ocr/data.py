"""Data loading, page-grouped splits, line preprocessing and augmentation.

Dataset: Urdu Poetry OCR (Ijaz et al., 2024, Mendeley Data, CC BY 4.0).
Each sample is one segmented handwritten line from scanned poetry books by
Mirza Ghalib and Allama Iqbal, with a Unicode transcription.

Images are mirrored horizontally before training. Urdu is written right-to-left,
so the unmirrored scan order is opposite to the logical order of the target
text; CTC needs both orders to be monotonic in the same direction.
"""

from __future__ import annotations

import json
import math
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from torch.utils.data import Dataset

IMG_HEIGHT = 64
IMG_WIDTH = 768
BLANK = 0

NAME_RE = re.compile(r"^(?P<book>.+)_page_(?P<page>\d+)_line_(?P<line>\d+)\.png$")
MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: object) -> str:
    """Collapse runs of whitespace and strip the ends."""
    return MULTI_SPACE_RE.sub(" ", str(text)).strip()


def load_metadata(csv_path: str | Path) -> pd.DataFrame:
    """Read the annotations CSV and add book/page/poet columns.

    Exact duplicate rows are removed. If one image file has two different
    transcriptions (a label conflict), all rows for that image are removed
    because the correct transcription cannot be chosen reliably.
    """
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df = df.rename(columns={"File name": "file", "text": "text"})
    df["text"] = df["text"].astype(str).map(normalize_text)
    df = df.drop_duplicates(subset=["file", "text"]).copy()
    conflict_files = sorted(df.loc[df["file"].duplicated(keep=False), "file"].unique().tolist())
    df = df.loc[~df["file"].isin(conflict_files)].copy()
    df.attrs["conflicting_files"] = conflict_files
    parsed = df["file"].str.extract(NAME_RE)
    df["book"] = parsed["book"]
    df["page"] = parsed["page"].astype(int)
    df["line"] = parsed["line"].astype(int)
    df["poet"] = df["book"].str.split("_").str[0]
    df["page_id"] = df["book"] + "_page_" + df["page"].astype(str)
    return df[["file", "text", "book", "page", "line", "poet", "page_id"]]


def make_splits(
    df: pd.DataFrame,
    seed: int = 42,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
) -> pd.DataFrame:
    """Split by whole pages, stratified by poet.

    Lines from one page always stay in one split. This prevents the same
    scanned page from appearing in both training and evaluation.
    """
    rng = random.Random(seed)
    out = df.copy()
    out["split"] = ""
    for poet, sub in out.groupby("poet"):
        pages = list(sub["page_id"].unique())
        pages.sort()
        rng.shuffle(pages)
        n = len(pages)
        n_test = max(1, int(round(n * test_frac)))
        n_val = max(1, int(round(n * val_frac)))
        if n_val + n_test >= n:
            raise ValueError(f"Not enough pages for poet {poet!r}: {n}")
        test_pages = set(pages[:n_test])
        val_pages = set(pages[n_test : n_test + n_val])
        mask = out.index.isin(sub.index)
        out.loc[mask & out["page_id"].isin(test_pages), "split"] = "test"
        out.loc[mask & out["page_id"].isin(val_pages), "split"] = "val"
        out.loc[mask & (out["split"] == ""), "split"] = "train"
    return out


def split_summary(df: pd.DataFrame) -> dict:
    """Counts of lines, pages and poets per split."""
    summary = {}
    for split in ("train", "val", "test"):
        sub = df[df["split"] == split]
        summary[split] = {
            "lines": int(len(sub)),
            "pages": int(sub["page_id"].nunique()),
            "poets": {k: int(v) for k, v in sub["poet"].value_counts().items()},
        }
    return summary


def build_alphabet(texts) -> list[str]:
    """Character vocabulary with index 0 reserved for the CTC blank."""
    chars = sorted(set("".join(str(t) for t in texts)))
    return ["<blank>"] + chars


def save_alphabet(path: str | Path, alphabet: list[str]) -> None:
    Path(path).write_text(json.dumps(list(alphabet), ensure_ascii=False, indent=1), encoding="utf-8")


def load_alphabet(path: str | Path) -> list[str]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def encode_text(text: str, char_to_idx: dict[str, int]) -> list[int]:
    missing = [ch for ch in text if ch not in char_to_idx]
    if missing:
        raise KeyError(f"Characters not in alphabet: {sorted(set(missing))}")
    return [char_to_idx[ch] for ch in text]


def fit_to_tensor(im: Image.Image, height: int = IMG_HEIGHT, width: int = IMG_WIDTH) -> torch.Tensor:
    """Resize a grayscale line to a fixed box, keeping aspect ratio.

    Very wide lines are fitted to the box width and padded vertically.
    Ink is mapped to +1 and white paper to -1.
    """
    w, h = im.size
    new_w = max(1, int(round(w * height / float(h))))
    new_h = height
    if new_w > width:
        new_w = width
        new_h = max(1, int(round(h * width / float(w))))
    im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (width, height), 255)
    left = (width - new_w) // 2
    top = (height - new_h) // 2
    canvas.paste(im, (left, top))
    arr = np.asarray(canvas, dtype=np.float32)
    ink = (255.0 - arr) / 255.0
    ink = (ink - 0.5) / 0.5
    return torch.from_numpy(ink).unsqueeze(0)


def augment_image(im: Image.Image, rng: random.Random) -> Image.Image:
    """Mild, label-preserving augmentation for old scanned poetry lines."""
    w, h = im.size
    angle = math.radians(rng.uniform(-2.5, 2.5))
    shear = math.tan(math.radians(rng.uniform(-4.0, 4.0)))
    scale = rng.uniform(0.92, 1.06)
    rot = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    sh = np.array([[1.0, shear], [0.0, 1.0]])
    mat = (rot @ sh) / scale
    centre = np.array([w / 2.0, h / 2.0])
    shift = np.array([rng.uniform(-0.02, 0.02) * w, rng.uniform(-0.03, 0.03) * h])
    offset = centre - mat @ centre + shift
    coeffs = (mat[0, 0], mat[0, 1], offset[0], mat[1, 0], mat[1, 1], offset[1])
    im = im.transform(
        (w, h),
        Image.Transform.AFFINE,
        coeffs,
        resample=Image.Resampling.BILINEAR,
        fillcolor=255,
    )
    # Pen thickness: dark ink grows with MinFilter and shrinks with MaxFilter.
    if rng.random() < 0.35:
        im = im.filter(ImageFilter.MinFilter(3) if rng.random() < 0.5 else ImageFilter.MaxFilter(3))
    if rng.random() < 0.6:
        im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.85, 1.15))
        im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.80, 1.25))
    # Scanner noise.
    if rng.random() < 0.25:
        noise_rng = np.random.default_rng(rng.randrange(1 << 30))
        arr = np.asarray(im, dtype=np.float32) + noise_rng.normal(0.0, 6.0, size=(h, w))
        im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    return im


class PoetryDataset(Dataset):
    """One handwritten poetry line per item."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_root: str | Path,
        char_to_idx: dict[str, int],
        augment: bool = False,
        height: int = IMG_HEIGHT,
        width: int = IMG_WIDTH,
        seed: int = 0,
    ):
        self.df = df.reset_index(drop=True)
        self.image_root = Path(image_root)
        self.char_to_idx = char_to_idx
        self.augment = augment
        self.height = height
        self.width = width
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        with Image.open(self.image_root / row["file"]) as im:
            im = im.convert("L")
        im = ImageOps.autocontrast(im, cutoff=1)
        # Urdu is written right-to-left. Mirroring the scanned line makes the
        # reading order run left-to-right, matching the order of image columns
        # and CTC's monotonic time alignment.
        im = ImageOps.mirror(im)
        if self.augment:
            im = augment_image(im, self.rng)
        tensor = fit_to_tensor(im, self.height, self.width)
        label = encode_text(row["text"], self.char_to_idx)
        return {
            "image": tensor,
            "label": label,
            "file": row["file"],
            "text": row["text"],
            "poet": row["poet"],
            "book": row["book"],
            "page_id": row["page_id"],
        }


def collate_batch(batch: list[dict]) -> dict:
    """Stack images and flatten CTC targets."""
    targets = [i for b in batch for i in b["label"]]
    return {
        "images": torch.stack([b["image"] for b in batch]),
        "targets": torch.tensor(targets, dtype=torch.long),
        "target_lengths": torch.tensor([len(b["label"]) for b in batch], dtype=torch.long),
        "files": [b["file"] for b in batch],
        "texts": [b["text"] for b in batch],
        "poets": [b["poet"] for b in batch],
        "books": [b["book"] for b in batch],
        "page_ids": [b["page_id"] for b in batch],
    }
