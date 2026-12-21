"""Dataset statistics and exploratory figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def image_size_table(df: pd.DataFrame, image_root: str | Path) -> pd.DataFrame:
    rows = []
    for f in df["file"]:
        with Image.open(Path(image_root) / f) as im:
            w, h = im.size
        rows.append({"file": f, "width": w, "height": h})
    return pd.DataFrame(rows)


def compute_stats(df: pd.DataFrame, image_root: str | Path) -> tuple[dict, pd.DataFrame]:
    sizes = image_size_table(df, image_root)
    df = df.merge(sizes, on="file", how="left")
    chars = sorted(set("".join(df["text"].tolist())))
    stats = {
        "lines": int(len(df)),
        "pages": int(df["page_id"].nunique()),
        "books": int(df["book"].nunique()),
        "poets": {k: int(v) for k, v in df["poet"].value_counts().items()},
        "lines_per_poet": {
            poet: {
                "lines": int(len(sub)),
                "pages": int(sub["page_id"].nunique()),
                "books": int(sub["book"].nunique()),
            }
            for poet, sub in df.groupby("poet")
        },
        "lines_per_page": {
            "mean": float(df.groupby("page_id").size().mean()),
            "median": float(df.groupby("page_id").size().median()),
            "max": int(df.groupby("page_id").size().max()),
        },
        "text_chars": {
            "min": int(df["text"].str.len().min()),
            "median": float(df["text"].str.len().median()),
            "mean": float(df["text"].str.len().mean()),
            "max": int(df["text"].str.len().max()),
        },
        "image_size": {
            "width_min": int(sizes["width"].min()),
            "width_median": float(sizes["width"].median()),
            "width_max": int(sizes["width"].max()),
            "height_min": int(sizes["height"].min()),
            "height_median": float(sizes["height"].median()),
            "height_max": int(sizes["height"].max()),
        },
        "unique_characters": len(chars),
        "unique_words": int(len(set(w for t in df["text"] for w in t.split()))),
        "duplicate_transcriptions": int(df["text"].duplicated().sum()),
        "vocabulary": "".join(chars),
    }
    return stats, df


def plot_overview(df_meta: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    counts = df_meta["poet"].value_counts()
    bars = ax.bar(counts.index, counts.values, color=["#3b6ea5", "#d98c3f"][: len(counts)])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 20, str(v), ha="center", fontsize=9)
    ax.set_ylabel("Lines")
    ax.set_title("(a) Annotated lines per poet")

    ax = axes[0, 1]
    lengths = df_meta["text"].str.len()
    ax.hist(lengths, bins=30, color="#5b8c5a", edgecolor="white")
    ax.axvline(lengths.median(), color="#c0392b", linestyle="--", label=f"median = {lengths.median():.0f}")
    ax.set_xlabel("Characters per line")
    ax.set_ylabel("Lines")
    ax.set_title("(b) Transcription length")
    ax.legend(frameon=False)

    ax = axes[1, 0]
    ax.hist(df_meta["width"], bins=30, color="#8e6bab", edgecolor="white")
    ax.set_xlabel("Image width (pixels)")
    ax.set_ylabel("Lines")
    ax.set_title("(c) Scanned line width")

    ax = axes[1, 1]
    ax.hist(df_meta["height"], bins=30, color="#a86b6b", edgecolor="white")
    ax.set_xlabel("Image height (pixels)")
    ax.set_ylabel("Lines")
    ax.set_title("(d) Scanned line height")

    fig.suptitle("Urdu Poetry OCR dataset: overview", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_splits(df: pd.DataFrame, out_path: Path) -> None:
    splits = ["train", "val", "test"]
    poets = sorted(df["poet"].unique())
    colors = {"Ghalib": "#3b6ea5", "Iqbal": "#d98c3f"}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    width = 0.36
    x = np.arange(len(splits))
    for i, poet in enumerate(poets):
        vals = [int(((df["split"] == s) & (df["poet"] == poet)).sum()) for s in splits]
        bars = ax.bar(x + (i - (len(poets) - 1) / 2) * width, vals, width, label=poet, color=colors.get(poet, None))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 8, str(v), ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_ylabel("Lines")
    ax.set_title("Page-grouped splits, stratified by poet")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_samples(df: pd.DataFrame, image_root: str | Path, out_path: Path, n: int = 6, seed: int = 7) -> None:
    sample = df.sample(n=min(n, len(df)), random_state=seed)
    fig, axes = plt.subplots(len(sample), 1, figsize=(10, 1.35 * len(sample) + 0.5))
    if len(sample) == 1:
        axes = [axes]
    for ax, (_, row) in zip(axes, sample.iterrows()):
        with Image.open(Path(image_root) / row["file"]) as im:
            ax.imshow(im.convert("L"), cmap="gray")
        ax.axis("off")
        ax.set_title(f"{row['file']}  |  {row['poet']}", fontsize=9, loc="left")
    fig.suptitle("Sample handwritten lines from the dataset", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def run_eda(
    df: pd.DataFrame,
    image_root: str | Path,
    out_dir: str | Path,
) -> dict:
    out_dir = Path(out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    stats, df_meta = compute_stats(df, image_root)
    (out_dir / "eda_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    plot_overview(df_meta, fig_dir / "dataset_overview.png")
    plot_splits(df, fig_dir / "split_overview.png")
    plot_samples(df, image_root, fig_dir / "dataset_samples.png")
    return stats
