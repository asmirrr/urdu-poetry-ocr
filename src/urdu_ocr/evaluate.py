"""Test-set evaluation, per-poet breakdown, error analysis and figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader

from .data import PoetryDataset, collate_batch, load_alphabet
from .metrics import (
    bootstrap_cer_ci,
    confusion_counts,
    corpus_metrics,
    line_metrics,
)
from .model import CRNN
from .train import evaluate_model


def load_checkpoint(ckpt_path: str | Path) -> tuple[CRNN, list[str], dict, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    alphabet = ckpt["alphabet"]
    model = CRNN(
        num_classes=len(alphabet),
        channels=tuple(cfg["channels"]),
        hidden=cfg["hidden"],
        layers=cfg["layers"],
        dropout=cfg.get("dropout", 0.2),
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, alphabet, cfg, ckpt


@torch.no_grad()
def predict_dataframe(
    model: nn.Module,
    df: pd.DataFrame,
    image_root: str | Path,
    alphabet: list[str],
    height: int,
    width: int,
    batch_size: int = 32,
    return_hidden: bool = False,
) -> pd.DataFrame:
    """Predict transcriptions for every row and add per-line metrics."""
    char_to_idx = {ch: i for i, ch in enumerate(alphabet)}
    ds = PoetryDataset(df, image_root, char_to_idx, augment=False, height=height, width=width)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_batch)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
    metrics, raw = evaluate_model(model, loader, alphabet, ctc_loss, torch.device("cpu"))
    out = df.reset_index(drop=True).copy()
    out["reference"] = raw["references"]
    out["prediction"] = raw["predictions"]
    rows = []
    for ref, hyp in zip(raw["references"], raw["predictions"]):
        rows.append(line_metrics(ref, hyp))
    lm = pd.DataFrame(rows)
    out["cer"] = lm["cer"].values
    out["wer"] = lm["wer"].values
    out["char_edits"] = lm["char_edits"].values
    out["ref_chars"] = lm["ref_chars"].values
    out["exact"] = lm["exact"].values
    if return_hidden:
        return out, metrics
    return out


def subset_metrics(df_pred: pd.DataFrame) -> dict:
    refs = df_pred["reference"].tolist()
    hyps = df_pred["prediction"].tolist()
    return corpus_metrics(refs, hyps)


def length_bucket(n_chars: int) -> str:
    if n_chars < 30:
        return "<30"
    if n_chars < 45:
        return "30-44"
    if n_chars < 60:
        return "45-59"
    return "60+"


def plot_error_analysis(
    df_pred: pd.DataFrame,
    confusions: pd.DataFrame,
    name: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    ax = axes[0, 0]
    ax.hist(df_pred["cer"] * 100, bins=30, color="#3b6ea5", edgecolor="white")
    med = float(df_pred["cer"].median() * 100)
    ax.axvline(med, color="#c0392b", linestyle="--", label=f"median = {med:.1f}%")
    ax.set_xlabel("Per-line CER (%)")
    ax.set_ylabel("Test lines")
    ax.set_title("(a) Distribution of per-line character error rate")
    ax.legend(frameon=False)

    ax = axes[0, 1]
    poets = sorted(df_pred["poet"].unique())
    cers = [subset_metrics(df_pred[df_pred["poet"] == p])["cer"] * 100 for p in poets]
    counts = [int((df_pred["poet"] == p).sum()) for p in poets]
    bars = ax.bar(poets, cers, color=["#3b6ea5", "#d98c3f"][: len(poets)])
    for b, c, n in zip(bars, cers, counts):
        ax.text(b.get_x() + b.get_width() / 2, c + 0.5, f"{c:.1f}%\n(n={n})", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Corpus CER (%)")
    ax.set_title("(b) CER by poet on the test split")
    ax.set_ylim(0, max(cers) * 1.35 + 1)

    ax = axes[1, 0]
    df_pred = df_pred.copy()
    df_pred["len_bucket"] = df_pred["reference"].str.len().map(length_bucket)
    order = ["<30", "30-44", "45-59", "60+"]
    xs, ys, ns = [], [], []
    for b in order:
        sub = df_pred[df_pred["len_bucket"] == b]
        if len(sub):
            xs.append(b)
            ys.append(subset_metrics(sub)["cer"] * 100)
            ns.append(len(sub))
    bars = ax.bar(xs, ys, color="#5b8c5a")
    for b, y, n in zip(bars, ys, ns):
        ax.text(b.get_x() + b.get_width() / 2, y + 0.5, f"{y:.1f}%\n(n={n})", ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("Reference length (characters)")
    ax.set_ylabel("Corpus CER (%)")
    ax.set_title("(c) CER by line length")
    ax.set_ylim(0, max(ys) * 1.35 + 1 if ys else 1)

    ax = axes[1, 1]
    subs = confusions[confusions["type"] == "sub"].head(12).iloc[::-1]
    if len(subs):
        labels = [f"{r} -> {p}" for r, p in zip(subs["reference_char"], subs["predicted_char"])]
        ax.barh(range(len(subs)), subs["count"], color="#8e6bab")
        ax.set_yticks(range(len(subs)))
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Count")
    ax.set_title("(d) Top character substitutions (U+XXXX)")

    fig.suptitle(f"Error analysis: {name}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_prediction_samples(
    df_pred: pd.DataFrame,
    image_root: str | Path,
    out_path: Path,
    n_best: int = 3,
    n_worst: int = 3,
) -> None:
    """Image grid with only ASCII metadata; Urdu text is reported in tables."""
    ordered = pd.concat(
        [
            df_pred.sort_values(["cer", "ref_chars"]).head(n_best),
            df_pred.sort_values(["cer", "ref_chars"], ascending=[False, False]).head(n_worst),
        ]
    ).reset_index(drop=True)
    fig, axes = plt.subplots(len(ordered), 1, figsize=(11, 1.45 * len(ordered) + 0.6))
    if len(ordered) == 1:
        axes = [axes]
    for ax, (_, row) in zip(axes, ordered.iterrows()):
        img = Image.open(Path(image_root) / row["file"]).convert("L")
        ax.imshow(img, cmap="gray")
        ax.axis("off")
        ax.set_title(
            f"{row['file']}  |  poet={row['poet']}  |  CER={row['cer']*100:.1f}%  |  exact={bool(row['exact'])}",
            fontsize=9,
            loc="left",
        )
    fig.suptitle(f"Test predictions (best {n_best} and worst {n_worst} lines)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def main(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.checkpoint)
    run_name = args.run_name or ckpt_path.parent.name

    model, alphabet, cfg, ckpt = load_checkpoint(ckpt_path)
    df = pd.read_csv(args.splits_csv, encoding="utf-8")
    sub = df[df["split"] == args.split].reset_index(drop=True)
    df_pred, _ = predict_dataframe(
        model,
        sub,
        args.image_root,
        alphabet,
        height=cfg["height"],
        width=cfg["width"],
        batch_size=args.batch_size,
        return_hidden=True,
    )
    df_pred["split"] = args.split

    refs = df_pred["reference"].tolist()
    hyps = df_pred["prediction"].tolist()
    metrics = corpus_metrics(refs, hyps)
    lo, hi = bootstrap_cer_ci(refs, hyps)
    result = {
        "run": run_name,
        "checkpoint": str(ckpt_path),
        "epoch": int(ckpt["epoch"]),
        "split": args.split,
        "overall": {**metrics, "cer_ci95": [lo, hi]},
        "by_poet": {},
        "by_length": {},
    }
    for poet in sorted(df_pred["poet"].unique()):
        result["by_poet"][poet] = subset_metrics(df_pred[df_pred["poet"] == poet])
    lengths = df_pred["reference"].str.len().map(length_bucket)
    for bucket in ["<30", "30-44", "45-59", "60+"]:
        part = df_pred[lengths == bucket]
        if len(part):
            result["by_length"][bucket] = subset_metrics(part)

    (out_dir / f"metrics_{run_name}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    df_pred.to_csv(out_dir / f"predictions_{run_name}.csv", index=False, encoding="utf-8-sig")

    subs, dels, ins = confusion_counts(refs, hyps)
    conf_rows = []
    for (rc, hc), count in subs.most_common():
        conf_rows.append({"type": "sub", "reference_char": rc, "predicted_char": hc, "count": count})
    for rc, count in dels.most_common():
        conf_rows.append({"type": "del", "reference_char": rc, "predicted_char": "", "count": count})
    for hc, count in ins.most_common():
        conf_rows.append({"type": "ins", "reference_char": "", "predicted_char": hc, "count": count})
    conf_df = pd.DataFrame(conf_rows)
    conf_df.to_csv(out_dir / f"confusions_{run_name}.csv", index=False, encoding="utf-8-sig")

    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_error_analysis(df_pred, conf_df, run_name, fig_dir / f"error_analysis_{run_name}.png")
    plot_prediction_samples(df_pred, args.image_root, fig_dir / f"predictions_{run_name}.png")

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    raise SystemExit("Run this module through scripts/evaluate.py")
