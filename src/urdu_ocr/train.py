"""Training and validation loops for the CRNN-CTC baseline."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .data import (
    PoetryDataset,
    build_alphabet,
    collate_batch,
    save_alphabet,
)
from .metrics import corpus_metrics, greedy_decode
from .model import CRNN


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    alphabet: list[str],
    ctc_loss: nn.CTCLoss,
    device: torch.device,
) -> tuple[dict, dict]:
    """Run the model over a loader and return metrics plus raw outputs."""
    model.eval()
    losses = []
    refs: list[str] = []
    hyps: list[str] = []
    files: list[str] = []
    poets: list[str] = []
    for batch in loader:
        images = batch["images"].to(device)
        targets = batch["targets"].to(device)
        target_lengths = batch["target_lengths"].to(device)
        logits = model(images)
        log_probs = logits.log_softmax(2).permute(1, 0, 2)
        input_lengths = torch.full(
            (images.size(0),), logits.size(1), dtype=torch.long, device=device
        )
        loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)
        losses.append(float(loss.item()))
        hyps.extend(greedy_decode(logits, alphabet))
        refs.extend(batch["texts"])
        files.extend(batch["files"])
        poets.extend(batch["poets"])
    metrics = corpus_metrics(refs, hyps)
    metrics["loss"] = float(np.mean(losses)) if losses else None
    raw = {"references": refs, "predictions": hyps, "files": files, "poets": poets}
    return metrics, raw


def main(args) -> None:
    set_seed(args.seed)
    device = torch.device("cpu")
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.splits_csv, encoding="utf-8")
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    if args.limit_train:
        train_df = train_df.sample(n=min(args.limit_train, len(train_df)), random_state=args.seed)
    if args.limit_val:
        val_df = val_df.sample(n=min(args.limit_val, len(val_df)), random_state=args.seed)

    alphabet = build_alphabet(df["text"].tolist())
    char_to_idx = {ch: i for i, ch in enumerate(alphabet)}
    save_alphabet(run_dir / "alphabet.json", alphabet)

    config = {
        "channels": list(args.channels),
        "hidden": args.hidden,
        "layers": args.layers,
        "dropout": args.dropout,
        "height": args.height,
        "width": args.width,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "augment": bool(args.augment),
        "seed": args.seed,
        "splits_csv": str(args.splits_csv),
        "image_root": str(args.image_root),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    train_ds = PoetryDataset(
        train_df,
        args.image_root,
        char_to_idx,
        augment=args.augment,
        height=args.height,
        width=args.width,
        seed=args.seed,
    )
    val_ds = PoetryDataset(
        val_df,
        args.image_root,
        char_to_idx,
        augment=False,
        height=args.height,
        width=args.width,
        seed=args.seed + 1,
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_batch,
        generator=generator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_batch,
    )

    model = CRNN(
        num_classes=len(alphabet),
        channels=tuple(args.channels),
        hidden=args.hidden,
        layers=args.layers,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.01
    )
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)

    print(
        f"[{args.run_name}] train={len(train_df)} val={len(val_df)} classes={len(alphabet)} "
        f"params={n_params/1e6:.2f}M input={args.height}x{args.width} augment={bool(args.augment)}",
        flush=True,
    )

    history = []
    best_cer = float("inf")
    start_epoch = 1
    if args.resume_from:
        resume = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        model.load_state_dict(resume["model_state"])
        start_epoch = int(resume["epoch"]) + 1
        base_lr = args.lr_on_resume if args.lr_on_resume else args.lr
        optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=args.weight_decay)
        remaining = max(1, args.epochs - start_epoch + 1)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=remaining, eta_min=base_lr * 0.01
        )
        hist_path = run_dir / "history.csv"
        if hist_path.exists():
            prev = pd.read_csv(hist_path)
            history = prev[prev["epoch"] < start_epoch].to_dict("records")
        if history:
            best_cer = float(min(r["val_cer"] for r in history))
        else:
            best_cer = float(resume.get("val_metrics", {}).get("cer", float("inf")))
        print(
            f"[{args.run_name}] resuming from epoch {start_epoch - 1} with lr={base_lr:.2e}, "
            f"best_val_CER={best_cer*100:.2f}%",
            flush=True,
        )

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        seen = 0
        for batch in train_loader:
            images = batch["images"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            log_probs = logits.log_softmax(2).permute(1, 0, 2)
            input_lengths = torch.full(
                (images.size(0),), logits.size(1), dtype=torch.long, device=device
            )
            loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += float(loss.item()) * images.size(0)
            seen += images.size(0)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        train_loss = running / max(1, seen)

        val_metrics, _ = evaluate_model(model, val_loader, alphabet, ctc_loss, device)
        elapsed = time.time() - t0
        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_cer": val_metrics["cer"],
            "val_wer": val_metrics["wer"],
            "val_exact_match": val_metrics["exact_match"],
            "seconds": elapsed,
        }
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)

        improved = val_metrics["cer"] < best_cer
        if improved:
            best_cer = val_metrics["cer"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": config,
                    "alphabet": alphabet,
                    "epoch": epoch,
                    "val_metrics": val_metrics,
                },
                run_dir / "best.pt",
            )
        torch.save(
            {
                "model_state": model.state_dict(),
                "config": config,
                "alphabet": alphabet,
                "epoch": epoch,
                "val_metrics": val_metrics,
                "history": history,
                "best_cer": best_cer,
            },
            run_dir / "last.pt",
        )
        print(
            f"epoch {epoch:02d}/{args.epochs} lr={lr:.2e} train_loss={train_loss:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_CER={val_metrics['cer']*100:.2f}% "
            f"val_WER={val_metrics['wer']*100:.2f}% exact={val_metrics['exact_match']*100:.1f}% "
            f"time={elapsed:.1f}s{' *best*' if improved else ''}",
            flush=True,
        )

    summary = {
        "run_name": args.run_name,
        "train_lines": int(len(train_df)),
        "val_lines": int(len(val_df)),
        "params": int(n_params),
        "best_val_cer": float(best_cer),
        "best_epoch": int(min(history, key=lambda r: r["val_cer"])["epoch"]),
        "total_seconds": float(sum(r["seconds"] for r in history)),
        "config": config,
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
