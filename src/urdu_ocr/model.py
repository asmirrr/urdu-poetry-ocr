"""Compact CRNN (CNN + bidirectional LSTM) for line-level Urdu recognition."""

from __future__ import annotations

import torch
import torch.nn as nn


class CRNN(nn.Module):
    """Convolutional feature extractor followed by a BiLSTM and a linear head.

    Input:  (B, 1, H, W) grayscale line.
    Output: (B, T, num_classes) logits. With H=64 and W=768, T=192.
    """

    def __init__(
        self,
        num_classes: int,
        channels: tuple[int, int, int, int] = (32, 64, 128, 192),
        hidden: int = 160,
        layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.cnn = nn.Sequential(
            nn.Conv2d(1, c1, 3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),  # H/2, W/2
            nn.Conv2d(c1, c2, 3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),  # H/4, W/4
            nn.Conv2d(c2, c3, 3, padding=1),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),  # H/8, W/4
            nn.Conv2d(c3, c4, 3, padding=1),
            nn.BatchNorm2d(c4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),  # H/16, W/4
            nn.Conv2d(c4, c4, 3, padding=1),
            nn.BatchNorm2d(c4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, None)),  # H -> 1
        )
        self.rnn = nn.LSTM(
            c4,
            hidden,
            num_layers=layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.cnn(x)  # B, C, 1, T
        feats = feats.squeeze(2).permute(0, 2, 1)  # B, T, C
        seq, _ = self.rnn(feats)
        return self.fc(self.dropout(seq))
