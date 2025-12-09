import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""
    def __init__(self, d_model: int, max_len: int = 2000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, T, D]
        """
        return x + self.pe[:, : x.size(1)]


class CNNBackbone(nn.Module):
    """Lightweight CNN backbone for feature extraction at height 96."""
    def __init__(self, in_ch: int = 1, out_ch: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),  # H/2

            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),  # H/4

            nn.Conv2d(128, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 2)),  # H/8

            nn.Conv2d(256, out_ch, 3, 1, 1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        return self.net(x)  # [B, C, H', W']


class TransformerCTC(nn.Module):
    """
    CNN encoder + Transformer encoder + CTC head for sentence recognition.
    - Input: [B, 1, H, W], H fixed (e.g., 96), W variable (padded).
    - Output: CTC logits over vocab (including space and blank).
    """
    def __init__(
        self,
        num_classes: int,
        d_model: int = 320,
        nhead: int = 4,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_seq_len: int = 2000,
        in_ch: int = 1,
        cnn_out: int = 256,
    ):
        super().__init__()
        self.cnn = CNNBackbone(in_ch=in_ch, out_ch=cnn_out)
        self.proj = nn.Linear(cnn_out, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pos = PositionalEncoding(d_model, max_len=max_seq_len)
        self.ctc_head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H, W]
        returns logits: [T, B, num_classes] for CTC loss
        """
        feats = self.cnn(x)  # [B, C, H', W']
        b, c, h, w = feats.shape
        # collapse height -> mean pool over H'
        feats = feats.mean(dim=2)  # [B, C, W']
        feats = feats.permute(0, 2, 1)  # [B, W', C]
        feats = self.proj(feats)  # [B, W', d_model]
        feats = self.pos(feats)   # add positional encoding
        enc = self.transformer(feats)  # [B, W', d_model]
        logits = self.ctc_head(enc)    # [B, W', num_classes]
        # CTC expects [T, B, C]
        return logits.permute(1, 0, 2)

