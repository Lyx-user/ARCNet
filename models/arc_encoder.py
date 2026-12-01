from __future__ import annotations

import torch
from torch import nn


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for NCHW tensors via an explicit NHWC conversion."""

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNeXtLiteBlock(nn.Module):
    """Lightweight ConvNeXt-style block without stochastic depth or layer scale."""

    def __init__(self, channels: int, expansion: int = 4):
        super().__init__()
        hidden = channels * expansion
        self.depthwise = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.expand = nn.Linear(channels, hidden)
        self.activation = nn.GELU()
        self.project = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.depthwise(x).permute(0, 2, 3, 1)
        x = self.project(self.activation(self.expand(self.norm(x))))
        return residual + x.permute(0, 3, 1, 2)


class ARCSharedEncoder(nn.Module):
    def __init__(self, input_channels: int = 4, channels=(32, 64, 128), blocks=(2, 2, 2)):
        super().__init__()
        if len(channels) != 3 or len(blocks) != 3:
            raise ValueError("ARCSharedEncoder requires exactly three channel widths and block counts")
        c1, c2, c3 = channels
        self.stem = nn.Conv2d(input_channels, c1, 3, stride=1, padding=1)
        self.stage1 = nn.Sequential(*(ConvNeXtLiteBlock(c1) for _ in range(blocks[0])))
        self.down2 = nn.Sequential(LayerNorm2d(c1), nn.Conv2d(c1, c2, 2, stride=2))
        self.stage2 = nn.Sequential(*(ConvNeXtLiteBlock(c2) for _ in range(blocks[1])))
        self.down3 = nn.Sequential(LayerNorm2d(c2), nn.Conv2d(c2, c3, 2, stride=2))
        self.stage3 = nn.Sequential(*(ConvNeXtLiteBlock(c3) for _ in range(blocks[2])))
        self.channels = tuple(channels)
        self.blocks = tuple(blocks)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        f1 = self.stage1(self.stem(x))
        f2 = self.stage2(self.down2(f1))
        f3 = self.stage3(self.down3(f2))
        return [f1, f2, f3]
