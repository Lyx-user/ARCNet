from __future__ import annotations

import torch
from torch import nn


class ARCLiteResidual(nn.Module):
    """Small BN/SiLU depthwise residual block used only by the Lite encoder."""

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels), nn.SiLU(),
            nn.Conv2d(channels, channels, 1, bias=False), nn.BatchNorm2d(channels),
        )
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.block(x))


class ARCLiteDownsample(nn.Module):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(input_channels, input_channels, 3, stride=2, padding=1,
                      groups=input_channels, bias=False),
            nn.BatchNorm2d(input_channels), nn.SiLU(),
            nn.Conv2d(input_channels, output_channels, 1, bias=False),
            nn.BatchNorm2d(output_channels), nn.SiLU(),
            ARCLiteResidual(output_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ARCLiteEncoder(nn.Module):
    """ARC-compatible 16/32/64 lightweight CNN backbone."""

    def __init__(self, input_channels: int = 4, channels=(16, 32, 64)):
        super().__init__()
        if len(channels) != 3:
            raise ValueError("ARCLiteEncoder requires exactly three channel widths")
        c1, c2, c3 = channels
        self.stem = nn.Sequential(
            nn.Conv2d(input_channels, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1), nn.SiLU(), ARCLiteResidual(c1),
        )
        self.down2 = ARCLiteDownsample(c1, c2)
        self.down3 = ARCLiteDownsample(c2, c3)
        self.channels = tuple(channels)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        f1 = self.stem(x)
        f2 = self.down2(f1)
        f3 = self.down3(f2)
        return [f1, f2, f3]
