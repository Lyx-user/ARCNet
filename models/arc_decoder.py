from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from models.arc_encoder import LayerNorm2d


class DecoderRefinement(nn.Module):
    def __init__(self, input_channels: int, output_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            LayerNorm2d(output_channels), nn.GELU(),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            LayerNorm2d(output_channels), nn.GELU(),
        )

    def forward(self, x): return self.block(x)


class ARCHierarchicalDecoder(nn.Module):
    def __init__(self, encoder_channels=(32, 64, 128), decoder_channels: int = 64):
        super().__init__()
        c1, c2, c3 = encoder_channels
        self.projections = nn.ModuleList([
            nn.Conv2d(c1, decoder_channels, 1),
            nn.Conv2d(c2, decoder_channels, 1),
            nn.Conv2d(c3, decoder_channels, 1),
        ])
        self.phi3 = DecoderRefinement(decoder_channels, decoder_channels)
        self.phi2 = DecoderRefinement(2 * decoder_channels, decoder_channels)
        self.phi1 = DecoderRefinement(2 * decoder_channels, decoder_channels)
        self.head = nn.Conv2d(decoder_channels, 1, 1)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        f1, f2, f3 = features
        p1, p2, p3 = [projection(feature) for projection, feature in zip(self.projections, features)]
        g3 = self.phi3(p3)
        g2 = self.phi2(torch.cat([p2, F.interpolate(g3, size=f2.shape[-2:], mode="bilinear",
                                                   align_corners=False)], dim=1))
        g1 = self.phi1(torch.cat([p1, F.interpolate(g2, size=f1.shape[-2:], mode="bilinear",
                                                   align_corners=False)], dim=1))
        return self.head(g1)
