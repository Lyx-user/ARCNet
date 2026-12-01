from __future__ import annotations

import torch
from torch import nn

from models.arc_encoder import ConvNeXtLiteBlock, LayerNorm2d


class ARCInteractionLevel(nn.Module):
    VALID_TERMS = {"current", "reference", "signed", "absolute"}

    def __init__(self, channels: int, terms=("current", "reference", "signed", "absolute")):
        super().__init__()
        self.terms = tuple(terms)
        if not self.terms or not set(self.terms) <= self.VALID_TERMS:
            raise ValueError(f"Invalid interaction terms: {self.terms}")
        self.psi = nn.Sequential(
            nn.Conv2d(len(self.terms) * channels, channels, 1, bias=False),
            LayerNorm2d(channels), nn.GELU(), ConvNeXtLiteBlock(channels),
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1, bias=False),
            LayerNorm2d(channels), nn.GELU(), ConvNeXtLiteBlock(channels),
        )

    def forward(self, current, reference, available):
        support = available.to(current.dtype)
        difference = support * (current - reference)
        values = {"current": current, "reference": reference, "signed": difference,
                  "absolute": support * (current - reference).abs()}
        interaction_input = torch.cat([values[name] for name in self.terms], dim=1)
        change = self.psi(interaction_input) * support
        candidate = self.fusion(torch.cat([current, change], dim=1))
        fused = torch.where(available.bool(), candidate, current)
        return fused, change


class ARCMultiScaleReferenceChangeInteraction(nn.Module):
    def __init__(self, channels=(32, 64, 128), terms=("current", "reference", "signed", "absolute"),
                 scales=(1, 2, 3)):
        super().__init__()
        self.scales = tuple(scales)
        if not self.scales or not set(self.scales) <= {1, 2, 3}: raise ValueError("interaction scales must use 1..3")
        self.levels = nn.ModuleList([ARCInteractionLevel(c, terms) for c in channels])

    def forward(self, current_features, reference_features, availability):
        fused, changes = [], []
        for level, (current, reference, available, module) in enumerate(zip(
            current_features, reference_features, availability, self.levels
        ), start=1):
            if level in self.scales:
                level_fused, level_change = module(current, reference, available)
            else:
                level_fused, level_change = current, torch.zeros_like(current)
            fused.append(level_fused); changes.append(level_change)
        return fused, changes


class ARCMultiScaleDirectReferenceFusion(nn.Module):
    """Ablation path that projects current/reference state without change terms."""

    def __init__(self, channels=(32, 64, 128)):
        super().__init__()
        self.levels = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(2 * c, c, 1, bias=False),
                LayerNorm2d(c),
                nn.GELU(),
            )
            for c in channels
        ])

    def forward(self, current_features, reference_features, availability):
        fused = []
        for current, reference, available, projection in zip(
            current_features, reference_features, availability, self.levels
        ):
            candidate = projection(torch.cat([current, reference], dim=1))
            fused.append(torch.where(available.bool(), candidate, current))
        return fused
