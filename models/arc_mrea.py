from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from models.mrea import MaskedReferenceEnsembleAggregation


class ARCMultiScaleMREA(nn.Module):
    """Three-scale wrapper around the already validated MREA operator."""

    MODES = {"none", "fixed_mean", "fixed_median", "masked_mean", "mrea"}

    def __init__(self, channels=(32, 64, 128), mode: str = "mrea", use_condition: bool = True):
        super().__init__()
        if mode not in self.MODES: raise ValueError(f"Unsupported reference mode: {mode}")
        self.mode = mode
        self.use_condition = bool(use_condition)
        # Fixed aggregation modes contain no dormant learned scorer parameters.
        self.levels = nn.ModuleList([
            MaskedReferenceEnsembleAggregation(c, condition_channels=2 if self.use_condition else 0)
            for c in channels
        ]) if mode == "mrea" else nn.ModuleList()

    def forward(self, encoded_references, reference_condition, reference_masks, return_weights: bool = True):
        if not encoded_references:
            raise ValueError("encoded_references must contain at least one scale")
        b, k = encoded_references[0].shape[:2]
        if self.mode == "mrea" and self.use_condition:
            if reference_condition is None or reference_condition.ndim != 5 or reference_condition.shape[2] != 2:
                raise ValueError("reference_condition must be [B,K,2,H,W] (gamma_SNR, incidence)")
        adaptive, weights, availability = [], [], []
        for level, features in enumerate(encoded_references):
            h, w = features.shape[-2:]
            mask = F.interpolate(reference_masks.float().reshape(b * k, 1, *reference_masks.shape[-2:]),
                                 size=(h, w), mode="nearest").reshape(b, k, 1, h, w).bool()
            level_available = mask.any(dim=1)
            if self.mode == "mrea":
                if self.use_condition:
                    quality = F.interpolate(
                        reference_condition.reshape(b * k, 2, *reference_condition.shape[-2:]),
                        size=(h, w), mode="bilinear", align_corners=False,
                    ).reshape(b, k, 2, h, w)
                else:
                    quality = features.new_empty((b, k, 0, h, w))
                module = self.levels[level]
                reference, level_weights, level_available = module(features, quality, mask)
            elif self.mode == "none":
                level_weights = torch.zeros(b, k, h, w, device=features.device, dtype=features.dtype)
                reference = torch.zeros_like(features[:, 0]); level_available = torch.zeros_like(level_available)
            elif self.mode == "fixed_mean":
                level_weights = torch.full((b, k, h, w), 1.0 / k, device=features.device, dtype=features.dtype)
                reference = features.mean(dim=1) * level_available.float()
            elif self.mode == "fixed_median":
                level_weights = torch.full((b, k, h, w), 1.0 / k, device=features.device, dtype=features.dtype)
                reference = features.median(dim=1).values * level_available.float()
            else:
                valid = mask[:, :, 0].float(); denom = valid.sum(dim=1, keepdim=True)
                level_weights = torch.where(denom > 0, valid / denom.clamp_min(1), torch.zeros_like(valid))
                reference = (features * level_weights[:, :, None]).sum(dim=1)
            adaptive.append(reference); availability.append(level_available)
            if return_weights: weights.append(level_weights)
        return adaptive, weights, availability
