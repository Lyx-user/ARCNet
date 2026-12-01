from __future__ import annotations

import torch
from torch import nn


class MaskedReferenceEnsembleAggregation(nn.Module):
    def __init__(self, channels: int, condition_channels: int = 1):
        super().__init__()
        hidden = max(8, channels // 4)
        self.condition_channels = int(condition_channels)
        self.score = nn.Sequential(
            nn.Conv2d(channels + self.condition_channels + 1, hidden, 1),
            nn.SiLU(), nn.Conv2d(hidden, 1, 1),
        )

    @staticmethod
    def masked_softmax(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Softmax over references with exact zero support and no finite mask score."""
        available = valid.any(dim=1, keepdim=True)
        valid_max = scores.masked_fill(~valid, -torch.inf).amax(dim=1, keepdim=True)
        valid_max = torch.where(available, valid_max, torch.zeros_like(valid_max))
        shifted = torch.where(valid, scores - valid_max, torch.zeros_like(scores))
        numerator = shifted.exp() * valid.to(scores.dtype)
        denominator = numerator.sum(dim=1, keepdim=True)
        return torch.where(available, numerator / denominator.clamp_min(torch.finfo(scores.dtype).tiny),
                           torch.zeros_like(numerator))

    def forward(self, reference_features, reference_condition, reference_mask):
        # features [B,R,C,H,W], condition [B,R,Q,H,W], mask [B,R,1,H,W]
        b, r, c, h, w = reference_features.shape
        if reference_condition.shape != (b, r, self.condition_channels, h, w):
            raise ValueError(
                f"reference_condition must be [B,R,{self.condition_channels},H,W], "
                f"got {tuple(reference_condition.shape)}"
            )
        if reference_mask.shape != (b, r, 1, h, w):
            raise ValueError(f"reference_mask must be [B,R,1,H,W], got {tuple(reference_mask.shape)}")
        inputs = torch.cat([reference_features, reference_condition, reference_mask.float()], dim=2)
        scores = self.score(inputs.reshape(b * r, c + self.condition_channels + 1, h, w)).reshape(b, r, h, w)
        valid = reference_mask[:, :, 0].bool()
        weights = self.masked_softmax(scores, valid)
        aggregated = (weights[:, :, None] * reference_features).sum(dim=1)
        available = valid.any(dim=1, keepdim=True)
        return aggregated, weights, available
