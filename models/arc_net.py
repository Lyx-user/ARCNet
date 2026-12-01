from __future__ import annotations

import torch
from torch import nn

from models.arc_decoder import ARCHierarchicalDecoder
from models.arc_encoder import ARCSharedEncoder
from models.arc_encoder_lite import ARCLiteEncoder
from models.arc_interaction import (ARCMultiScaleDirectReferenceFusion,
                                    ARCMultiScaleReferenceChangeInteraction)
from models.arc_mrea import ARCMultiScaleMREA


class ARCNet(nn.Module):
    BACKBONE_CHANNELS = {"lite": (16, 32, 64), "convnext": (32, 64, 128)}

    def __init__(self, input_channels=4, encoder_channels=None, encoder_blocks=(2, 2, 2),
                 decoder_channels=64, num_references=4, backbone="convnext", reference_mode="mrea",
                 interaction_terms=("current", "reference", "signed", "absolute"),
                 interaction_scales=(1, 2, 3), use_mrci=True, use_condition=True):
        super().__init__()
        backbone = str(backbone).lower()
        if backbone not in self.BACKBONE_CHANNELS:
            raise ValueError(f"Unsupported ARC-Net backbone: {backbone}")
        encoder_channels = tuple(encoder_channels or self.BACKBONE_CHANNELS[backbone])
        if backbone == "lite":
            self.encoder = ARCLiteEncoder(input_channels, encoder_channels)
        else:
            self.encoder = ARCSharedEncoder(input_channels, encoder_channels, encoder_blocks)
        self.mrea = ARCMultiScaleMREA(encoder_channels, reference_mode, use_condition=use_condition)
        self.mrci = (ARCMultiScaleReferenceChangeInteraction(
            encoder_channels, interaction_terms, interaction_scales
        ) if use_mrci else None)
        self.direct_reference_fusion = (None if use_mrci else
                                        ARCMultiScaleDirectReferenceFusion(encoder_channels))
        self.decoder = ARCHierarchicalDecoder(encoder_channels, decoder_channels)
        self.input_channels = int(input_channels)
        self.num_references = int(num_references)
        self.backbone = backbone
        self.encoder_channels = encoder_channels
        self.reference_mode = reference_mode
        self.interaction_terms = tuple(interaction_terms)
        self.interaction_scales = tuple(interaction_scales)
        self.use_mrci = bool(use_mrci)
        self.use_condition = bool(use_condition)

    def encode_references(self, x_references):
        b, k, c, h, w = x_references.shape
        encoded = self.encoder(x_references.reshape(b * k, c, h, w))
        return [feature.reshape(b, k, feature.shape[1], feature.shape[2], feature.shape[3])
                for feature in encoded]

    def forward(self, x_current, x_references=None, reference_masks=None, return_aux: bool = False,
                reference_condition=None):
        if isinstance(x_current, dict):
            batch = x_current
            x_current = batch["x_cur"] if "x_cur" in batch else batch["current"]
            x_references = batch["x_refs"] if "x_refs" in batch else batch["references"]
            reference_masks = batch["m_refs"] if "m_refs" in batch else batch["reference_valid"]
            reference_condition = batch.get("reference_condition")
        if x_references is None or reference_masks is None:
            raise ValueError("x_references and reference_masks are required")
        condition_required = self.reference_mode == "mrea" and self.use_condition
        if condition_required and reference_condition is None:
            raise ValueError("reference_condition is required when conditioned MREA is enabled")
        if x_current.ndim != 4 or x_current.shape[1] != self.input_channels:
            raise ValueError(f"x_current must be [B,{self.input_channels},H,W]")
        if x_references.ndim != 5 or x_references.shape[1:3] != (self.num_references, self.input_channels):
            raise ValueError(f"x_references must be [B,{self.num_references},{self.input_channels},H,W]")
        if reference_masks.shape[:3] != (x_current.shape[0], self.num_references, 1):
            raise ValueError("reference_masks must be [B,K,1,H,W]")
        if condition_required:
            expected_condition = (x_current.shape[0], self.num_references, 2, *x_current.shape[-2:])
            if tuple(reference_condition.shape) != expected_condition:
                raise ValueError(f"reference_condition must be {expected_condition}")
        current_features = self.encoder(x_current)
        encoded_references = self.encode_references(x_references)
        adaptive_references, weights, availability = self.mrea(
            encoded_references, reference_condition, reference_masks, return_weights=return_aux
        )
        if self.use_mrci:
            fused_features, change_features = self.mrci(current_features, adaptive_references, availability)
        else:
            fused_features = self.direct_reference_fusion(current_features, adaptive_references, availability)
            change_features = [torch.zeros_like(feature) for feature in current_features]
        logits = self.decoder(fused_features)
        if logits.shape[-2:] != x_current.shape[-2:]:
            raise RuntimeError(
                f"Decoder logits {tuple(logits.shape[-2:])} do not match input {tuple(x_current.shape[-2:])}"
            )
        if not return_aux: return logits
        aux = {"reference_weights": weights,
               "reference_mode": self.reference_mode, "interaction_terms": self.interaction_terms,
               "interaction_scales": self.interaction_scales,
               "use_mrci": self.use_mrci, "use_condition": self.use_condition,
               "reference_shapes": [tuple(feature.shape) for feature in adaptive_references],
               "fused_shapes": [tuple(feature.shape) for feature in fused_features],
               "delta_shapes": [tuple(feature.shape) for feature in change_features],
               "change_shapes": [tuple(feature.shape) for feature in change_features],
               "condition_shapes": ([] if reference_condition is None else [tuple(reference_condition.shape)]),
               "availability_shapes": [tuple(mask.shape) for mask in availability]}
        return logits, aux
