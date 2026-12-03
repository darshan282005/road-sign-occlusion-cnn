"""Multi-task CNN: shared backbone with sign-classification and occlusion heads."""
from __future__ import annotations

from typing import Tuple

import torch
from torch import nn


def conv_block(in_ch: int, out_ch: int, dropout: float) -> nn.Sequential:
    """Two 3x3 convs (BN + ReLU), then 2x2 max-pool and dropout."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
        nn.MaxPool2d(2), nn.Dropout2d(dropout),
    )


class OcclusionAwareCNN(nn.Module):
    """Shared feature extractor feeding two heads.

    * ``class_head``: logits over traffic-sign classes.
    * ``occlusion_head``: single logit; sigmoid gives P(sign is occluded).
    """

    def __init__(self, num_classes: int = 43, width: int = 32):
        super().__init__()
        self.backbone = nn.Sequential(
            conv_block(3, width, 0.05),
            conv_block(width, width * 2, 0.10),
            conv_block(width * 2, width * 4, 0.15),
            conv_block(width * 4, width * 8, 0.20),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        feat = width * 8
        self.class_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(feat, num_classes))
        self.occlusion_head = nn.Sequential(
            nn.Linear(feat, 64), nn.ReLU(inplace=True), nn.Dropout(0.3), nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.backbone(x)
        return self.class_head(features), self.occlusion_head(features).squeeze(1)
