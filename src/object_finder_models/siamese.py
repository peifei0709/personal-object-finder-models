from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn.functional import normalize
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large


class SiameseMobileNet(nn.Module):
    def __init__(self, freeze_backbone: bool):
        super().__init__()
        base = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
        self.backbone = nn.Sequential(base.features, base.avgpool, nn.Flatten())
        self.projection = nn.Sequential(
            nn.Linear(960, 256),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.logit_bias = nn.Parameter(torch.tensor(-9.5))
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            self.backbone.requires_grad_(False)

    def set_trainable_backbone_blocks(self, count: int | None):
        """Train all backbone blocks, or only the final ``count`` feature blocks."""
        feature_blocks = list(self.backbone[0].children())
        if count is not None and (count < 0 or count > len(feature_blocks)):
            raise ValueError(f"unfreeze block count must be between 0 and {len(feature_blocks)}")
        self.backbone.requires_grad_(count is None)
        if count is not None:
            for block in feature_blocks[-count:] if count else []:
                block.requires_grad_(True)
        self.freeze_backbone = count == 0

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        elif mode:
            for block in self.backbone[0]:
                if not any(parameter.requires_grad for parameter in block.parameters()):
                    block.eval()
        return self

    def encode(self, image):
        if self.freeze_backbone:
            with torch.no_grad():
                features = self.backbone(image)
        else:
            features = self.backbone(image)
        return normalize(self.projection(features), dim=1)

    def forward(self, left, right):
        similarity = (self.encode(left) * self.encode(right)).sum(dim=1)
        scale = self.logit_scale.exp().clamp(max=100)
        return similarity, scale * similarity + self.logit_bias


def evaluation_transform():
    return MobileNet_V3_Large_Weights.DEFAULT.transforms()
