"""Member networks: ResNet101 and DenseNet169 with the plan's classification head.

Both use torchvision IMAGENET1K_V1 weights (same classic recipe), see plan Section 6.
"""

import torch.nn as nn
from torchvision import models

NUM_CLASSES = 4


def _head(in_features: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(256, NUM_CLASSES),
    )


def build_member(name: str, pretrained: bool = True) -> nn.Module:
    """Return 'resnet101' or 'densenet169' with a 4-class head (global average pooling is built in)."""
    if name == "resnet101":
        weights = models.ResNet101_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet101(weights=weights)
        net.fc = _head(net.fc.in_features)
    elif name == "densenet169":
        weights = models.DenseNet169_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.densenet169(weights=weights)
        net.classifier = _head(net.classifier.in_features)
    else:
        raise ValueError(f"unknown member: {name}")
    return net


def count_parameters(net: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return total, trainable
