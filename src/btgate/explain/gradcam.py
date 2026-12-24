"""Grad-CAM at the last convolutional map of each member, with a weight-randomisation check."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from btgate.models.members import build_member
from btgate.train.members import warp

LAST_STAGE = {"resnet101": ("layer4.",), "densenet169": ("features.denseblock4.", "features.norm5.")}
HEAD = {"resnet101": "fc.", "densenet169": "classifier."}


def feature_map(net: nn.Module, name: str, x: torch.Tensor) -> torch.Tensor:
    """Last convolutional map after its ReLU: (n, channels, 7, 7) for 224 x 224 input."""
    if name == "resnet101":
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        return net.layer4(net.layer3(net.layer2(net.layer1(x))))
    return F.relu(net.features(x))


def head(net: nn.Module, name: str, A: torch.Tensor) -> torch.Tensor:
    return getattr(net, HEAD[name][:-1])(A.mean((2, 3)))


def grad_cam(net: nn.Module, name: str, x: torch.Tensor, target: torch.Tensor | None = None):
    """(maps (n, 7, 7), logits, target class). Without `target` the predicted class is explained."""
    with torch.no_grad(), torch.autocast(x.device.type, dtype=torch.float16, enabled=x.is_cuda):
        A = feature_map(net, name, x)
    A = A.float().requires_grad_()
    z = head(net, name, A)
    target = z.argmax(1) if target is None else target
    g, = torch.autograd.grad(z.gather(1, target[:, None]).sum(), A)
    cam = F.relu((g.mean((2, 3), keepdim=True) * A).sum(1))
    return cam.detach(), z.detach(), target


def cams(net, name, X: torch.Tensor, rows: np.ndarray, size: int, batch: int, target: np.ndarray | None = None):
    """Grad-CAM for many images. Returns numpy (maps, logits)."""
    net.eval()
    M, Z = [], []
    for s in range(0, len(rows), batch):
        x = warp(X[torch.as_tensor(rows[s:s + batch], device=X.device)], size, None, None)
        t = None if target is None else torch.as_tensor(target[s:s + batch], device=X.device)
        c, z, _ = grad_cam(net, name, x, t)
        M.append(c.cpu().numpy())
        Z.append(z.cpu().numpy())
    return np.concatenate(M), np.concatenate(Z)


def load_member(name: str, weights, device) -> nn.Module:
    net = build_member(name, pretrained=False)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in state.items()})
    return net.to(device).to(memory_format=torch.channels_last).eval()


def randomise(net: nn.Module, name: str, level: str, X: torch.Tensor, rows: np.ndarray, size: int, batch: int,
              bn_batches: int, seed: int) -> nn.Module:
    """Re-initialise the head, the head and last stage, or everything, in place.

    Batch-norm statistics of the re-initialised layers are estimated again from `rows` (images the
    network was trained on), so that the maps change because the weights are random, not because activations explode."""
    prefix = {"head": (HEAD[name],), "last_stage": LAST_STAGE[name] + (HEAD[name],), "all": ("",)}[level]
    torch.manual_seed(seed)
    bns = []
    for k, m in net.named_modules():
        if (k + ".").startswith(prefix) and hasattr(m, "reset_parameters"):
            m.reset_parameters()
            if isinstance(m, nn.BatchNorm2d):
                m.momentum = None                    # cumulative average
                bns.append(m)
    net.eval()
    if bns:
        for m in bns:
            m.train()
        pick = np.random.default_rng(seed).permutation(rows)[:bn_batches * batch]
        with torch.no_grad():
            for s in range(0, len(pick), batch):
                feature_map(net, name, warp(X[torch.as_tensor(pick[s:s + batch], device=X.device)], size, None, None))
        net.eval()
    return net
