"""Appearance features from a pretrained ImageNet CNN.

The classification layer of ResNet-18 is removed, so each frame is mapped to
the 512-d global-average-pooled feature vector. The CNN is frozen (never
trained here): it is used as a generic "what does this frame look like"
descriptor, and the normality model learns which descriptors are normal.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.utils import logger

_BACKBONES = {
    # name: (constructor name, weights enum name, feature dim)
    "resnet18": ("resnet18", "ResNet18_Weights", 512),
    "resnet34": ("resnet34", "ResNet34_Weights", 512),
    "mobilenet_v3_small": ("mobilenet_v3_small", "MobileNet_V3_Small_Weights", 576),
}


class AppearanceExtractor:
    def __init__(self, backbone: str = "resnet18", pretrained: bool = True,
                 device: str = "cpu", batch_size: int = 32):
        import torchvision.models as tvm
        if backbone not in _BACKBONES:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose from {list(_BACKBONES)}")
        ctor_name, weights_name, self.dim = _BACKBONES[backbone]
        weights = getattr(tvm, weights_name).DEFAULT if pretrained else None
        try:
            model = getattr(tvm, ctor_name)(weights=weights)
        except Exception as exc:  # most likely no internet for the first weight download
            raise RuntimeError(
                f"Could not load pretrained {backbone} weights ({exc}).\n"
                "The first run downloads ~45 MB of ImageNet weights into the torch cache; "
                "check your internet connection, or set appearance.pretrained: false "
                "(only for testing - random weights give meaningless features).") from exc
        if backbone.startswith("resnet"):
            model.fc = nn.Identity()
        else:
            model.classifier = nn.Identity()
        self.model = model.to(device).eval()
        self.device = device
        self.batch_size = batch_size
        self.backbone = backbone
        self.pretrained = pretrained
        logger.info("Appearance CNN: %s (pretrained=%s) on %s -> %d-d features",
                    backbone, pretrained, device, self.dim)

    @torch.no_grad()
    def __call__(self, frames_chw: np.ndarray) -> np.ndarray:
        """frames_chw: (N, 3, H, W) float32 normalised -> (N, dim) float32."""
        if len(frames_chw) == 0:
            return np.zeros((0, self.dim), np.float32)
        out = []
        for i in range(0, len(frames_chw), self.batch_size):
            x = torch.from_numpy(np.asarray(frames_chw[i:i + self.batch_size])).to(self.device)
            out.append(self.model(x).float().cpu().numpy())
        return np.concatenate(out).astype(np.float32)


_CACHE: dict[tuple, AppearanceExtractor] = {}


def get_appearance_extractor(cfg: dict) -> AppearanceExtractor:
    """Build (once) the CNN described in cfg['appearance']."""
    from src.utils import get_device
    a = cfg["appearance"]
    key = (a["backbone"], bool(a["pretrained"]), get_device(cfg), int(a["batch_size"]))
    if key not in _CACHE:
        n = int(cfg["project"].get("num_threads") or 0)
        if n > 0:
            torch.set_num_threads(n)
        _CACHE[key] = AppearanceExtractor(*key)
    return _CACHE[key]
