"""
Train-time augmentation for UnReflectAnything samples (v2).

v1 trained with no augmentation at all. `TrainAugment` applies the same random
geometric transform (flips, random resized crop) to every image tensor in a
sample so RGB / diffuse / specular / highlight / masks stay aligned, and a
photometric colour jitter to the RGB-like tensors only.

It is a sample-dict transform (plugged into `UnReflectAnything_Dataset`'s
`transform` hook) so it composes with any dataset in `dataset/wrappers.py`.

Config (per dataset or global `AUGMENT`):
    HFLIP: 0.5                       probability of a horizontal flip
    VFLIP: 0.0                       probability of a vertical flip
    COLOR_JITTER:
      BRIGHTNESS: 0.2  CONTRAST: 0.2  SATURATION: 0.2  HUE: 0.03
      PROB: 0.8
    RANDOM_RESIZED_CROP:
      SCALE: [0.6, 1.0]              area fraction of the crop
      RATIO: [0.8, 1.25]             aspect-ratio range
      PROB: 0.5
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF

# Tensors that are RGB images (get colour jitter) …
_RGB_KEYS = ("raw", "diffuse", "rgb")
# … tensors that are image-shaped and must follow the geometric transform but
# must NOT be colour-jittered (residuals, masks, polarization channels).
_GEOM_ONLY_KEYS = (
    "specular",
    "highlight",
    "teacher_highlight",
    "highlight_masks",
    "I0",
    "I45",
    "I90",
    "I135",
    "S0",
    "S1",
    "S2",
    "S3",
    "stokes",
    "intensity",
    "DoLP",
    "AoP",
    "AoLP",
    "DoP",
    "DoCP",
    "ellipticity_angle",
    "f_spec",
)


def adjust_hue_yiq(img: torch.Tensor, hue_shift: float) -> torch.Tensor:
    """
    Rotate hue by `hue_shift` (fraction of a full turn, in [-0.5, 0.5]) via a
    rotation in YIQ space, using only elementwise ops.

    torchvision's `adjust_hue` (RGB->HSV->RGB) deadlocks inside forked
    DataLoader workers once the parent process has initialised CUDA (observed
    on aarch64 / torch 2.9), so the colour jitter must not call it.
    """
    if hue_shift == 0.0:
        return img
    r, g, b = img[0], img[1], img[2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    i = 0.596 * r - 0.274 * g - 0.322 * b
    q = 0.211 * r - 0.523 * g + 0.312 * b
    theta = 2.0 * math.pi * float(hue_shift)
    c, s = math.cos(theta), math.sin(theta)
    i2 = c * i - s * q
    q2 = s * i + c * q
    r2 = y + 0.956 * i2 + 0.621 * q2
    g2 = y - 0.272 * i2 - 0.647 * q2
    b2 = y - 1.106 * i2 + 1.703 * q2
    return torch.stack([r2, g2, b2], dim=0).clamp(0.0, 1.0)


def _as_dict(val) -> Dict[str, Any]:
    if val is None:
        return {}
    if hasattr(val, "toDict"):
        return dict(val.toDict())
    if isinstance(val, dict):
        return dict(val)
    return {}


class TrainAugment:
    """Callable sample-dict augmentation. Construct via `TrainAugment.from_config`."""

    def __init__(
        self,
        hflip: float = 0.5,
        vflip: float = 0.0,
        color_jitter: Optional[Dict[str, float]] = None,
        random_resized_crop: Optional[Dict[str, Any]] = None,
    ):
        self.hflip = float(hflip or 0.0)
        self.vflip = float(vflip or 0.0)
        cj = color_jitter or {}
        self.cj_brightness = float(cj.get("BRIGHTNESS", 0.0) or 0.0)
        self.cj_contrast = float(cj.get("CONTRAST", 0.0) or 0.0)
        self.cj_saturation = float(cj.get("SATURATION", 0.0) or 0.0)
        self.cj_hue = float(cj.get("HUE", 0.0) or 0.0)
        self.cj_prob = float(cj.get("PROB", 0.8 if cj else 0.0))
        rrc = random_resized_crop or {}
        self.rrc_scale = tuple(rrc.get("SCALE", (1.0, 1.0)))
        self.rrc_ratio = tuple(rrc.get("RATIO", (0.8, 1.25)))
        self.rrc_prob = float(rrc.get("PROB", 0.5 if rrc else 0.0))

    # ------------------------------------------------------------------ config
    @classmethod
    def from_config(cls, aug_cfg) -> Optional["TrainAugment"]:
        """Build from an `AUGMENT` config block; returns None when disabled/empty."""
        cfg = _as_dict(aug_cfg)
        if not cfg or cfg.get("ENABLED", True) is False:
            return None
        return cls(
            hflip=cfg.get("HFLIP", 0.0),
            vflip=cfg.get("VFLIP", 0.0),
            color_jitter=_as_dict(cfg.get("COLOR_JITTER")),
            random_resized_crop=_as_dict(cfg.get("RANDOM_RESIZED_CROP")),
        )

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _image_like(t: Any, ref_hw: Sequence[int]) -> bool:
        return (
            torch.is_tensor(t)
            and t.dim() == 3
            and t.shape[-2] == ref_hw[0]
            and t.shape[-1] == ref_hw[1]
        )

    def _sample_crop(self, h: int, w: int):
        """RandomResizedCrop box (top, left, height, width) or None."""
        if self.rrc_prob <= 0.0 or random.random() >= self.rrc_prob:
            return None
        area = h * w
        log_ratio = (math.log(self.rrc_ratio[0]), math.log(self.rrc_ratio[1]))
        for _ in range(10):
            target_area = area * random.uniform(*self.rrc_scale)
            aspect = math.exp(random.uniform(*log_ratio))
            cw = int(round(math.sqrt(target_area * aspect)))
            ch = int(round(math.sqrt(target_area / aspect)))
            if 0 < cw <= w and 0 < ch <= h:
                top = random.randint(0, h - ch)
                left = random.randint(0, w - cw)
                return top, left, ch, cw
        return None

    @staticmethod
    def _crop_resize(t: torch.Tensor, box, out_hw, mode: str) -> torch.Tensor:
        top, left, ch, cw = box
        crop = t[:, top : top + ch, left : left + cw].unsqueeze(0)
        if mode == "nearest":
            out = F.interpolate(crop, size=tuple(out_hw), mode="nearest")
        else:
            out = F.interpolate(
                crop, size=tuple(out_hw), mode="bilinear", align_corners=False, antialias=True
            )
        return out.squeeze(0)

    # ------------------------------------------------------------------ call
    def __call__(self, sample: Dict[str, Any]) -> Dict[str, Any]:
        ref = sample.get("raw", sample.get("diffuse"))
        if not torch.is_tensor(ref) or ref.dim() != 3:
            return sample
        h, w = int(ref.shape[-2]), int(ref.shape[-1])

        do_h = self.hflip > 0.0 and random.random() < self.hflip
        do_v = self.vflip > 0.0 and random.random() < self.vflip
        box = self._sample_crop(h, w)

        # Photometric parameters are drawn once and shared by raw/diffuse so the
        # "clean" target and the input stay consistent.
        do_cj = self.cj_prob > 0.0 and random.random() < self.cj_prob
        if do_cj:
            b = random.uniform(max(0.0, 1 - self.cj_brightness), 1 + self.cj_brightness)
            c = random.uniform(max(0.0, 1 - self.cj_contrast), 1 + self.cj_contrast)
            s = random.uniform(max(0.0, 1 - self.cj_saturation), 1 + self.cj_saturation)
            hue = random.uniform(-self.cj_hue, self.cj_hue)

        for key, t in list(sample.items()):
            if not self._image_like(t, (h, w)):
                continue
            is_rgb = key in _RGB_KEYS
            is_geom = key in _GEOM_ONLY_KEYS
            if not (is_rgb or is_geom):
                continue
            is_mask = key in ("highlight_masks",)
            if box is not None:
                t = self._crop_resize(t, box, (h, w), "nearest" if is_mask else "bilinear")
            if do_h:
                t = torch.flip(t, dims=[-1])
            if do_v:
                t = torch.flip(t, dims=[-2])
            if is_rgb and do_cj and t.shape[0] == 3:
                t = TF.adjust_brightness(t, b)
                t = TF.adjust_contrast(t, c)
                t = TF.adjust_saturation(t, s)
                if self.cj_hue > 0:
                    t = adjust_hue_yiq(t, hue)
                t = t.clamp(0.0, 1.0)
            sample[key] = t
        return sample

    def __repr__(self) -> str:
        return (
            f"TrainAugment(hflip={self.hflip}, vflip={self.vflip}, "
            f"color_jitter=(b={self.cj_brightness}, c={self.cj_contrast}, "
            f"s={self.cj_saturation}, h={self.cj_hue}, p={self.cj_prob}), "
            f"rrc=(scale={self.rrc_scale}, ratio={self.rrc_ratio}, p={self.rrc_prob}))"
        )
