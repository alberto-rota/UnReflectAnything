"""Texture losses for the inpainted highlight core.

Pixel L1, SSIM and gradient L1 are minimised, inside a clipped core whose
texture phase is unknowable, by the average of the plausible textures: a flat
blob. These terms grade texture by frozen VGG16 features instead:

- ``TexturePerceptual``: channel-normalised feature distance to the clean
  target inside the core (LPIPS-style, unweighted), relu1_2..relu3_3.
- ``TextureGram``: Gram-matrix (texture statistics) distance to the clean
  target in the core. Independent of where the texture's features sit, so
  any texture of the right kind satisfies it.
- ``TextureContinuation``: Gram distance between the core and the ring of
  visible surroundings in the model's own output (target detached). It needs
  no clean target, and it is the term that asks the core to continue the
  texture around it.

Each image is cropped to its core and ring before the VGG pass, so the
cost scales with the highlight area, not the image size.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# relu1_2, relu2_2, relu3_3 of torchvision's vgg16.features
_VGG_TAPS = (3, 8, 15)
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class VGGTaps(nn.Module):
    """Frozen VGG16 features at relu1_2, relu2_2 and relu3_3."""

    def __init__(self):
        super().__init__()
        import torchvision

        weights = torchvision.models.VGG16_Weights.IMAGENET1K_V1
        layers = torchvision.models.vgg16(weights=weights).features[: _VGG_TAPS[-1] + 1]
        self.layers = layers.eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1))

    def train(self, mode: bool = True):
        return super().train(False)  # always frozen, never dropout/BN updates

    def forward(self, rgb: torch.Tensor) -> list[torch.Tensor]:
        """[B, 3, H, W] in [0, 1] -> feature maps at 1, 1/2 and 1/4 resolution."""
        x = (rgb - self.mean) / self.std
        taps = []
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if index in _VGG_TAPS:
                taps.append(x.float())
        return taps


def _area(mask: torch.Tensor, size) -> torch.Tensor:
    return F.interpolate(mask, size=size, mode="area")


def _gram(features: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Weighted Gram matrix [C, C] of [C, h, w] features over weight [1, h, w]."""
    c = features.shape[0]
    f = (features * weight.sqrt()).reshape(c, -1)
    return f @ f.t() / weight.sum().clamp_min(1.0)


def _gram_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Relative L1 between Gram matrices; scale-free across VGG levels."""
    return (a - b).abs().sum() / b.abs().sum().clamp_min(1e-6)


class TextureLoss(nn.Module):
    """Perceptual, Gram and continuation losses in the inpainted core.

    Args:
        core_threshold: inpaint weight above which a pixel is core.
        ring: width (px) of the visible ring the continuation term reads.
        ring_gap: px between the core and the ring (skips the blend band).
        min_core: core pixels an image needs to be graded.
        max_side: crops larger than this are area-downsampled to it before
            the VGG pass (bounds memory for very large cores).
    """

    def __init__(
        self,
        core_threshold: float = 0.5,
        ring: int = 24,
        ring_gap: int = 6,
        min_core: int = 64,
        max_side: int = 512,
    ):
        super().__init__()
        self.max_side = int(max_side)
        self.core_threshold = float(core_threshold)
        self.ring = int(ring)
        self.ring_gap = int(ring_gap)
        self.min_core = int(min_core)
        # Built lazily; held in a list so it is no submodule (no state_dict,
        # no optimizer parameters, no checkpoint bytes).
        self._vgg_holder: list[VGGTaps] = []

    def _features(self, rgb: torch.Tensor) -> list[torch.Tensor]:
        if not self._vgg_holder:
            self._vgg_holder.append(VGGTaps())
        vgg = self._vgg_holder[0]
        if vgg.mean.device != rgb.device:
            vgg = self._vgg_holder[0] = vgg.to(rgb.device)
        with torch.autocast(device_type=rgb.device.type, dtype=torch.bfloat16):
            return vgg(rgb)

    def _crop(self, core: torch.Tensor):
        """Bounding box (y0, y1, x0, x1) of core + ring, padded, multiple of 4."""
        ys, xs = torch.nonzero(core[0] > 0.5, as_tuple=True)
        pad = self.ring + self.ring_gap + 8
        h, w = core.shape[-2:]
        y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + 1 + pad)
        x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + 1 + pad)
        y1 = min(h, y0 + max(16, (y1 - y0 + 3) // 4 * 4))
        x1 = min(w, x0 + max(16, (x1 - x0 + 3) // 4 * 4))
        return y0, y1, x0, x1

    def forward(
        self,
        pred: torch.Tensor,
        inpaint_weight: torch.Tensor,
        target: Optional[torch.Tensor] = None,
        supervised: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            pred: [B, 3, H, W] composite diffuse in [0, 1].
            inpaint_weight: [B, 1, H, W] composite weight of the inpainted fill.
            target: [B, 3, H, W] clean image, or None (continuation only).
            supervised: [B, 1, H, W] pixels with a valid clean target.

        Returns:
            Dict with ``TexturePerceptual``, ``TextureGram``,
            ``TextureContinuation`` (scalars; zero when no image has a core).
        """
        zero = pred.new_zeros((), dtype=torch.float32)
        out = {"TexturePerceptual": zero, "TextureGram": zero, "TextureContinuation": zero}
        weight = inpaint_weight.detach().float()
        if weight.shape[-2:] != pred.shape[-2:]:
            weight = F.interpolate(weight, size=pred.shape[-2:], mode="bilinear")
        core_all = (weight > self.core_threshold).float()  # [B, 1, H, W]
        sums = {key: [] for key in out}
        for b in range(pred.shape[0]):
            core = core_all[b]
            if core.sum() < self.min_core:
                continue
            y0, y1, x0, x1 = self._crop(core)
            core = core[:, y0:y1, x0:x1]
            near = F.max_pool2d(core[None], 2 * self.ring_gap + 1, 1, self.ring_gap)[0]
            far = F.max_pool2d(
                core[None],
                2 * (self.ring_gap + self.ring) + 1,
                1,
                self.ring_gap + self.ring,
            )[0]
            # Visible surroundings: outside the gap, not themselves repaired.
            ring = (far - near).clamp(0, 1) * (weight[b, :, y0:y1, x0:x1] < 0.05).float()
            images = [pred[b : b + 1, :3, y0:y1, x0:x1]]
            graded = None
            if target is not None:
                graded = core
                if supervised is not None:
                    graded = core * supervised[b, :, y0:y1, x0:x1].float()
                if graded.sum() >= self.min_core:
                    images.append(target[b : b + 1, :3, y0:y1, x0:x1].detach())
                else:
                    graded = None
            longest = max(y1 - y0, x1 - x0)
            if longest > self.max_side:
                size = (
                    max(16, (y1 - y0) * self.max_side // longest),
                    max(16, (x1 - x0) * self.max_side // longest),
                )
                images = [F.interpolate(im, size=size, mode="area") for im in images]
                core = _area(core[None], size)[0]
                ring = _area(ring[None], size)[0]
                if graded is not None:
                    graded = _area(graded[None], size)[0]
            taps = self._features(torch.cat(images, dim=0))
            perceptual, gram, continuation = [], [], []
            for tap in taps:
                size = tap.shape[-2:]
                core_l = _area(core[None], size)[0]
                ring_l = _area(ring[None], size)[0]
                fp = tap[0]
                if graded is not None:
                    graded_l = _area(graded[None], size)[0]
                    ft = tap[1]
                    distance = (
                        F.normalize(fp, dim=0, eps=1e-6) - F.normalize(ft, dim=0, eps=1e-6)
                    ).pow(2).sum(0, keepdim=True)  # [1, h, w]
                    perceptual.append(
                        (distance * graded_l).sum() / graded_l.sum().clamp_min(1e-6)
                    )
                    gram.append(_gram_distance(_gram(fp, graded_l), _gram(ft, graded_l)))
                if ring_l.sum() >= 4 and core_l.sum() >= 1:
                    continuation.append(
                        _gram_distance(_gram(fp, core_l), _gram(fp.detach(), ring_l))
                    )
            if perceptual:
                sums["TexturePerceptual"].append(torch.stack(perceptual).mean())
                sums["TextureGram"].append(torch.stack(gram).mean())
            if continuation:
                sums["TextureContinuation"].append(torch.stack(continuation).mean())
        for key, values in sums.items():
            if values:
                out[key] = torch.stack(values).mean()
        return out


def texture_ratio(
    pred: torch.Tensor,
    target: torch.Tensor,
    core: torch.Tensor,
    min_pixels: int = 150,
    sigma: float = 2.0,
) -> Optional[float]:
    """High-frequency energy of ``pred`` over ``target`` inside ``core``.

    Luminance minus a Gaussian blur (sigma 2 px) is the texture band; the
    ratio of its standard deviations is 1 for matching texture and 0 for a
    flat fill. Images with fewer than ``min_pixels`` core pixels are skipped;
    returns the mean over the rest, or None.

    Args:
        pred, target: [B, 3, H, W] in [0, 1].
        core: [B, 1, H, W] boolean or {0, 1} mask.
    """
    radius = int(3 * sigma)
    coords = torch.arange(-radius, radius + 1, device=pred.device, dtype=torch.float32)
    kernel = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()

    def high_pass(rgb):
        lum = rgb.float().mean(1, keepdim=True)
        blur = F.conv2d(F.pad(lum, (radius, radius, 0, 0), mode="reflect"), kernel.view(1, 1, 1, -1))
        blur = F.conv2d(F.pad(blur, (0, 0, radius, radius), mode="reflect"), kernel.view(1, 1, -1, 1))
        return lum - blur

    hp_pred, hp_target = high_pass(pred), high_pass(target)
    ratios = []
    for b in range(pred.shape[0]):
        m = core[b, 0] > 0.5
        if int(m.sum()) < min_pixels:
            continue
        energy_target = hp_target[b, 0][m].std()
        if energy_target < 1e-3:  # flat surface: nothing to continue
            continue
        ratios.append(float(hp_pred[b, 0][m].std() / energy_target))
    return sum(ratios) / len(ratios) if ratios else None
