"""Adversarial fine-tuning of the core generator (core_generator.py).

A fully clipped core has no recoverable signal: any pixel loss there is
minimised by the mean of the plausible fills, which is the smooth blob the
earlier rounds produced. Following LaMa, the hole gets no per-pixel loss.
Instead it is graded by:

- ``CoreAdv``: non-saturating GAN loss on the hole patches, from a PatchGAN
  discriminator that sees the composite crop (LaMa: hole patches are fake,
  the rest real; R1 on real).
- ``CoreFM``: discriminator feature matching against the clean crop.
- ``CorePerceptual`` / ``CoreGram``: VGG perceptual and texture statistics in
  the core (``TextureLoss``).
- ``CoreLowFreq``: L1 between 8x average-pooled fill and clean image in the
  hole. It anchors colour and brightness (no glow or fringe tint carried in
  from the context) without asking for the exact texture.

All terms are computed on the generator's training crops (``core_crops``).
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from utilities.texture_losses import TextureLoss


class PatchDiscriminator(nn.Module):
    """pix2pixHD/LaMa N-layer PatchGAN; no normalisation (R1 keeps it smooth)."""

    def __init__(self, ndf: int = 64, n_layers: int = 4):
        super().__init__()
        blocks = [nn.Sequential(nn.Conv2d(3, ndf, 4, 2, 2), nn.LeakyReLU(0.2, True))]
        channels = ndf
        for n in range(1, n_layers):
            out = min(channels * 2, 512)
            blocks.append(nn.Sequential(nn.Conv2d(channels, out, 4, 2, 2), nn.LeakyReLU(0.2, True)))
            channels = out
        out = min(channels * 2, 512)
        blocks.append(nn.Sequential(nn.Conv2d(channels, out, 4, 1, 2), nn.LeakyReLU(0.2, True)))
        blocks.append(nn.Conv2d(out, 1, 4, 1, 2))
        self.blocks = nn.ModuleList(blocks)

    def forward(self, rgb: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """[B, 3, H, W] in [0, 1] -> logits [B, 1, h, w] and intermediate features."""
        x = rgb * 2 - 1
        features = []
        for block in self.blocks[:-1]:
            x = block(x)
            features.append(x)
        return self.blocks[-1](x), features


def _crops(t: torch.Tensor, crops: list) -> torch.Tensor:
    return torch.cat([t[i : i + 1, :, y0 : y0 + s, x0 : x0 + s] for i, y0, x0, s in crops])


class CoreGAN(nn.Module):
    """Generator losses and discriminator updates on the core generator's crops.

    The discriminator and its optimizer live here, outside the model: they are
    not part of the inference network or its checkpoint.
    """

    def __init__(
        self,
        weight_adv: float = 0.1,
        weight_fm: float = 1.0,
        weight_perceptual: float = 1.0,
        weight_gram: float = 0.5,
        weight_lowfreq: float = 1.0,
        lowfreq_pool: int = 8,
        r1: float = 0.001,
        lr: float = 1e-4,
        ndf: int = 64,
        mask_untrusted_real: bool = False,
    ):
        super().__init__()
        # Real crops show the photo, real highlights included: where the clean
        # target is untrusted, the real crop takes the (detached) fill instead,
        # so neither the discriminator nor feature matching asks for the
        # highlight back.
        self.mask_untrusted_real = bool(mask_untrusted_real)
        self.weight_adv = float(weight_adv)
        self.weight_fm = float(weight_fm)
        self.weight_perceptual = float(weight_perceptual)
        self.weight_gram = float(weight_gram)
        self.weight_lowfreq = float(weight_lowfreq)
        self.lowfreq_pool = int(lowfreq_pool)
        self.r1 = float(r1)
        self.discriminator = PatchDiscriminator(ndf)
        self.texture = TextureLoss(core_threshold=0.5, min_core=64)
        self.optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=float(lr))

    def batch(
        self,
        prediction: dict,
        ground_truth: dict,
        valid: Optional[torch.Tensor] = None,
    ) -> Optional[Dict[str, torch.Tensor]]:
        """Fake, real, hole, ramp and valid crops [N, C, s, s], or None without crops.

        ``valid`` [B, 1, H, W] marks pixels whose clean target is trustworthy
        (the supervision mask); the low-frequency and perceptual terms skip the rest.
        """
        crops = prediction.get("core_crops") or []
        if not crops:
            return None
        hole = prediction["core_hole"].float()
        if valid is None:
            valid = torch.ones_like(hole)
        real = ground_truth["diffuse"].float()
        if self.mask_untrusted_real:
            trusted = valid.float()
            real = real * trusted + prediction["diffuse"].float().detach() * (1 - trusted)
        return {
            "fake": _crops(prediction["diffuse"].float(), crops),
            "real": _crops(real, crops).detach(),
            "hole": _crops(hole, crops).detach(),
            "ramp": _crops(prediction["core_ramp"].float(), crops).detach(),
            "valid": _crops(valid.float(), crops).detach(),
        }

    def _mask_at(self, mask: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        return F.interpolate(mask, size=logits.shape[-2:], mode="area")

    def generator_losses(self, crops: dict) -> Dict[str, torch.Tensor]:
        fake, real, hole = crops["fake"], crops["real"], crops["hole"]
        self.discriminator.requires_grad_(False)
        with torch.autocast(device_type=fake.device.type, enabled=False):
            logits, fake_features = self.discriminator(fake)
            with torch.no_grad():
                _, real_features = self.discriminator(real)
        self.discriminator.requires_grad_(True)
        # Graded on hole patches only: the rest of the crop is the context,
        # which the discriminator is taught to call real anyway.
        mask = self._mask_at(hole, logits)
        adv = (F.softplus(-logits) * mask).sum() / mask.sum().clamp_min(1e-6)
        fm = torch.stack(
            [F.mse_loss(f, r) for f, r in zip(fake_features, real_features)]
        ).mean()
        valid = crops["valid"]
        texture = self.texture(fake, crops["ramp"], real, supervised=valid)
        p = self.lowfreq_pool
        pooled_hole = F.avg_pool2d(hole * valid, p)
        lowfreq = (
            (F.avg_pool2d(fake, p) - F.avg_pool2d(real, p)).abs() * pooled_hole
        ).sum() / (3 * pooled_hole.sum()).clamp_min(1.0)
        losses = {
            "CoreAdv": adv,
            "CoreFM": fm,
            "CorePerceptual": texture["TexturePerceptual"],
            "CoreGram": texture["TextureGram"],
            "CoreLowFreq": lowfreq,
        }
        losses["CoreTotal"] = (
            self.weight_adv * adv
            + self.weight_fm * fm
            + self.weight_perceptual * losses["CorePerceptual"]
            + self.weight_gram * losses["CoreGram"]
            + self.weight_lowfreq * lowfreq
        )
        return losses

    def discriminator_step(self, crops: dict) -> Dict[str, float]:
        """One update: real crops real, hole patches of the fake crops fake (the rest real)."""
        fake = crops["fake"].detach()
        real = crops["real"].detach().requires_grad_(self.r1 > 0)
        with torch.autocast(device_type=fake.device.type, enabled=False):
            real_logits, _ = self.discriminator(real)
            fake_logits, _ = self.discriminator(fake)
        mask = self._mask_at(crops["hole"], fake_logits)
        real_loss = F.softplus(-real_logits).mean()
        # Hole and context normalised apart: the hole is a small part of a
        # crop, and a plain mean lets "real everywhere" win.
        hole_sum = mask.sum().clamp_min(1e-6)
        context_sum = (1 - mask).sum().clamp_min(1e-6)
        fake_loss = (F.softplus(fake_logits) * mask).sum() / hole_sum + (
            F.softplus(-fake_logits) * (1 - mask)
        ).sum() / context_sum
        total = real_loss + fake_loss
        r1 = torch.zeros((), device=fake.device)
        if self.r1 > 0:
            (grad,) = torch.autograd.grad(real_logits.sum(), real, create_graph=True)
            r1 = grad.flatten(1).norm(2, dim=1).pow(2).mean()
            total = total + self.r1 * r1
        self.optimizer.zero_grad(set_to_none=True)
        total.backward()
        self.optimizer.step()
        with torch.no_grad():
            hole_logit = (fake_logits * mask).sum() / hole_sum
            return {
                "CoreD_real": real_loss.item(),
                "CoreD_fake": fake_loss.item(),
                "CoreD_R1": r1.item(),
                "CoreD_real_logit": real_logits.mean().item(),
                "CoreD_hole_logit": hole_logit.item(),
            }
