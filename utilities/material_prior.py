"""Per-pixel material prior for physically plausible synthetic highlights.

A dense material segmenter (DMS46, Upchurch & Niu, ECCV 2022) labels every
pixel with one of 46 materials. Each material carries a prior on whether its
surfaces are glossy enough to show a visible specular highlight, their GGX
roughness, their Fresnel F0 and whether they are metallic. Natural stone, fur,
foliage, fabric, soil, sky... get no highlight; ceramic, glass, metal, polished
stone, plastic, water... get sharp ones.

Weights: DATA/models/dms46/DMS46_v1.pt, from
https://docs-assets.developer.apple.com/ml-research/datasets/dms/dms46_v1.zip
(Apple sample-code license; DMS dataset CC-BY-NC 4.0).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_MATERIAL_MODEL = "DATA/models/dms46/DMS46_v1.pt"

# Output channel order of DMS46_v1 (taxonomy.json shortnames at the dms46 indices).
DMS46_CLASSES = (
    "hide", "bone", "brick", "cardboard", "carpet", "ceilingtile", "ceramic",
    "chalkboard", "clutter", "concrete", "cork", "engineeredstone", "fabric",
    "fire", "foliage", "food", "fur", "gemstone", "glass", "hair", "ice",
    "leather", "metal", "mirror", "paint", "paper", "photograph", "clearplastic",
    "plastic", "rubber", "sand", "skin", "sky", "snow", "soil", "stone",
    "polishedstone", "tile", "wallpaper", "water", "wax", "whiteboard", "wicker",
    "wood", "treewood", "asphalt",
)  # fmt: skip

# shortname: (P(glossy), roughness range when glossy, F0 range, metallic)
# P(glossy) is drawn once per material per image: a scene's tiles are either all
# glazed or all matte. Roughness is perceptual GGX roughness (alpha = r^2).
MATERIAL_BRDF: Dict[str, tuple] = {
    # Smooth dielectrics and metals: highlights are expected.
    "glass": (0.95, (0.02, 0.08), (0.04, 0.05), False),
    "mirror": (0.95, (0.02, 0.06), (0.85, 0.95), True),
    "metal": (0.70, (0.08, 0.32), (0.55, 0.95), True),
    "ceramic": (0.90, (0.05, 0.18), (0.04, 0.05), False),
    "polishedstone": (0.90, (0.05, 0.18), (0.04, 0.06), False),
    "engineeredstone": (0.80, (0.07, 0.22), (0.04, 0.06), False),
    "gemstone": (0.90, (0.02, 0.08), (0.05, 0.17), False),
    "clearplastic": (0.90, (0.04, 0.14), (0.04, 0.05), False),
    "plastic": (0.75, (0.08, 0.32), (0.04, 0.05), False),
    "whiteboard": (0.90, (0.06, 0.18), (0.04, 0.05), False),
    "water": (0.90, (0.02, 0.10), (0.02, 0.02), False),
    "ice": (0.80, (0.04, 0.18), (0.02, 0.02), False),
    "tile": (0.75, (0.07, 0.28), (0.04, 0.05), False),
    # Sometimes finished (varnish, enamel, gloss print), often matte.
    "wood": (0.50, (0.14, 0.38), (0.04, 0.05), False),
    "paint": (0.25, (0.14, 0.42), (0.04, 0.05), False),
    "photograph": (0.50, (0.08, 0.30), (0.04, 0.05), False),
    "leather": (0.60, (0.22, 0.42), (0.04, 0.05), False),
    "wax": (0.60, (0.18, 0.38), (0.04, 0.05), False),
    "rubber": (0.35, (0.28, 0.48), (0.04, 0.05), False),
    "food": (0.40, (0.14, 0.40), (0.04, 0.05), False),
    "skin": (0.35, (0.28, 0.45), (0.028, 0.028), False),
    "bone": (0.40, (0.18, 0.40), (0.04, 0.05), False),
    "hide": (0.25, (0.32, 0.48), (0.04, 0.05), False),
    "chalkboard": (0.15, (0.32, 0.48), (0.04, 0.05), False),
    "clutter": (0.25, (0.12, 0.40), (0.04, 0.05), False),
    "asphalt": (0.08, (0.15, 0.40), (0.04, 0.05), False),  # wet roads only
    "wallpaper": (0.05, (0.30, 0.48), (0.04, 0.05), False),
    # Rough, porous, fibrous or not a surface: no visible specular highlight.
    "stone": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "concrete": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "brick": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "sand": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "soil": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "snow": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "foliage": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "treewood": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "fur": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "hair": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "fabric": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "carpet": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "paper": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "cardboard": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "cork": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "ceilingtile": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "wicker": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "sky": (0.0, (0.5, 0.5), (0.04, 0.04), False),
    "fire": (0.0, (0.5, 0.5), (0.04, 0.04), False),
}
assert set(MATERIAL_BRDF) == set(DMS46_CLASSES)

# How strongly image detail reads as surface relief under a highlight (0 =
# optically smooth: glass, mirror, water, ceramic glaze, polished stone).
MATERIAL_BUMP = {
    "wood": 1.0, "leather": 1.0, "hide": 1.0, "food": 0.8, "rubber": 0.8,
    "paint": 0.7, "tile": 0.5, "plastic": 0.5, "metal": 0.5, "skin": 0.6,
    "wax": 0.5, "bone": 0.5, "clutter": 0.5, "engineeredstone": 0.4,
    "asphalt": 0.8, "wallpaper": 0.6, "chalkboard": 0.4, "photograph": 0.1,
}  # fmt: skip


def _table(device):
    rows = [MATERIAL_BRDF[name] for name in DMS46_CLASSES]
    p = torch.tensor([r[0] for r in rows], device=device)
    rough = torch.tensor([r[1] for r in rows], device=device)
    f0 = torch.tensor([r[2] for r in rows], device=device)
    metal = torch.tensor([float(r[3]) for r in rows], device=device)
    return p, rough, f0, metal


class MaterialPrior(nn.Module):
    """Frozen DMS46 segmenter returning per-pixel material probabilities."""

    def __init__(self, path: str = DEFAULT_MATERIAL_MODEL, short_side: int = 512):
        super().__init__()
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Material model not found at {path}. Download dms46_v1.zip from "
                "https://docs-assets.developer.apple.com/ml-research/datasets/dms/"
                " and unzip it into DATA/models/dms46/."
            )
        with warnings.catch_warnings():  # the weights ship as TorchScript
            warnings.simplefilter("ignore", FutureWarning)
            self.net = torch.jit.load(str(path), map_location="cpu").eval()
        for param in self.net.parameters():
            param.requires_grad_(False)
        self.short_side = int(short_side)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), False
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), False
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.net.eval()  # BatchNorm statistics are frozen
        return self

    @torch.no_grad()
    def forward(
        self, rgb: torch.Tensor, temperature: float = 1.0, native: bool = False
    ) -> torch.Tensor:
        """rgb [B,3,H,W] sRGB in [0,1] -> probabilities [B,46,H,W].

        native=True returns them at the network's ~512 px resolution instead:
        46 full-resolution channels cost more than the network itself.
        """
        h, w = rgb.shape[-2:]
        s = self.short_side / min(h, w)
        size = (max(32, round(h * s / 32) * 32), max(32, round(w * s / 32) * 32))
        x = F.interpolate(
            rgb.float(), size=size, mode="bilinear", align_corners=False, antialias=True
        )
        x = (x - self.mean) / self.std
        # bf16 halves the cost; argmax agrees with fp32 on 99.4% of pixels.
        with torch.autocast(
            device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda
        ):
            logits = self.net.decoder(self.net.encoder(x), size[0], size[1])
        if native:
            return (logits.float() / temperature).softmax(1)
        logits = F.interpolate(
            logits.float(), size=(h, w), mode="bilinear", align_corners=False
        )
        return (logits / temperature).softmax(1)


def sample_material_maps(
    probs: torch.Tensor,
    gloss_scale: float = 1.0,
    roughness_variation: float = 0.15,
    generator: Optional[torch.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """Draw one BRDF per material per image and splat it with the class probabilities.

    Returns spec_weight (0 = no highlight possible), roughness, f0 and metallic,
    each [B,1,H,W]. gloss_scale multiplies every P(glossy) (clamped to 1).
    """
    b, c, h, w = probs.shape
    device = probs.device
    p, rough, f0, metal = _table(device)

    def rand(*shape):
        return torch.rand(*shape, device=device, generator=generator)

    glossy = (rand(b, c) < (p * gloss_scale).clamp(0, 1)).float()
    bump = torch.tensor([MATERIAL_BUMP.get(n, 0.0) for n in DMS46_CLASSES], device=device)
    r = rough[:, 0] + (rough[:, 1] - rough[:, 0]) * rand(b, c)
    f = f0[:, 0] + (f0[:, 1] - f0[:, 0]) * rand(b, c)

    # One pass over the class axis for all four maps.
    per_class = torch.stack(
        (glossy, glossy * r, glossy * f, glossy * metal, glossy * bump.expand(b, c)), 1
    )
    weight, g_rough, g_f0, g_metal, g_bump = torch.einsum(
        "bkc,bchw->bkhw", per_class, probs
    ).split(1, dim=1)
    # Roughness only matters where the material is glossy; renormalize over the
    # glossy classes so a 50/50 glass/fabric pixel keeps glass roughness.
    rough_map = g_rough / weight.clamp_min(1e-4)
    rough_map = torch.where(weight > 1e-4, rough_map, torch.full_like(rough_map, 0.5))
    if roughness_variation > 0:
        # Coherent low-frequency wear/polish variation within a surface.
        noise = F.interpolate(
            rand(b, 1, max(2, h // 48), max(2, w // 48)),
            size=(h, w), mode="bicubic", align_corners=False,
        ).clamp(0, 1)  # fmt: skip
        rough_map = rough_map * (1 + roughness_variation * (2 * noise - 1))
    # Softmax tails leave ~1% glossiness on every pixel; exposure is normalized
    # to the peak, so a light aimed there would blow a faint tail up into a
    # highlight on fur or stone. Keep only confident glossy pixels, with a soft
    # border so highlights still fade across material edges.
    t = ((weight - 0.3) / 0.4).clamp(0, 1)
    return dict(
        spec_weight=t * t * (3 - 2 * t),
        roughness=rough_map.clamp(0.02, 1),
        f0=(g_f0 / weight.clamp_min(1e-4)).clamp(0.02, 0.95),
        metallic=(g_metal / weight.clamp_min(1e-4)).clamp(0, 1),
        bump=(g_bump / weight.clamp_min(1e-4)).clamp(0, 1),
        material=probs.argmax(1, keepdim=True),
        class_glossy=glossy,
        class_roughness=r,
    )


def _components(mask: torch.Tensor) -> torch.Tensor:
    """8-connected labels of a small [B,1,h,w] bool mask (0 = background).

    OpenCV on the CPU: on a ~128 px grid this is microseconds, where GPU label
    propagation needs hundreds of max-pool iterations.
    """
    m = mask[:, 0].to(torch.uint8).cpu().numpy()
    labels = [cv2.connectedComponents(x, connectivity=8)[1] for x in m]
    return torch.from_numpy(np.stack(labels)).to(mask.device).long().unsqueeze(1)


def fill_transparent(
    maps: Dict[str, torch.Tensor], probs: torch.Tensor, max_hole: float = 0.03
) -> torch.Tensor:
    """Make glass/water/mirror panes glossy as a whole.

    The segmenter labels what is seen through glass (fish in an aquarium, trees
    behind a window) as its own material, which would punch holes in a
    highlight that physically lies on the pane in front. Non-pane regions that
    are fully enclosed (they do not reach the image border) and small (below
    max_hole of the frame) are holes in a pane and get the pane's BRDF; a
    person standing in front of the glass reaches the floor and stays as is.
    Returns (pane mask, filled holes), both [B,1,H,W] float; updates maps in place.
    """
    glass = DMS46_CLASSES.index("glass")
    t = class_probability(probs, TRANSPARENT_OR_MIRROR)
    hard = t > 0.5
    if not bool(hard.any()):
        return t, torch.zeros_like(t)
    b, _, h, w = t.shape
    down = max(1, min(h, w) // 112)  # components on a ~112 px grid
    small = F.max_pool2d((~hard).float(), down) > 0.5 if down > 1 else ~hard
    sh, sw = small.shape[-2:]
    lab = _components(small)
    flat = lab.flatten(1)  # [B,hw]
    n_lab = sh * sw + 1
    area = torch.zeros(b, n_lab, device=t.device).scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.float32))
    border = torch.zeros_like(lab, dtype=torch.bool)
    border[..., 0, :] = border[..., -1, :] = True
    border[..., :, 0] = border[..., :, -1] = True
    touches = torch.zeros(b, n_lab, device=t.device).scatter_add_(1, flat, border.flatten(1).float()) > 0
    is_hole = (~touches) & (area < max_hole * sh * sw) & (area > 0)
    is_hole[:, 0] = False
    hole_small = is_hole.gather(1, flat).view(b, 1, sh, sw).float()
    filled = F.interpolate(hole_small, size=(h, w), mode="nearest") * (~hard).float()
    pane_glossy = maps["class_glossy"][:, glass].view(-1, 1, 1, 1)
    pane_rough = maps["class_roughness"][:, glass].view(-1, 1, 1, 1)
    add = filled * pane_glossy
    maps["roughness"] = torch.where(add > 0.5, pane_rough.expand_as(add), maps["roughness"])
    maps["f0"] = torch.where(add > 0.5, torch.full_like(add, 0.04), maps["f0"])
    maps["metallic"] = maps["metallic"] * (1 - add)
    maps["bump"] = maps["bump"] * (1 - add)
    maps["spec_weight"] = torch.maximum(maps["spec_weight"], add)
    return torch.maximum(t, filled), filled


def upsample_maps(maps: Dict[str, torch.Tensor], size) -> Dict[str, torch.Tensor]:
    """Resize per-pixel material maps (bilinear; nearest for the class index)."""
    out = {}
    for k, v in maps.items():
        if v.ndim != 4 or tuple(v.shape[-2:]) == tuple(size):
            out[k] = v
        elif v.dtype in (torch.long, torch.int64, torch.int32, torch.bool):
            out[k] = F.interpolate(v.float(), size=size, mode="nearest").to(v.dtype)
        else:
            out[k] = F.interpolate(v, size=size, mode="bilinear", align_corners=False)
    return out


def gloss_probability(probs: torch.Tensor) -> torch.Tensor:
    """Expected P(glossy) [B,1,H,W] from class probabilities, without the per-image draw.

    Near 0 on materials that cannot hold a visible highlight (fabric, paper,
    sky, stone, foliage...), so a bright pixel there is not a specular one.
    """
    p = _table(probs.device)[0]
    return torch.einsum("c,bchw->bhw", p, probs).unsqueeze(1)


TRANSPARENT_OR_MIRROR = ("glass", "clearplastic", "water", "mirror", "ice")


def class_probability(probs: torch.Tensor, names) -> torch.Tensor:
    """Summed probability [B,1,H,W] of the given material classes."""
    idx = [DMS46_CLASSES.index(n) for n in names]
    return probs[:, idx].sum(1, keepdim=True)


def material_names(index: torch.Tensor):
    return [DMS46_CLASSES[int(i)] for i in index.flatten().tolist()]
