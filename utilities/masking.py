"""Mask contracts shared by supervision and model inference.

Pixel/patch holes: True = replace. Pixel/patch supervision: True = valid target.
MAT converts holes to its internal True = known convention exactly once.
"""

import math

import torch
import torch.nn.functional as F


def inpaint_pixel_mask(score: torch.Tensor, threshold: float, dilation: int = 1):
    """Threshold and dilate a score map; boolean overrides are already resolved."""
    if score.dtype == torch.bool:
        return score
    kernel = max(1, int(dilation))
    kernel += kernel % 2 == 0
    return F.max_pool2d(score.float(), kernel, 1, kernel // 2) > threshold


def patch_masks(hole: torch.Tensor, pixel_valid: torch.Tensor, patch_size: int):
    """A hole uses ANY pooling; a trustworthy teacher requires ALL pixels valid.

    Pool the masks separately before intersecting. Pooling ``hole & valid``
    instead admits mixed patches containing an unknown dataset highlight.
    """
    if hole.shape != pixel_valid.shape or hole.ndim != 4 or hole.shape[1] != 1:
        raise ValueError("hole and pixel_valid must have the same [B, 1, H, W] shape")
    if any(size % patch_size for size in hole.shape[-2:]):
        raise ValueError("Mask dimensions must be divisible by the encoder patch size")
    patch_hole = F.max_pool2d(hole.float(), patch_size, patch_size).flatten(1).bool()
    invalid = ~pixel_valid.bool()
    patch_valid = (
        ~F.max_pool2d(invalid.float(), patch_size, patch_size).flatten(1).bool()
    )
    return patch_hole, patch_valid


def jepa_block_mask(
    batch: int,
    height: int,
    width: int,
    patch_size: int,
    prob: float = 0.5,
    num_blocks=(1, 4),
    block_scale=(0.02, 0.08),
    aspect=(0.5, 2.0),
    device=None,
    generator=None,
):
    """I-JEPA multi-block holes on the patch grid, returned at pixel resolution.

    Each sample receives blocks with probability ``prob``: ``num_blocks`` (int or
    inclusive [min, max]) rectangles, each covering ``block_scale`` of the grid
    with a log-uniform aspect ratio in ``aspect``. Blocks are patch-aligned, so
    every block token is fully missing.

    Returns:
        [B, 1, H, W] bool, True = extra hole.
    """
    if height % patch_size or width % patch_size:
        raise ValueError("Mask dimensions must be divisible by the encoder patch size")
    gh, gw = height // patch_size, width // patch_size
    lo_n, hi_n = (num_blocks, num_blocks) if isinstance(num_blocks, int) else num_blocks
    grid = torch.zeros(batch, gh, gw, dtype=torch.bool)

    def uniform(lo, hi):
        return lo + (hi - lo) * torch.rand((), generator=generator).item()

    for b in range(batch):
        if torch.rand((), generator=generator).item() >= prob:
            continue
        count = int(torch.randint(int(lo_n), int(hi_n) + 1, (), generator=generator))
        for _ in range(count):
            area = uniform(*block_scale) * gh * gw
            ratio = math.exp(uniform(math.log(aspect[0]), math.log(aspect[1])))
            bh = max(1, min(gh, int(round(math.sqrt(area * ratio)))))
            bw = max(1, min(gw, int(round(math.sqrt(area / ratio)))))
            top = int(torch.randint(0, gh - bh + 1, (), generator=generator))
            left = int(torch.randint(0, gw - bw + 1, (), generator=generator))
            grid[b, top : top + bh, left : left + bw] = True
    pixel = grid.repeat_interleave(patch_size, 1).repeat_interleave(patch_size, 2)
    return pixel.unsqueeze(1).to(device)


def check_jepa_block_masks(config, model):
    """JEPA block masks only teach completion if the inpainter cannot see the hole.

    Inpainters that observe the highlighted hole token (Prior fed the inverted
    mask, TokenInpainter_MATObserved) would see the clean block token and learn
    identity. Blocks also reach the model only through the training override.
    """
    if not (config.get("JEPA_BLOCK_MASKS", {}) or {}).get("ENABLED", False):
        return
    inpainter = getattr(model, "token_inpaint", None)
    if inpainter is None:
        raise ValueError("JEPA_BLOCK_MASKS needs a token inpainter")
    bases = {c.__name__ for c in type(inpainter).__mro__}
    observes_hole = "TokenInpainter_MATObserved" in bases or (
        "TokenInpainter_MAT" not in bases
        and not bool(config.get("INPAINT_FEED_RAW_MASK", False))
    )
    if observes_hole:
        raise ValueError(
            f"JEPA_BLOCK_MASKS with {type(inpainter).__name__} observing the hole token "
            "teaches identity. Use a raw-mask inpainter (MAT, or INPAINT_FEED_RAW_MASK: True)."
        )
    if not config.get("TRAIN_INPAINT_MASK_OVERRIDE", False):
        raise ValueError("JEPA_BLOCK_MASKS requires TRAIN_INPAINT_MASK_OVERRIDE: True")
