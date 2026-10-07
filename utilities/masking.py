"""Mask contracts shared by supervision and model inference.

Pixel/patch holes: True = replace. Pixel/patch supervision: True = valid target.
MAT converts holes to its internal True = known convention exactly once.
"""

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
