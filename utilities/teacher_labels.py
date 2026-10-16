"""Compact highlight labels from a soft teacher map (TEACHER_LABELS.RULE: compact).

The Marigold residual score is broad on real photos: at the r11a rule
(score >= 0.15, luma >= 0.3) whole windows, sky, snow, painted walls, leather
sofas and tabletops became positives, and the radiance head learned to
subtract light from them. A specular highlight is small and brighter than its
surroundings, so a positive must be:

- teacher-scored (score >= pos_threshold) and bright (luma >= pos_min_luma);
- locally contrasted: luma exceeds its surround (box mean over
  ``context_frac`` of the short side) by ``min_contrast``;
- compact: not part of a region that survives a morphological opening with a
  window of ``max_width_frac`` of the short side (windows, sky, tabletops do).

Large bright regions removed by that opening are returned as ``large``: the
caller supervises them as clean, so nothing teaches light to be subtracted
there. ``unsure`` (no loss) is the remaining teacher-scored area, grown.
All masks are [B, 1, H, W] bool.
"""

from typing import Dict

import torch
import torch.nn.functional as F


def _odd(n: float) -> int:
    return max(3, int(round(n)) | 1)


def _open(mask: torch.Tensor, k: int) -> torch.Tensor:
    """Binary opening (erode then dilate) with a k x k square."""
    m = mask.float()
    eroded = -F.max_pool2d(-m, k, 1, k // 2)
    return F.max_pool2d(eroded, k, 1, k // 2) > 0.5


def compact_teacher_labels(
    score: torch.Tensor,
    luma: torch.Tensor,
    pos_threshold: float = 0.25,
    pos_min_luma: float = 0.6,
    min_contrast: float = 0.12,
    context_frac: float = 0.12,
    max_width_frac: float = 0.06,
    unsure_threshold: float = 0.15,
    unsure_grow: int = 4,
    large_threshold: float = 0.1,
) -> Dict[str, torch.Tensor]:
    """{"positive", "unsure", "large"} from score / luma [B, 1, H, W] in [0, 1]."""
    short = min(score.shape[-2:])
    ctx = _odd(context_frac * short)
    width = _odd(max_width_frac * short)
    surround = F.avg_pool2d(luma, ctx, 1, ctx // 2, count_include_pad=False)
    contrast = luma - surround
    scored = score >= large_threshold
    # Regions wider than ``width`` in every direction: windows, sky, tables.
    large = _open(scored & (luma >= pos_min_luma), width)
    large = F.max_pool2d(large.float(), 5, 1, 2) > 0  # cover the opening's rim
    positive = (
        (score >= pos_threshold)
        & (luma >= pos_min_luma)
        & (contrast >= min_contrast)
        & ~large
    )
    unsure = (score >= unsure_threshold) & ~large & ~positive
    if unsure_grow > 0:
        unsure = F.max_pool2d(unsure.float(), 2 * unsure_grow + 1, 1, unsure_grow) > 0
    unsure = unsure & ~large & ~positive
    return {"positive": positive, "unsure": unsure, "large": large}
