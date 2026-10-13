"""Labels for the specular highlights already in a photo (no clean target).

Training renders synthetic highlights on top of photos that have their own.
Those real highlights used to be left out of every loss, so the detector only
ever saw the renderer's highlights as positives and learned that signature:
on unmodified frames it marks almost none of the real ones. These labels give
the real highlights back to training as detector positives and repair holes;
their fill is graded without a target (ring brightness bound, a radiance floor).

A real highlight here is a bright, near-white spot that is markedly brighter
than its surroundings, inside a lit neighbourhood (not white text on a black
overlay) and not part of a large white area (paper, sky, overexposure). On
everyday photos, where white objects are common, it must also lie on a
material that can shine (the DMS46 gloss prior), when that prior is given.
"""

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

_LUMA = (0.299, 0.587, 0.114)


def _luma(rgb: torch.Tensor) -> torch.Tensor:
    w = rgb.new_tensor(_LUMA).view(1, 3, 1, 1)
    return (rgb * w).sum(1, keepdim=True)


def _box(x: torch.Tensor, k: int) -> torch.Tensor:
    k = int(k) | 1
    return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)


def _grow(mask: torch.Tensor, px: int) -> torch.Tensor:
    if px <= 0:
        return mask
    return F.max_pool2d(mask.float(), 2 * px + 1, 1, px) > 0


def real_highlight_labels(
    rgb: torch.Tensor,
    surgical: Optional[torch.Tensor],
    cfg: dict,
    gloss: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Real specular highlights of ``rgb`` and the bright pixels left unlabelled.

    Args:
        rgb: [B, 3, H, W] photo in [0, 1] (before synthetic highlights).
        surgical: [B] bool endoscopic rows, or None (all everyday).
        cfg: ``REAL_HIGHLIGHTS`` options (see config/train_v2_r10.yaml).
        gloss: [B, 1, H, W] gloss prior in [0, 1] (everyday rows), or None.

    Returns:
        positive [B, 1, H, W] bool: highlight pixels, grown by GROW px.
        unsure [B, 1, H, W] bool: other bright near-white pixels, grown by
            UNSURE_GROW px; they have no trustworthy target either way.
    """
    rgb = rgb.float().clamp(0, 1)
    b = rgb.shape[0]
    if surgical is None:
        surgical = torch.zeros(b, dtype=torch.bool, device=rgb.device)
    surg = surgical.view(b, 1, 1, 1).bool()

    peak = rgb.amax(1, keepdim=True)
    chroma = (peak - rgb.amin(1, keepdim=True)) / peak.clamp_min(1e-3)
    luma = _luma(rgb)
    # White top-hat: brighter than the surroundings on every side and smaller
    # than the window. The edge of a large bright area (sky, wall, paper)
    # survives the opening, so it scores ~0 there.
    k = int(cfg.get("SPOT_SIZE", 31)) | 1
    opened = F.max_pool2d(-F.max_pool2d(-luma, k, 1, k // 2), k, 1, k // 2)
    spot = luma - opened
    min_contrast = torch.where(
        surg,
        torch.full_like(spot, float(cfg.get("MIN_CONTRAST", 0.15))),
        torch.full_like(spot, float(cfg.get("MIN_CONTRAST_EVERYDAY", 0.25))),
    )
    bright = (peak >= float(cfg.get("MIN_PEAK", 0.9))) & (
        chroma <= float(cfg.get("MAX_CHROMA", 0.3))
    )
    candidate = bright & (spot >= min_contrast)
    # Lit surroundings: white text or UI on a black overlay is not a highlight.
    dark = _box((luma < float(cfg.get("DARK_LUMA", 0.05))).float(), int(cfg.get("DARK_WINDOW", 41)))
    candidate = candidate & (dark <= float(cfg.get("MAX_DARK", 0.25)))
    # Endoscopy: a specular sits on coloured tissue; overlay text and grey
    # instruments have a colourless neighbourhood.
    colour = _box(rgb.amax(1, keepdim=True) - rgb.amin(1, keepdim=True), int(cfg.get("RING", 21)))
    candidate = candidate & (~surg | (colour >= float(cfg.get("RING_MIN_COLOUR", 0.1))))
    # Part of a large white area (paper, sky, blown-out region): not a spot.
    density = _box(bright.float(), int(cfg.get("DENSITY_WINDOW", 31)))
    candidate = candidate & (density <= float(cfg.get("MAX_DENSITY", 0.6)))
    if gloss is not None and float(cfg.get("MIN_GLOSS", 0.0)) > 0:
        g = gloss.float()
        if g.shape[-2:] != rgb.shape[-2:]:
            g = F.interpolate(g, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
        glossy = _grow(g >= float(cfg.get("MIN_GLOSS", 0.0)), int(cfg.get("GLOSS_GROW", 4)))
        candidate = candidate & (surg | glossy)
    # An image that is mostly "highlight" is overexposed: label nothing there.
    area = candidate.float().mean((1, 2, 3), keepdim=True)
    candidate = candidate & (area <= float(cfg.get("MAX_AREA", 0.05)))

    if not bool(cfg.get("EVERYDAY", True)):
        candidate = candidate & surg
    positive = _grow(candidate, int(cfg.get("GROW", 2)))
    # Near misses (a bright spot that failed one test) may still be highlights.
    loose = (
        (peak >= float(cfg.get("UNSURE_PEAK", 0.85)))
        & (chroma <= 0.4)
        & (spot >= 0.5 * min_contrast)
    )
    if not bool(cfg.get("EVERYDAY", True)):
        loose = loose & surg
    unsure = _grow(loose, int(cfg.get("UNSURE_GROW", 5))) & ~positive
    return positive, unsure


def real_highlight_scores(
    rgb: torch.Tensor,
    output: torch.Tensor,
    detector: torch.Tensor,
    positive: torch.Tensor,
    threshold: float,
) -> dict:
    """Detection and removal on a photo's own highlights (no target).

    recall: share of labelled pixels the detector marks; removed: share of
    their excess brightness (over the neighbourhood) the output takes away;
    changed: mean absolute change outside highlights (should stay ~0).
    """
    luma, out_luma = _luma(rgb.float()), _luma(output.float())
    excess = (luma - _box(luma, 41)).clamp_min(0) * positive
    det = detector.float()
    if det.shape[-2:] != rgb.shape[-2:]:
        det = F.interpolate(det, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
    n = positive.sum().clamp_min(1)
    outside = ~_grow(positive, 9)
    return {
        "recall": ((det >= threshold) & positive).sum() / n,
        "removed": ((luma - out_luma).clamp_min(0) * excess.gt(0)).sum()
        / excess.sum().clamp_min(1e-6),
        "changed": ((output.float() - rgb.float()).abs().mean(1, keepdim=True) * outside).sum()
        / outside.sum().clamp_min(1),
        "pixels": positive.float().mean(),
    }


def dim_highlight_band(rgb: torch.Tensor, gloss: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Pixels that may be a real highlight too dim for DATASET_HIGHLIGHT_THRESHOLD.

    Training leaves photo pixels brighter than the threshold unsupervised and
    supervises everything else as clean, which teaches the detector that a
    real highlight below it (most of them on everyday objects: about half of
    SHIQ's highlight pixels, nearly all of PSD's) is not one. This band marks
    the likely ones so they get no label either: a spot brighter than its
    surroundings (white top-hat >= SPOT_CONTRAST over SPOT_SIZE px) on a
    material that can shine (gloss prior >= MIN_GLOSS), optionally WHITER
    than its neighbourhood (a highlight desaturates the surface colour).

    Args:
        rgb: [B, 3, H, W] photo in [0, 1]. gloss: [B, 1, H, W] gloss prior.
        cfg: ``DATASET_HIGHLIGHT_UNSURE`` options.

    Returns:
        [B, 1, H, W] bool, grown by GROW px.
    """
    rgb = rgb.float().clamp(0, 1)
    luma = _luma(rgb)
    k = int(cfg.get("SPOT_SIZE", 31)) | 1
    opened = F.max_pool2d(-F.max_pool2d(-luma, k, 1, k // 2), k, 1, k // 2)
    band = (luma - opened) >= float(cfg.get("SPOT_CONTRAST", 0.08))
    g = gloss.float()
    if g.shape[-2:] != rgb.shape[-2:]:
        g = F.interpolate(g, size=rgb.shape[-2:], mode="bilinear", align_corners=False)
    band = band & (g >= float(cfg.get("MIN_GLOSS", 0.0)))
    if bool(cfg.get("WHITER", False)):
        peak = rgb.amax(1, keepdim=True)
        chroma = (peak - rgb.amin(1, keepdim=True)) / peak.clamp_min(1e-3)
        band = band & (chroma <= _box(chroma, k) - float(cfg.get("WHITER_MARGIN", 0.02)))
    return _grow(band, int(cfg.get("GROW", 4)))
