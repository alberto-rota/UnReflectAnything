"""Real paired highlight benchmarks (SHIQ, PSD): evaluation only.

These are real photographs with a highlight-free ground truth, so they measure
what synthetic validation cannot: detection and removal of real highlights on
everyday objects. They are never training data: dataset/wrappers.py marks them
EVAL_ONLY, the dataset builder refuses them in DATASETS, and they do not enter
the validation loss that selects checkpoints. This module reads their test
splits directly (see scripts/prepare_eval_only.py for the layout).

Layout: $DATASET_DIR/EVAL_ONLY/<NAME>/test/{rgb,diffuse[,mask]}/<id>.png
SHIQ ships a highlight mask; for PSD it is derived from the pair.
"""

import os
import random
from glob import glob
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from metrics import psnr_metric, ssim_metric

ROOT = "$DATASET_DIR/EVAL_ONLY"


def list_pairs(name: str, split: str = "test") -> List[Tuple[str, str, Optional[str]]]:
    """(rgb, diffuse, mask or None) paths of a benchmark split, sorted by id."""
    base = os.path.join(os.path.expandvars(ROOT), name, split)
    out = []
    for rgb in sorted(glob(os.path.join(base, "rgb", "*.png"))):
        stem = os.path.basename(rgb)
        diffuse = os.path.join(base, "diffuse", stem)
        mask = os.path.join(base, "mask", stem)
        if os.path.exists(diffuse):
            out.append((rgb, diffuse, mask if os.path.exists(mask) else None))
    return out


def pick(pairs: list, n: int, seed: int = 0) -> list:
    """A fixed subset (same frames every epoch and every run)."""
    if not n or n >= len(pairs):
        return list(pairs)
    return sorted(random.Random(seed).sample(pairs, n))


def _read(path: str, mode: str = "RGB") -> torch.Tensor:
    a = np.asarray(Image.open(path).convert(mode), dtype=np.float32) / 255.0
    t = torch.from_numpy(a)
    return t.permute(2, 0, 1) if t.ndim == 3 else t[None]


def highlight_mask(rgb: torch.Tensor, diffuse: torch.Tensor, threshold: float) -> torch.Tensor:
    """Highlight pixels of a pair without a mask: rgb exceeds diffuse by ``threshold``."""
    return (rgb - diffuse).amax(-3, keepdim=True) > threshold


def model_size(h: int, w: int, short: int, multiple: int = 16) -> Tuple[int, int]:
    """Input size: short side ``short``, aspect kept, both sides a multiple of 16."""
    s = short / min(h, w)
    return (
        max(multiple, round(h * s / multiple) * multiple),
        max(multiple, round(w * s / multiple) * multiple),
    )


@torch.no_grad()
def evaluate(
    forward: Callable[[torch.Tensor], Dict[str, torch.Tensor]],
    pairs: list,
    threshold: float,
    size: int,
    device: torch.device,
    mask_threshold: float = 0.1,
    panels: int = 0,
) -> Tuple[Dict[str, float], List[torch.Tensor]]:
    """Run ``forward`` on each pair; metrics at the pair's own resolution.

    forward: rgb [1, 3, h, w] in [0, 1] (model size) -> {"diffuse", "highlight"}.
    The model runs at short side ``size``; its edit (output - input) is
    resized back and added to the original. Returns the mean metrics and up
    to ``panels`` panels
    (input | output | ground truth | detector | highlight mask).

    psnr / ssim: output vs ground truth; psnr_input: the input itself (the
    do-nothing baseline); psnr_mask / psnr_mask_input: the same inside the
    dilated highlight mask;
    precision / recall / f1 / ber: detector at ``threshold`` vs the mask.
    """
    sums: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    shown: List[torch.Tensor] = []

    def add(key, value):
        value = float(value)
        if np.isfinite(value):
            sums[key] = sums.get(key, 0.0) + value
            counts[key] = counts.get(key, 0) + 1

    for rgb_path, diffuse_path, mask_path in pairs:
        rgb = _read(rgb_path)[None].to(device)
        gt = _read(diffuse_path)[None].to(device)
        if gt.shape[-2:] != rgb.shape[-2:]:
            gt = F.interpolate(gt, size=rgb.shape[-2:], mode="area")
        if mask_path is not None:
            mask = _read(mask_path, "L")[None].to(device)
            mask = F.interpolate(mask, size=rgb.shape[-2:], mode="nearest") > 0.5
        else:
            mask = highlight_mask(rgb, gt, mask_threshold)
        h, w = rgb.shape[-2:]
        x = F.interpolate(rgb, size=model_size(h, w, size), mode="bicubic", align_corners=False).clamp(0, 1)
        out = forward(x)
        # The model's edit, applied at the pair's resolution: resampling the
        # whole output would cost PSNR the model is not responsible for.
        edit = F.interpolate(out["diffuse"].float() - x, size=(h, w), mode="area")
        y = (rgb + edit).clamp(0, 1)
        det = F.interpolate(out["highlight"].float()[:, :1], size=(h, w), mode="bilinear") >= threshold

        add("psnr", psnr_metric(y, gt, data_range=1.0))
        add("psnr_input", psnr_metric(rgb, gt, data_range=1.0))
        add("ssim", ssim_metric(y, gt, data_range=1.0))
        region = F.max_pool2d(mask.float(), 7, 1, 3)
        if region.sum() > 0:
            add("psnr_mask", psnr_metric(y, gt, mask=region, data_range=1.0))
            add("psnr_mask_input", psnr_metric(rgb, gt, mask=region, data_range=1.0))
        tp = (det & mask).sum().item()
        fp = (det & ~mask).sum().item()
        fn = (~det & mask).sum().item()
        tn = (~det & ~mask).sum().item()
        if tp + fn > 0:
            add("recall", tp / (tp + fn))
            add("ber", 100 * (1 - 0.5 * (tp / (tp + fn) + tn / max(1, tn + fp))))
        if tp + fp > 0:
            add("precision", tp / (tp + fp))
        if tp + fp + fn > 0:
            add("f1", 2 * tp / (2 * tp + fp + fn))
        add("detected", det.float().mean())
        add("mask", mask.float().mean())

        if len(shown) < panels:
            tile = lambda t: F.interpolate(t.float(), size=(h, w), mode="area")[0].expand(3, -1, -1).clamp(0, 1)
            shown.append(torch.cat([tile(rgb), tile(y), tile(gt), tile(det), tile(mask)], -1).cpu())

    return {k: sums[k] / counts[k] for k in sums}, shown
