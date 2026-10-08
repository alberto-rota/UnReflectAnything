"""Measure *actual rendered* hole footprint under several physical lobe falloffs.

One MoGe+lighting render per batch; compositing is repeated with the SAME H and
photos, so changes in coverage are caused by the lobe crop rather than resampling.
"""

import random
import statistics
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from highlight_render import (
    HighlightRender,
    apply_highlight_falloff,
)
from utilities.masking import inpaint_pixel_mask, patch_masks


def main():
    torch.manual_seed(2026)
    files = sorted(Path("DATA/datasets/COCO/val2017").glob("*.jpg"))
    random.seed(2026)
    chosen = random.sample(files, 24)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    renderer = HighlightRender(height=448, width=448).to(device).eval()
    falloffs = (0.0, 0.35, 0.55, 0.70)
    coverages = {f: [] for f in falloffs}
    patches = {f: [] for f in falloffs}
    real_only = []
    for offset in range(0, len(chosen), 4):
        rgb = torch.stack(
            [
                to_tensor(Image.open(path).convert("RGB").resize((448, 448)))
                for path in chosen[offset : offset + 4]
            ]
        ).to(device)
        light = renderer.sample_light_source(
            dist_to_camera=[0, 1],
            left_right_angle=[0, 360],
            above_below_angle=[0, 360],
            batch_size=rgb.shape[0],
            device=device,
        )
        with torch.inference_mode():
            result = renderer(
                rgb=rgb,
                light_pos=light,
                surface_roughness=8,
                intensity=1.5,
                composite_mode="over",
                return_dataset_highlights=True,
                dataset_highlight_threshold=0.93,
                dataset_highlight_dilation=25,
                dataset_highlight_use_luminance=False,
            )
            h = result["highlight"]
            real = result["dataset_highlights_soft_mask"]
            real_only.extend((real > 0.2).float().mean(dim=(1, 2, 3)).tolist())
            valid = result["pixel_supervision_mask"]
            for f in falloffs:
                shaped = apply_highlight_falloff(h, f)
                input_rgb = renderer.update_rgb_with_highlight(
                    rgb, shaped, intensity=1.5, mode="over"
                )
                target = (
                    (input_rgb - rgb).abs().amax(dim=1, keepdim=True) + real
                ).clamp(0, 1)
                hole = inpaint_pixel_mask(target, 0.2, 1)
                pm, _ = patch_masks(hole, valid, 16)
                coverages[f].extend(hole.float().mean(dim=(1, 2, 3)).tolist())
                patches[f].extend(pm.float().mean(dim=1).tolist())
        print("processed", min(offset + 4, len(chosen)), "images", flush=True)

    print("real-only pixel support mean:", round(statistics.mean(real_only), 3))
    for f in falloffs:
        print(
            "falloff",
            f,
            "pixel mean/p90",
            round(statistics.mean(coverages[f]), 3),
            round(sorted(coverages[f])[int(0.9 * (len(chosen) - 1))], 3),
            "patch mean",
            round(statistics.mean(patches[f]), 3),
        )


if __name__ == "__main__":
    main()
