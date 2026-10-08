"""
Render a v1-vs-v2 synthetic-highlight preview grid.

Eyeball the supervision distribution before spending GPU hours:

    python preview_highlights.py --images DATA/datasets/SCANNET/train/rgb \
        --config config/train_v2.yaml --out preview.png --n 4

Columns: clean | v1 highlighted | v1 H | v2 highlighted | v2 H
(v1 = HighlightRender defaults on the same light positions; v2 = kwargs the
training loop would use at --epoch under --config, curriculum included).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.utils import make_grid, save_image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from highlight_render import HighlightRender  # noqa: E402
from utilities.config import load_and_process_config  # noqa: E402
from utilities.highlight_schedule import build_render_kwargs  # noqa: E402


def load_images(folder: Path, n: int, size: int, device) -> torch.Tensor:
    exts = {".jpg", ".jpeg", ".png"}
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)[:n]
    if not paths:
        raise FileNotFoundError(f"No images in {folder}")
    imgs = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        t = (
            torch.from_numpy(__import__("numpy").array(im)).float().permute(2, 0, 1)
            / 255.0
        )
        h, w = t.shape[-2:]
        s = size / min(h, w)
        t = F.interpolate(
            t[None],
            scale_factor=s,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )[0]
        h, w = t.shape[-2:]
        top, left = (h - size) // 2, (w - size) // 2
        imgs.append(t[:, top : top + size, left : left + size])
    return torch.stack(imgs).to(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--config", default="config/train_v2.yaml")
    ap.add_argument("--out", default="highlight_preview.png")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument(
        "--epoch",
        type=int,
        default=99,
        help="curriculum epoch to preview (99 = fully ramped)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=YAML",
        help="override a top-level config key for the v2 render, e.g. --set INTENSITY=[0.5,1.5]",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = load_and_process_config(args.config)
    import yaml as _yaml

    for kv in args.set:
        k, v = kv.split("=", 1)
        config[k.strip()] = _yaml.safe_load(v)
    rgb = load_images(args.images, args.n, args.size, device)
    B = rgb.shape[0]

    renderer = HighlightRender(
        geometry_model_name=config.get("MOGE_MODEL", "Ruicheng/moge-3-vitl"),
        height=args.size,
        width=args.size,
        geometry_resolution_level=int(config.get("MOGE_RESOLUTION_LEVEL", 4)),
        geometry_refine_steps=int(config.get("MOGE_REFINE_STEPS", 1)),
        geometry_use_fp16=bool(config.get("MOGE_USE_FP16", True)),
    ).to(device)

    torch.manual_seed(args.seed)
    light_pos = renderer.sample_light_source(
        dist_to_camera=config.LIGHT_DISTANCE_RANGE,
        left_right_angle=config.LIGHT_LEFT_RIGHT_ANGLE,
        above_below_angle=config.LIGHT_ABOVE_BELOW_ANGLE,
        batch_size=B,
        device=device,
    )

    geometry = renderer.compute_geometry(rgb)
    # v1: renderer defaults + the config's scalar roughness/intensity, white "over" composite.
    torch.manual_seed(args.seed)
    v1 = renderer(
        rgb=rgb,
        geometry=geometry,
        light_pos=light_pos,
        surface_roughness=config.SURFACE_ROUGHNESS,
        intensity=config.INTENSITY,
        return_dataset_highlights=False,
    )
    # v2: exactly what the training loop would pass at --epoch.
    kwargs, _, _ = build_render_kwargs(
        config, args.epoch, is_training=True, batch_idx=0
    )
    torch.manual_seed(args.seed)
    v2 = renderer(rgb=rgb, light_pos=light_pos, geometry=geometry, **kwargs)

    def gray(h):
        return h.expand(-1, 3, -1, -1)

    rows = []
    for i in range(B):
        rows += [
            rgb[i],
            v1["rgb_highlighted"][i],
            gray(v1["highlight"])[i],
            v2["rgb_highlighted"][i],
            gray(v2["highlight"])[i],
        ]
    grid = make_grid(
        torch.stack(rows).clamp(0, 1).cpu(), nrow=5, padding=4, pad_value=1.0
    )
    save_image(grid, args.out)
    nl = v2.get("n_lights")
    tint = v2.get("light_color")
    print(f"saved {args.out}")
    print(
        "v2 kwargs:",
        {k: v for k, v in kwargs.items() if k not in ("light_sampling_ranges",)},
    )
    if nl is not None:
        print("n_lights per sample:", nl.tolist())
    if tint is not None:
        print("light tints:", [[round(x, 3) for x in t] for t in tint.tolist()])


if __name__ == "__main__":
    main()
