"""Token fill (MAT + diffuse decoder) vs LaMa-only fill, same weights, no training.

    python scripts/compare_fill.py <config.yaml> <weights.pt> <out_dir> [--ema] \\
        [--datasets CHOLECSEG8K,HYPERKVASIR,ENDOVIS18,COCO,ADE20K] [--n 40] [--fill-threshold 0.5]

Held-out validation frames get the frozen validation highlights the training
renderer draws (same seeds as Validation/*), so the clean frame is the target.
Both fills run on the same input; scores per dataset group (surgical /
everyday): PSNR on the whole frame, inside the rendered highlight (score >
INPAINT_MASK_THRESHOLD, dilated) and on its clipped core (input >= 0.98 there),
plus forward time. Panels: input | tokens | lama | clean.
"""

import argparse
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from highlight_render import HighlightRender
from inference_model import load_inference_model
from metrics import psnr_metric
from utilities.config import create_datasets_from_config
from utilities.highlight_schedule import build_render_kwargs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("weights")
    p.add_argument("out")
    p.add_argument("--ema", action="store_true")
    p.add_argument("--datasets", default="CHOLECSEG8K,HYPERKVASIR,ENDOVIS18,COCO,ADE20K")
    p.add_argument("--n", type=int, default=40, help="frames per dataset")
    p.add_argument("--fill-threshold", type=float, default=0.5)
    p.add_argument("--panels", type=int, default=4, help="per dataset")
    a = p.parse_args()
    dev = torch.device("cuda")
    model, cfg, forward = load_inference_model(a.config, a.weights, a.ema)
    size = int(cfg.MODEL.RGB_ENCODER.IMAGE_SIZE)
    render = HighlightRender(
        height=size,
        width=size,
        geometry_model_name=cfg.get("MOGE_MODEL", "Ruicheng/moge-3-vitl"),
        geometry_resolution_level=int(cfg.get("MOGE_RESOLUTION_LEVEL", 4)),
        geometry_refine_steps=int(cfg.get("MOGE_REFINE_STEPS", 1)),
        geometry_use_fp16=bool(cfg.get("MOGE_USE_FP16", True)),
    ).to(dev)
    names = a.datasets.split(",")
    val = create_datasets_from_config(cfg, dataset_names=names)["Validation"]
    parts = {d.dataset_name: d for d in getattr(val, "datasets", [val])}
    thr = float(cfg.INPAINT_MASK_THRESHOLD)
    rows, panels = [], []
    k = 0
    for name in names:
        ds = parts.get(name)
        if ds is None:
            print(f"{name}: no validation split, skipped", flush=True)
            continue
        idx = sorted(random.Random(0).sample(range(len(ds)), min(a.n, len(ds))))
        for j, i in enumerate(idx):
            sample = ds[i]
            clean = sample["diffuse"][None].to(dev)
            kwargs, _, seed = build_render_kwargs(cfg, 0, False, k)
            torch.manual_seed(seed if seed is not None else k)
            light = render.sample_light_source(
                dist_to_camera=cfg.LIGHT_DISTANCE_RANGE,
                left_right_angle=cfg.LIGHT_LEFT_RIGHT_ANGLE,
                above_below_angle=cfg.LIGHT_ABOVE_BELOW_ANGLE,
                batch_size=1,
                device=dev,
            )
            with torch.no_grad():
                hl = render(rgb=clean, light_pos=light, surgical=sample["surgical"][None], **kwargs)
            x = hl["rgb_highlighted"].clamp(0, 1)
            region = F.max_pool2d((hl["highlight"] > thr).float(), 7, 1, 3) > 0
            core = region & (x.amax(1, keepdim=True) >= 0.98)
            row = {"dataset": name, "surgical": bool(sample["surgical"]), "region": region.float().mean().item()}
            outs = {}
            for mode in ("tokens", "lama"):
                model.set_fill_mode(mode, a.fill_threshold)
                torch.cuda.synchronize()
                t0 = time.time()
                with torch.no_grad():
                    y = forward(x)["diffuse"].float().clamp(0, 1)
                torch.cuda.synchronize()
                row[f"{mode}_ms"] = 1000 * (time.time() - t0)
                row[f"{mode}_psnr"] = float(psnr_metric(y, clean, data_range=1.0))
                for key, m in (("region", region), ("core", core)):
                    if m.sum() > 16:
                        row[f"{mode}_psnr_{key}"] = float(psnr_metric(y, clean, mask=m.float(), data_range=1.0))
                outs[mode] = y
            rows.append(row)
            if j < a.panels:
                panels.append(torch.cat([x, outs["tokens"], outs["lama"], clean], -1)[0].cpu())
            k += 1
        print(f"{name}: {len(idx)} frames", flush=True)
    model.set_fill_mode("tokens")
    os.makedirs(a.out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "compare_fill.csv"), index=False)
    df["group"] = np.where(df["surgical"], "surgical", "everyday")
    cols = [c for c in df.columns if c.startswith(("tokens_", "lama_"))]
    pd.set_option("display.width", 200)
    print(df.groupby("group")[cols].mean().T.round(2).to_string())
    print(df.groupby("dataset")[[c for c in cols if "psnr" in c]].mean().T.round(2).to_string())
    if panels:
        grid = torch.cat([F.interpolate(t[None], scale_factor=0.5, mode="area")[0] for t in panels], -2)
        Image.fromarray((grid.permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(
            os.path.join(a.out, "panels.jpg"), quality=88
        )


if __name__ == "__main__":
    main()
