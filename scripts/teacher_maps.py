"""Highlight maps from off-the-shelf intrinsic decomposition models (teachers).

    PYTHONPATH=tmp/teachers/site python scripts/teacher_maps.py <teacher> <out_dir> [--n 300]
    teacher: intrinsic  (Careaga & Aksoy 2024, compphoto/Intrinsic v2: pos. residual)
             marigold   (prs-eth/marigold-iid-lighting-v1-1: non-diffuse residual)

Same images and training-scale resize as scripts/label_bench.py; writes
<out_dir>/<SET>/<stem>.png = per-pixel highlight score in [0, 1] (how much the
photo exceeds the teacher's diffuse image, max over channels, sRGB), which
label_bench.py --teachers <out_dir> scores. The teacher packages live in an
overlay directory (tmp/teachers/site), not in the project environment.
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2
import numpy as np
import torch
from PIL import Image

from label_bench import load, sets


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def srgb(x):
    x = np.clip(x, 0, None)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def intrinsic_teacher(dev):
    from intrinsic.pipeline import load_models, run_pipeline

    models = load_models("v2", device=dev)

    def run(rgb):  # rgb HxWx3 sRGB [0,1]
        r = run_pipeline(models, rgb.astype(np.float32), device=dev)
        diffuse = srgb(r["dif_img"]).astype(np.float32)  # linear diffuse image -> sRGB
        if diffuse.shape[:2] != rgb.shape[:2]:  # the pipeline works at multiples of 32
            diffuse = cv2.resize(diffuse, rgb.shape[1::-1], interpolation=cv2.INTER_AREA)
        return np.clip(rgb - diffuse, 0, 1).max(-1)

    return run


def marigold_teacher(dev):
    from diffusers import MarigoldIntrinsicsPipeline

    pipe = MarigoldIntrinsicsPipeline.from_pretrained(
        "prs-eth/marigold-iid-lighting-v1-1", torch_dtype=torch.bfloat16
    ).to(dev)
    pipe.set_progress_bar_config(disable=True)
    print("marigold targets:", pipe.target_properties, flush=True)

    def run(rgb):
        image = Image.fromarray((rgb * 255).round().astype(np.uint8))
        out = pipe(image, num_inference_steps=4, generator=torch.Generator(dev).manual_seed(0))
        pred = out.prediction  # [targets, H, W, 3]: albedo, shading, residual
        names = list(pipe.target_properties["target_names"])
        albedo, shading, residual = (np.asarray(pred[names.index(k)], np.float32) for k in ("albedo", "shading", "residual"))
        lin = np.clip(srgb_to_linear(rgb), 0, None)
        if albedo.shape[:2] != lin.shape[:2]:
            albedo, shading, residual = (
                cv2.resize(t, lin.shape[1::-1], interpolation=cv2.INTER_LINEAR) for t in (albedo, shading, residual)
            )
        # Shading and residual are up to one scale: fit it so A * kS + kR = I (linear).
        model = albedo * shading + residual
        k = float((lin * model).sum() / max(1e-8, (model * model).sum()))
        diffuse = srgb(np.clip(albedo * shading * k, 0, None))
        return np.clip(rgb - diffuse, 0, 1).max(-1)


    return run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("teacher", choices=["intrinsic", "marigold"])
    p.add_argument("out")
    p.add_argument("--n", type=int, default=300)
    a = p.parse_args()
    dev = "cuda"
    run = {"intrinsic": intrinsic_teacher, "marigold": marigold_teacher}[a.teacher](dev)
    for name, (items, size) in sets(a.n).items():
        os.makedirs(os.path.join(a.out, name), exist_ok=True)
        t0 = time.time()
        for item in items:
            path = os.path.join(a.out, name, f"{Path(item[0]).stem}.png")
            if os.path.exists(path):
                continue
            rgb, _ = load(item, size, "cpu")
            score = run(rgb[0].permute(1, 2, 0).numpy())
            Image.fromarray((np.clip(score, 0, 1) * 255).round().astype(np.uint8)).save(path)
        print(f"{a.teacher} {name}: {len(items)} images, {(time.time() - t0) / max(1, len(items)):.2f} s/image", flush=True)


if __name__ == "__main__":
    main()
