"""Benchmark fresh GPU highlights separately from MoGe inference; save a preview.

.venv/bin/python scripts/benchmark_highlight_render.py --geometry --compare-moge2
.venv/bin/python scripts/benchmark_highlight_render.py --compile
"""

import argparse
import json
import sys
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torchvision.utils import make_grid, save_image
from highlight_render import HighlightRender
from preview_highlights import load_images
from utilities.specular_rendering import render_specular, compose_sensor


def measure(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    timings = []
    for _ in range(repeats):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        fn()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end))
    values = torch.tensor(timings)
    return dict(
        median_ms=values.median().item(),
        p95_ms=values.quantile(0.95).item(),
        min_ms=values.min().item(),
        repeats=repeats,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--geometry",
        action="store_true",
        help="Run real MoGe3 inference and save previews",
    )
    ap.add_argument("--compare-moge2", action="store_true")
    ap.add_argument(
        "--compile",
        action="store_true",
        help="Compile GGX kernel (first call has compilation cost)",
    )
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--refine-steps", type=int, default=1)
    ap.add_argument(
        "--images", type=Path, default=ROOT / "DATA/datasets/SCANNET/train/rgb"
    )
    ap.add_argument("--out", type=Path, default=ROOT / "tmp/pbr_review")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GPU timing")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    device = torch.device("cuda")
    rgb = load_images(args.images, args.batch, args.size, device)
    s, b = args.size, rgb.shape[0]
    render = HighlightRender.__new__(HighlightRender)
    torch.nn.Module.__init__(render)
    render.n_rel, render.F0 = 1.5, 0.4
    depth = torch.ones(b, 1, s, s, device=device)
    normals = torch.zeros_like(rgb)
    normals[:, 2] = -1
    k = torch.tensor(
        [[s, 0.0, (s - 1) / 2], [0.0, s, (s - 1) / 2], [0.0, 0.0, 1.0]], device=device
    ).repeat(b, 1, 1)
    geometry = (depth, normals, k)
    light = torch.zeros(b, 3, device=device)
    if args.compile:
        render.specular_kernel = torch.compile(
            render_specular, options={"triton.cudagraphs": False}, dynamic=False
        )
        render.sensor_kernel = torch.compile(
            compose_sensor, options={"triton.cudagraphs": False}, dynamic=False
        )
    report = dict(
        device=torch.cuda.get_device_name(),
        torch_version=torch.__version__,
        size=s,
        batch=b,
        compiled=args.compile,
    )
    kwargs = dict(
        geometry=geometry,
        light_pos=light,
        rendering_model="ggx",
        intensity=1.5,
        pbr_roughness=0.25,
        pbr_light_radius=0.06,
        return_dataset_highlights=False,
    )
    report["render_only"] = measure(lambda: render(rgb, **kwargs), 3, args.repeats)
    report["render_bloom_two_lights"] = measure(
        lambda: render(
            rgb, **dict(kwargs, num_lights=2, bloom_sigma=2.0, bloom_strength=0.03)
        ),
        3,
        args.repeats,
    )
    report["render_shadows_6"] = measure(
        lambda: render(rgb, **dict(kwargs, pbr_shadow_steps=6)), 3, args.repeats
    )
    print(json.dumps(report, indent=2), flush=True)
    if args.geometry:
        models = ["Ruicheng/moge-3-vitl"]
        if args.compare_moge2:
            models.insert(0, "Ruicheng/moge-2-vits-normal")
        for model in models:
            print(f"Verifying {model}", flush=True)
            start = time.perf_counter()
            estimator = HighlightRender(
                geometry_model_name=model,
                height=s,
                width=s,
                geometry_refine_steps=args.refine_steps,
            ).to(device)
            report[model] = dict(load_seconds=time.perf_counter() - start)
            geometry = estimator.compute_geometry(rgb)
            torch.cuda.synchronize()
            report[model]["geometry"] = measure(
                lambda: estimator.compute_geometry(rgb), 1, min(3, args.repeats)
            )
            depth, normals, intrinsics = geometry
            valid = depth > 0
            report[model].update(
                valid_fraction=valid.float().mean().item(),
                finite_normals=bool(torch.isfinite(normals).all()),
                intrinsics_pixels=intrinsics.detach().cpu().tolist(),
                depth_range=[depth[valid].min().item(), depth[valid].max().item()],
            )
            rows = []
            for roughness in (0.12, 0.25, 0.4):
                torch.manual_seed(42)
                result = render(
                    rgb,
                    **dict(
                        kwargs,
                        geometry=geometry,
                        pbr_roughness=roughness,
                        bloom_sigma=2.0,
                        bloom_strength=0.03,
                    ),
                )
                assert torch.isfinite(result["rgb_highlighted"]).all()
                report[model][f"roughness_{roughness}"] = dict(
                    changed_fraction=(result["highlight"] > 0.2).float().mean().item(),
                    clipped_fraction=(result["rgb_highlighted"].amax(1) >= 0.999)
                    .float()
                    .mean()
                    .item(),
                )
                rows.extend(
                    [
                        rgb[0],
                        result["rgb_highlighted"][0],
                        result["highlight"][0].expand(3, -1, -1),
                    ]
                )
            save_image(
                make_grid(torch.stack(rows), nrow=3),
                args.out / f"{model.split('/')[-1]}.png",
            )
            print(json.dumps(report[model], indent=2), flush=True)
            del estimator
            torch.cuda.empty_cache()
    (args.out / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with torch.no_grad():
        main()
