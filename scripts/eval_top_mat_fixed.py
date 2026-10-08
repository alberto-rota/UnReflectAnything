"""Evaluate two checkpoints on identical synthetic highlights and COCO photos.

Usage: python scripts/eval_top_mat_fixed.py PRIOR.pt MAT.pt
Writes JSON and side-by-side panels under tmp/top_mat_fixed/.
"""

import json
import os
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from highlight_render import HighlightRender
from loss_utils import specular_inpaint_targets
from utilities.config import create_model_from_config


IMAGE_IDS = (139, 285, 632, 724, 776, 785, 802, 872)


def metric(image, clean, mask):
    mask = mask.expand_as(clean).float()
    count = mask.sum()
    if count == 0:
        return None
    mse = ((image.float() - clean.float()).square() * mask).sum() / count
    return round(float(-10 * torch.log10(mse.clamp_min(1e-12))), 3)


def to_image(tensor):
    array = (
        tensor[0].detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255
    ).astype("uint8")
    return Image.fromarray(array)


def render_cases(device):
    render = HighlightRender(height=448, width=448).to(device).eval()
    cases = []
    for i, image_id in enumerate(IMAGE_IDS):
        path = Path(f"DATA/datasets/COCO/val2017/{image_id:012d}.jpg")
        clean = to_tensor(Image.open(path).convert("RGB").resize((448, 448)))
        clean = clean.unsqueeze(0).to(device)
        torch.manual_seed(1000 + i)
        light = render.sample_light_source(
            dist_to_camera=[0, 1],
            left_right_angle=[0, 360],
            above_below_angle=[0, 360],
            batch_size=1,
            device=device,
        )
        with torch.inference_mode():
            result = render(
                rgb=clean,
                light_pos=light,
                surface_roughness=8,
                intensity=1.5,
                composite_mode="over",
                highlight_falloff=0.55,
                return_dataset_highlights=True,
                dataset_highlight_threshold=0.93,
                dataset_highlight_dilation=25,
                dataset_highlight_use_luminance=False,
            )
            source = result["rgb_highlighted"]
            _, hole = specular_inpaint_targets(
                clean,
                source,
                result["dataset_highlights_soft_mask"],
                result["pixel_supervision_mask"],
                0.2,
                synthetic_highlight=result["highlight"],
                synthetic_score_mode="rgb_change",
                include_dataset_highlights=False,
            )
            valid = result["pixel_supervision_mask"].bool()
        cases.append((image_id, clean.cpu(), source.cpu(), hole.cpu(), valid.cpu()))
    del render
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cases


def evaluate(checkpoint, cases, device):
    data = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    config = data["config"]
    model = create_model_from_config(config, device, verbose=False)
    model.load_state_dict(data["model_state_dict"], strict=True)
    del data
    model.eval()
    name = Path(checkpoint).parts[-3]
    entries = []
    images = {}
    for image_id, clean_cpu, source_cpu, hole_cpu, valid_cpu in cases:
        clean, source, hole, valid = [
            t.to(device) for t in (clean_cpu, source_cpu, hole_cpu, valid_cpu)
        ]
        args = {
            "rgb": source,
            "inpaint_mask_threshold": 0.2,
            "inpaint_mask_dilation": 1,
            "inpaint_feed_raw_mask": config.get("INPAINT_FEED_RAW_MASK", True),
        }
        with torch.inference_mode():
            oracle = model({**args, "inpaint_mask_override": hole})["diffuse"]
            pred = model(args)
        predicted = pred["highlight_mask"] > 0.5
        valid_hole = hole & valid
        overlap = predicted & hole
        entry = {
            "image_id": image_id,
            "GT_hole_fraction": round(float(hole.float().mean()), 4),
            "valid_hole_fraction": round(float(valid_hole.float().mean()), 4),
            "predicted_fraction": round(float(predicted.float().mean()), 4),
            "precision": round(float(overlap.sum() / predicted.sum().clamp_min(1)), 4),
            "recall": round(float(overlap.sum() / hole.sum().clamp_min(1)), 4),
            "input_PSNR_on_valid_hole": metric(source, clean, valid_hole),
            "oracle_PSNR_on_valid_hole": metric(oracle, clean, valid_hole),
            "predicted_PSNR_on_valid_hole": metric(pred["diffuse"], clean, valid_hole),
            "predicted_full_MAE": round(
                float((pred["diffuse"] - clean).abs().mean()), 4
            ),
        }
        entries.append(entry)
        images[image_id] = {
            "oracle": to_image(oracle),
            "predicted": to_image(pred["diffuse"]),
        }
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return name, entries, images


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: python scripts/eval_top_mat_fixed.py PRIOR.pt MAT.pt")
    os.environ.setdefault("WEIGHTS_DIR", "weights")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cases = render_cases(device)
    runs = [evaluate(path, cases, device) for path in sys.argv[1:]]
    out_dir = Path(os.environ.get("TOP_MAT_EVAL_OUT", "tmp/top_mat_fixed"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for image_id, clean, source, hole, valid in cases:
        cols = [
            ("clean", to_image(clean)),
            ("input", to_image(source)),
            (
                "GT repair hole",
                Image.fromarray((hole[0, 0].numpy() * 255).astype("uint8")).convert(
                    "RGB"
                ),
            ),
        ]
        for name, _, images in runs:
            cols.extend(
                (
                    (f"{name} oracle", images[image_id]["oracle"]),
                    (f"{name} predicted", images[image_id]["predicted"]),
                )
            )
        panel = Image.new("RGB", (448 * len(cols), 480), "black")
        draw = ImageDraw.Draw(panel)
        for col, (label, image) in enumerate(cols):
            panel.paste(image, (col * 448, 32))
            draw.text((col * 448 + 5, 7), label, fill="white")
        panel.save(out_dir / f"{image_id:012d}.jpg", quality=92)
    results = {name: entries for name, entries, _ in runs}
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    for name, entries, _ in runs:
        scored = [
            row for row in entries if row["oracle_PSNR_on_valid_hole"] is not None
        ]
        print(
            name,
            "mean valid-hole oracle/predicted PSNR:",
            round(
                sum(row["oracle_PSNR_on_valid_hole"] for row in scored) / len(scored),
                3,
            ),
            round(
                sum(row["predicted_PSNR_on_valid_hole"] for row in scored)
                / len(scored),
                3,
            ),
            "mean predicted fraction:",
            round(sum(row["predicted_fraction"] for row in entries) / len(entries), 3),
        )
    print("panels:", out_dir)


if __name__ == "__main__":
    main()
