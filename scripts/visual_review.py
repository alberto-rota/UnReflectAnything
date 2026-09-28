#!/usr/bin/env python3
"""Freeze natural-image cases and render reproducible artifact-review panels.

Review visible artifacts and consistency, never claim hidden-texture correctness.
Uses held-out split images without synthetic highlights or ground-truth masks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def freeze(output, per_domain, seed, exclude_manifest=None):
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(
            f"Already frozen: {manifest_path}; choose a new output for a new version"
        )
    domains = {
        "COCO": ROOT / "DATA/datasets/COCO/val2017",
        "ADE20K": ROOT / "DATA/datasets/ADE20K/images/validation",
        "DIV2K": ROOT / "DATA/datasets/DIV2K/DIV2K_valid_HR",
        "DTD": ROOT / "DATA/datasets/DTD/test",
        "FLICKR2K": ROOT / "DATA/datasets/FLICKR2K_EXPANDED/val",
        "HYPERSIM": ROOT / "DATA/datasets/HYPERSIM/test",
        "PLACES_HR": ROOT / "DATA/datasets/PLACES365_HR/val",
    }
    excluded = set()
    if exclude_manifest is not None:
        excluded = {
            c["source"] for c in json.loads(exclude_manifest.read_text())["cases"]
        }
    cases, missing = [], []
    for domain, directory in domains.items():
        # An incomplete download must not silently define a biased benchmark.
        if (
            domain in {"DTD", "FLICKR2K", "HYPERSIM", "PLACES_HR"}
            and not (directory.parent / ".ura_download_complete").exists()
        ):
            missing.append(domain)
            continue
        paths = sorted(
            p
            for p in directory.rglob("*")
            if p.suffix.lower() in {".jpg", ".png", ".jpeg"}
            and str(p.relative_to(ROOT)) not in excluded
        )
        paths.sort(key=lambda p: hashlib.sha256(f"{seed}/{p.name}".encode()).digest())
        if not paths:
            missing.append(domain)
            continue
        # Half random controls; half brightness-rich candidates from a fixed pool.
        # Brightness is only a selection heuristic, not a specularity label.
        random_cases = paths[: per_domain // 2]
        ranked = []
        for path in paths[per_domain // 2 : per_domain // 2 + 160]:
            with Image.open(path) as image:
                image = ImageOps.exif_transpose(image).convert("RGB")
                image.thumbnail((256, 256))
                rgb = np.asarray(image, dtype=np.float32) / 255
                bright = ((rgb.max(-1) > 0.9) & (rgb.mean(-1) > 0.75)).mean()
                ranked.append((float(bright), path))
        ranked.sort(key=lambda pair: (-pair[0], pair[1].name))
        selected = [(p, "hash-selected control") for p in random_cases]
        selected += [
            (p, "brightness-rich candidate; not a highlight label")
            for _, p in ranked[: per_domain - len(random_cases)]
        ]
        for index, (path, reason) in enumerate(selected):
            cases.append(
                {
                    "id": f"{domain.lower()}_{index:02d}",
                    "domain": domain,
                    "source": str(path.relative_to(ROOT)),
                    "sha256": sha256(path),
                    "selection": reason,
                }
            )
    if not cases:
        raise ValueError("No completed validation datasets found")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": 1,
        "seed": seed,
        "purpose": "visible artifacts and consistency on natural RGB; no hidden-texture claims",
        "missing_domains": missing,
        "excluded_manifest_sha256": sha256(exclude_manifest)
        if exclude_manifest
        else None,
        "cases": cases,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Frozen {len(cases)} cases: {manifest_path}; pending domains: {missing}")


def as_image(tensor):
    array = tensor.detach().float().cpu().clamp(0, 1).numpy()
    if array.shape[0] == 1:
        array = np.repeat(array, 3, axis=0)
    return Image.fromarray((array.transpose(1, 2, 0) * 255).round().astype(np.uint8))


def panel(images, labels, crop, path):
    canvas = Image.new("RGB", (4 * 384, 2 * (384 + 28)), "#202020")
    draw = ImageDraw.Draw(canvas)
    for col, (image, label) in enumerate(zip(images, labels)):
        for row in range(2):
            tile = image if row == 0 else image.crop(crop)
            tile = ImageOps.pad(tile, (384, 384), color="#202020")
            x, y = col * 384, row * 412
            draw.text(
                (x + 8, y + 7), label if row == 0 else f"ROI: {label}", fill="white"
            )
            canvas.paste(tile, (x, y + 28))
    canvas.save(path)


def render(args):
    import torch
    import torch.nn.functional as F
    from endpoints.model_ import UnReflectModel

    manifest = json.loads((args.output / "manifest.json").read_text())
    destination = args.output / args.label
    if destination.exists():
        raise FileExistsError(
            f"Review output exists: {destination}; choose another --label"
        )
    destination.mkdir()
    torch.manual_seed(manifest["seed"])
    torch.set_num_threads(4)
    # Load on CPU first so the optimizer state does not occupy GPU memory.
    model = UnReflectModel(
        weights_path=args.weights,
        device="cpu",
        config_path=args.config,
        verbose=True,
    )
    model.to(args.device)
    model._device = torch.device(args.device)
    model.eval()
    if args.disable_refiner:
        model._model.pixel_refiner = None
    if args.config:
        from endpoints._model_builder import load_config_minimal

        cfg = load_config_minimal(config_path=args.config).toDict()
        cfg_path = args.config
    else:
        cfg_path = args.weights.parent.parent / "config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    size = int(
        cfg.get("MODEL", {}).get("RGB_ENCODER", {}).get("IMAGE_SIZE", model.image_size)
    )
    threshold = (
        args.threshold
        if args.threshold is not None
        else cfg.get("INPAINT_MASK_THRESHOLD", 0.2)
    )
    dilation = (
        args.dilation
        if args.dilation is not None
        else cfg.get("INPAINT_MASK_DILATION", 3)
    )
    metadata = {
        "weights": str(args.weights.resolve()),
        "weights_sha256": sha256(args.weights),
        "threshold": threshold,
        "dilation": dilation,
        "size": size,
        "amp": args.amp,
        "disable_refiner": args.disable_refiner,
        "config": str(cfg_path.resolve()) if cfg_path.exists() else None,
        "inpaint_feed_raw_mask": bool(model._inpaint_feed_raw_mask),
        "composite": "outside_mask",
        "manifest_sha256": sha256(args.output / "manifest.json"),
        "cases": [],
    }
    for case in manifest["cases"]:
        source = ROOT / case["source"]
        if sha256(source) != case["sha256"]:
            raise ValueError(f"Benchmark input changed: {source}")
        with Image.open(source) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            image = ImageOps.contain(image, (size, size), Image.Resampling.LANCZOS)
            width, height = image.size
            rgb = (
                torch.from_numpy(np.array(image).copy()).permute(2, 0, 1).float()[None]
                / 255
            )
        # Replicate padding avoids introducing artificial black image boundaries.
        rgb = F.pad(rgb, (0, size - width, 0, size - height), mode="replicate").to(
            args.device
        )
        with (
            torch.inference_mode(),
            torch.autocast(
                device_type=torch.device(args.device).type,
                dtype=torch.bfloat16,
                enabled=args.amp,
            ),
        ):
            result = model(
                rgb, threshold=threshold, dilation=dilation, return_dict=True
            )
        prediction = result["diffuse"][..., :height, :width].float().clamp(0, 1)
        mask = result["highlight_mask"][..., :height, :width].float()
        original = rgb[..., :height, :width]
        prediction = prediction * mask + original * (1.0 - mask)
        delta = (prediction - original).abs()
        outside = mask <= 1e-6
        outside_mae = float((delta * outside).sum() / (outside.sum() * 3).clamp_min(1))
        roi_size = min(256, height, width)
        score = F.avg_pool2d(
            mask + delta.mean(1, keepdim=True), roi_size, stride=max(1, roi_size // 8)
        )
        flat = int(score.flatten().argmax())
        y = (flat // score.shape[-1]) * max(1, roi_size // 8)
        x = (flat % score.shape[-1]) * max(1, roi_size // 8)
        crop = (x, y, x + roi_size, y + roi_size)
        images = [
            as_image(original[0]),
            as_image(prediction[0]),
            as_image(mask[0]),
            as_image(delta[0] * 4),
        ]
        case_dir = destination / case["id"]
        case_dir.mkdir()
        for name, image in zip(("input", "output", "mask", "absdiff_x4"), images):
            image.save(case_dir / f"{name}.png")
        panel(
            images,
            ["Input", args.label, "Repair mask", "Absolute change x4"],
            crop,
            case_dir / "panel.jpg",
        )
        metadata["cases"].append(
            {
                "id": case["id"],
                "mask_fraction": float(mask.mean()),
                "outside_mask_mae": outside_mae,
                "roi": crop,
                "visual_review": "pending",
            }
        )
        (destination / "results.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(
            f"{case['id']}: mask={float(mask.mean()):.3f}, outside MAE={outside_mae:.7f}",
            flush=True,
        )
    links = "\n".join(
        f'<h2>{case["id"]}</h2><img loading="lazy" width="100%" src="{case["id"]}/panel.jpg">'
        for case in manifest["cases"]
    )
    (destination / "index.html").write_text(
        f"<!doctype html><title>Visual artifact review</title><h1>{args.label}</h1>{links}"
    )
    print(f"Review gallery: {destination / 'index.html'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "render"])
    parser.add_argument("--output", type=Path, default=ROOT / "DATA/visual_review_v1")
    parser.add_argument("--per-domain", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20260925)
    parser.add_argument("--exclude-manifest", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--label", default="candidate_epoch3")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument(
        "--disable-refiner",
        action="store_true",
        help="Diagnostic bypass of the pixel refiner",
    )
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--dilation", type=int)
    args = parser.parse_args()
    if args.per_domain < 2:
        parser.error("--per-domain must be at least 2")
    if args.command == "freeze":
        freeze(args.output, args.per_domain, args.seed, args.exclude_manifest)
    elif args.weights is None:
        parser.error("render requires --weights")
    else:
        if Path(args.label).name != args.label:
            parser.error("--label must be a single directory name")
        render(args)


if __name__ == "__main__":
    main()
