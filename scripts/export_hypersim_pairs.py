#!/usr/bin/env python3
"""Export Hypersim HDR views as paired highlighted and diffuse images.

Each official frame satisfies, in linear HDR:

    color = diffuse_reflectance * diffuse_illumination + residual

`color` is the full render, including view-dependent lighting. The diffuse
image is the product of reflectance and illumination. Both are tone-mapped
with the scale computed from `color`, using the Hypersim CCIR601 operator
(90th-percentile brightness to 0.8, gamma 2.2), then stored as:

    DATA/datasets/HYPERSIM/<split>/rgb/<scene>__<camera>__frame.<id>.png
    DATA/datasets/HYPERSIM/<split>/diffuse/<scene>__<camera>__frame.<id>.png

The existing RGB-only mirror uses different filenames and is left in place.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


GAMMA = 1.0 / 2.2
PERCENTILE = 90.0
TARGET_BRIGHTNESS = 0.8
CHANNELS = ("color", "diffuse_illumination", "diffuse_reflectance")


def load_channel(path: Path) -> np.ndarray:
    """Load one Hypersim HDF5 image as float32 HWC."""
    with h5py.File(path, "r") as handle:
        image = np.asarray(handle["dataset"], dtype=np.float32)  # [H, W, 3]
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"{path} has shape {image.shape}, expected [H, W, 3]")
    return image


def shared_scale(color: np.ndarray) -> float:
    """Hypersim exposure scale from the full render. `color` is [H, W, 3]."""
    brightness = (
        0.30 * color[..., 0] + 0.59 * color[..., 1] + 0.11 * color[..., 2]
    )  # [H, W]
    current = float(np.percentile(brightness, PERCENTILE))
    if current < 1e-4:
        return 0.0
    return float(TARGET_BRIGHTNESS ** (1.0 / GAMMA) / current)


def tonemap(image: np.ndarray, scale: float) -> np.ndarray:
    """Apply one exposure and gamma. Returns uint8 HWC."""
    mapped = np.power(np.maximum(scale * image, 0.0), GAMMA)  # [H, W, 3]
    return np.clip(np.rint(mapped * 255.0), 0, 255).astype(np.uint8)


def write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".png.part")
    Image.fromarray(image, mode="RGB").save(temporary, format="PNG")
    temporary.replace(path)


def frame_paths(camera_dir: Path, frame_id: str) -> dict[str, Path] | None:
    paths = {
        channel: camera_dir / f"frame.{frame_id}.{channel}.hdf5" for channel in CHANNELS
    }
    if not all(path.is_file() for path in paths.values()):
        return None
    return paths


def export_frame(camera_dir: Path, frame_id: str, rgb_path: Path, diffuse_path: Path) -> bool:
    if rgb_path.is_file() and diffuse_path.is_file() and rgb_path.stat().st_size > 0 and diffuse_path.stat().st_size > 0:
        return False
    paths = frame_paths(camera_dir, frame_id)
    if paths is None:
        raise FileNotFoundError(f"Missing channels for {camera_dir.name} frame.{frame_id}")
    color = load_channel(paths["color"])  # [H, W, 3]
    illumination = load_channel(paths["diffuse_illumination"])  # [H, W, 3]
    reflectance = load_channel(paths["diffuse_reflectance"])  # [H, W, 3]
    diffuse = reflectance * illumination  # [H, W, 3]
    scale = shared_scale(color)
    write_png(rgb_path, tonemap(color, scale))
    write_png(diffuse_path, tonemap(diffuse, scale))
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdr", type=Path, default=Path("DATA/datasets/HYPERSIM_HDR"))
    parser.add_argument("--output", type=Path, default=Path("DATA/datasets/HYPERSIM"))
    parser.add_argument("--splits", type=Path, default=Path("DATA/datasets/HYPERSIM/selection.json"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    manifest = json.loads((args.hdr / "manifest.json").read_text())
    selection = json.loads(args.splits.read_text())
    split_of = {
        scene: split
        for split, scenes in selection["scenes"].items()
        for scene in scenes
    }
    scenes = sorted(manifest["scenes"])
    if args.limit:
        scenes = scenes[: args.limit]

    counts = {"train": 0, "val": 0, "test": 0}
    written = 0
    exported = []
    for index, scene in enumerate(scenes, start=1):
        split = split_of.get(scene)
        if split is None:
            raise KeyError(f"{scene} is not in the Hypersim RGB split")
        image_root = args.hdr / scene / "images"
        cameras = sorted(image_root.glob("scene_cam_*_final_hdf5"))
        scene_frames = 0
        for camera_dir in cameras:
            camera = camera_dir.name.removeprefix("scene_").removesuffix("_final_hdf5")
            frame_ids = sorted(
                path.name.split(".")[1]
                for path in camera_dir.glob("frame.*.color.hdf5")
            )
            for frame_id in frame_ids:
                name = f"{scene}__{camera}__frame.{frame_id}.png"
                created = export_frame(
                    camera_dir,
                    frame_id,
                    args.output / split / "rgb" / name,
                    args.output / split / "diffuse" / name,
                )
                written += int(created)
                scene_frames += 1
                counts[split] += 1
        exported.append({"scene": scene, "split": split, "frames": scene_frames})
        print(
            f"[{index}/{len(scenes)}] {scene} {split} frames={scene_frames} wrote={written}",
            flush=True,
        )

    summary = {
        "tone_map": {
            "gamma": 2.2,
            "percentile": PERCENTILE,
            "target_brightness": TARGET_BRIGHTNESS,
            "scale_source": "color",
        },
        "frames": counts,
        "written_this_run": written,
        "scenes": exported,
    }
    (args.output / "hdr_pair_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"COMPLETE frames={counts} wrote={written}", flush=True)


if __name__ == "__main__":
    main()
