#!/usr/bin/env python3
"""Export ScanNet color frames into the project RGB dataset layout.

ScanNet .sens streams do not contain paired diffuse and highlight images.
Each frame stores one color JPEG and one depth map. This script copies the
color JPEGs into:

    DATA/datasets/SCANNET/{train,val}/rgb/<scene>_<frame>.jpg

Frames are kept per scene at --stride (default 5), which is the historical
SCANNET SAMPLE_EVERY_N. Active training configs should therefore use
SAMPLE_EVERY_N: 1 so the exported frames are not subsampled again.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import urllib.request
from pathlib import Path


SPLIT_URL = (
    "https://raw.githubusercontent.com/ScanNet/ScanNet/master/Tasks/Benchmark/{name}.txt"
)
PLACEHOLDER_RE = re.compile(r"^\d+\.jpg$")
JPEG_MAGIC = b"\xff\xd8"


def read_splits() -> dict[str, str]:
    """Map scene id -> 'train' or 'val' from the official ScanNet v2 lists."""
    assignment: dict[str, str] = {}
    for split, name in (("train", "scannetv2_train"), ("val", "scannetv2_val")):
        with urllib.request.urlopen(SPLIT_URL.format(name=name), timeout=60) as response:
            scenes = [
                line.decode().strip()
                for line in response
                if line.strip()
            ]
        for scene in scenes:
            assignment[scene] = split
    return assignment


def _read_exact(handle, size: int) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise EOFError(f"Expected {size} bytes, got {len(data)}")
    return data


def export_sens(sens_path: Path, destination: Path, scene: str, stride: int) -> int:
    """Copy every stride-th color JPEG. Returns the number of frames written."""
    written = 0
    with sens_path.open("rb") as handle:
        _read_exact(handle, 4)  # version
        name_length = struct.unpack("Q", _read_exact(handle, 8))[0]
        _read_exact(handle, name_length)
        _read_exact(handle, 16 * 4 * 4)  # color/depth intrinsics and extrinsics
        color_compression, _depth_compression = struct.unpack("ii", _read_exact(handle, 8))
        _read_exact(handle, 16)  # color and depth resolution
        _read_exact(handle, 4)  # depth shift
        frame_count = struct.unpack("Q", _read_exact(handle, 8))[0]
        if color_compression != 2:
            raise ValueError(f"{scene} color stream is not JPEG ({color_compression})")

        expected = sum(1 for index in range(frame_count) if index % stride == 0)
        existing = [
            path
            for path in destination.glob(f"{scene}_*.jpg")
            if path.stat().st_size > 0
        ]
        if len(existing) == expected:
            return expected

        for frame_index in range(frame_count):
            _read_exact(handle, 64 + 16)  # pose and two timestamps
            color_size, depth_size = struct.unpack("QQ", _read_exact(handle, 16))
            keep = frame_index % stride == 0 and color_size > 0
            if keep:
                color = _read_exact(handle, color_size)
                if not color.startswith(JPEG_MAGIC):
                    raise ValueError(f"{scene} frame {frame_index} is not a JPEG")
                target = destination / f"{scene}_{frame_index:06d}.jpg"
                if not target.is_file() or target.stat().st_size != color_size:
                    temporary = target.with_suffix(".jpg.part")
                    temporary.write_bytes(color)
                    temporary.replace(target)
                written += 1
            elif color_size:
                handle.seek(color_size, 1)
            if depth_size:
                handle.seek(depth_size, 1)
    return written


def remove_placeholders(directory: Path) -> int:
    removed = 0
    if not directory.is_dir():
        return removed
    for path in directory.glob("*.jpg"):
        if PLACEHOLDER_RE.fullmatch(path.name):
            path.unlink()
            removed += 1
    return removed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw", type=Path, default=Path("DATA/datasets/SCANNET_RAW")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("DATA/datasets/SCANNET")
    )
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="Export at most N scenes")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")

    manifest = json.loads((args.raw / "manifest.json").read_text())
    scenes = [item["scene"] for item in manifest["scenes"]]
    splits = read_splits()
    if args.limit:
        scenes = scenes[: args.limit]

    removed = {
        split: remove_placeholders(args.output / split / "rgb")
        for split in ("train", "val")
    }
    counts = {"train": 0, "val": 0}
    exported = []
    for index, scene in enumerate(scenes, start=1):
        split = splits.get(scene)
        if split is None:
            raise KeyError(f"{scene} is not in the official train/val split")
        destination = args.output / split / "rgb"
        destination.mkdir(parents=True, exist_ok=True)
        sens_path = args.raw / "scans" / scene / f"{scene}.sens"
        written = export_sens(sens_path, destination, scene, args.stride)
        counts[split] += written
        exported.append({"scene": scene, "split": split, "frames": written})
        print(f"[{index}/{len(scenes)}] {scene} {split} frames={written}", flush=True)

    summary = {
        "stride": args.stride,
        "placeholders_removed": removed,
        "frames": counts,
        "scenes": exported,
    }
    (args.output / "export_manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"COMPLETE frames={counts}", flush=True)


if __name__ == "__main__":
    main()
