#!/usr/bin/env python3
"""Download a diverse, size-bounded subset of the authorized ScanNet v2 release."""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


BASE_URL = "http://kaldir.vc.cit.tum.de/scannet/"
RELEASE = "v2/scans"
SENS_RELEASE = "v1/scans"  # ScanNet v2 reuses the v1 .sens streams.
SCENE_RE = re.compile(r"scene(\d+)_\d+$")
# The .sens stream is present for the release scans and contains RGB, depth,
# poses, and calibration. Optional annotation files are not uniform across
# scenes, so they are intentionally not part of the bounded acquisition.
DEFAULT_TYPES = (".sens",)


def read_scene_ids() -> list[str]:
    with urllib.request.urlopen(BASE_URL + RELEASE + ".txt", timeout=90) as response:
        return [line.decode().strip() for line in response if line.strip()]


def url_for(scene: str, suffix: str) -> str:
    release = SENS_RELEASE if suffix == ".sens" else RELEASE
    return f"{BASE_URL}{release}/{scene}/{scene}{suffix}"


def remote_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD")
    for attempt in range(30):
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                return int(response.headers["Content-Length"])
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return 0
            if attempt == 4:
                raise
        except urllib.error.URLError:
            if attempt == 4:
                raise
        time.sleep(2**attempt)


def diverse_order(scene_ids: list[str]) -> list[str]:
    groups: dict[str, list[str]] = {}
    for scene in scene_ids:
        match = SCENE_RE.fullmatch(scene)
        if match:
            groups.setdefault(match.group(1), []).append(scene)
    ordered = []
    for group in groups.values():
        group.sort()
    max_scans = max(map(len, groups.values()), default=0)
    for index in range(max_scans):
        ordered.extend(group[index] for group in groups.values() if index < len(group))
    return ordered


def download(url: str, target: Path, expected_size: int) -> None:
    if target.is_file() and target.stat().st_size == expected_size:
        return
    target.unlink(missing_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    for attempt in range(5):
        try:
            offset = temporary.stat().st_size if temporary.exists() else 0
            request = urllib.request.Request(url)
            if offset:
                request.add_header("Range", f"bytes={offset}-")
            with urllib.request.urlopen(request, timeout=180) as source:
                append = offset > 0 and getattr(source, "status", 200) == 206
                if offset and not append:
                    temporary.unlink(missing_ok=True)
                    offset = 0
                    source.close()
                    request = urllib.request.Request(url)
                    source = urllib.request.urlopen(request, timeout=180)
                sink = temporary.open("ab" if append else "wb")
                try:
                    while chunk := source.read(8 * 1024 * 1024):
                        sink.write(chunk)
                finally:
                    sink.close()
                    source.close()
            if temporary.stat().st_size != expected_size:
                raise IOError(
                    f"Short download for {target.name}: "
                    f"{temporary.stat().st_size}/{expected_size} bytes"
                )
            temporary.replace(target)
            return
        except (OSError, urllib.error.URLError) as error:
            if attempt == 29:
                raise
            print(f"Retrying {target.name}: {error}", flush=True)
            time.sleep(min(30, 2**attempt))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path("DATA/datasets/SCANNET_RAW")
    )
    parser.add_argument("--target-gb", type=float, default=300.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    target_bytes = int(args.target_gb * 1024**3)

    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        selected = manifest["scenes"]
        selected_bytes = manifest["selected_bytes"]
    else:
        scenes = diverse_order(read_scene_ids())
        selected = []
        selected_bytes = 0
        for scene in scenes:
            sizes = {
                suffix: remote_size(url_for(scene, suffix)) for suffix in DEFAULT_TYPES
            }
            bundle_size = sum(sizes.values())
            if bundle_size == 0:
                continue
            if selected and selected_bytes + bundle_size > target_bytes:
                continue
            selected.append({"scene": scene, "sizes": sizes, "bytes": bundle_size})
            selected_bytes += bundle_size
            if selected_bytes >= target_bytes:
                break

        manifest = {
            "source": BASE_URL + RELEASE,
            "release": "v2",
            "types": list(DEFAULT_TYPES),
            "target_gb": args.target_gb,
            "selected_bytes": selected_bytes,
            "scenes": selected,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Selected {len(selected)} scenes ({selected_bytes / 1024**3:.2f} GiB)",
        flush=True,
    )

    if args.dry_run:
        return
    for index, item in enumerate(selected, start=1):
        scene = item["scene"]
        print(f"[{index}/{len(selected)}] {scene}", flush=True)
        for suffix in DEFAULT_TYPES:
            target = args.output / "scans" / scene / f"{scene}{suffix}"
            download(url_for(scene, suffix), target, item["sizes"][suffix])


if __name__ == "__main__":
    main()
