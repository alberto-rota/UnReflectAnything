#!/usr/bin/env python3
"""Download a bounded subset of the official Hypersim HDR components."""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import requests


URLS_SOURCE = (
    "https://raw.githubusercontent.com/apple-aiml-research/ml-hypersim/"
    "main/code/python/tools/dataset_download_images.py"
)
CHANNELS = {
    "color",
    "diffuse_illumination",
    "diffuse_reflectance",
    "residual",
}
SCENE_RE = re.compile(r"/scenes/(ai_\d{3}_\d{3})\.zip$")
FRAME_RE = re.compile(
    r"^(?P<prefix>.+/images/scene_cam_\d+_final_hdf5/frame\.\d{4})\."
    r"(?P<channel>color|diffuse_illumination|diffuse_reflectance|residual)\.hdf5$"
)


class RemoteZipFile:
    """Small seekable HTTP range reader for zipfile.ZipFile."""

    def __init__(self, url: str, session: requests.Session):
        self.url = url
        self.session = session
        response = session.head(url, timeout=90)
        response.raise_for_status()
        self.size = int(response.headers["content-length"])
        self.offset = 0

    def seekable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=0):
        if whence == 0:
            self.offset = offset
        elif whence == 1:
            self.offset += offset
        elif whence == 2:
            self.offset = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")

    def read(self, size=-1):
        if size < 0:
            size = self.size - self.offset
        if size == 0:
            return b""
        end = self.offset + size - 1
        response = self.session.get(
            self.url,
            headers={"Range": f"bytes={self.offset}-{end}"},
            timeout=180,
        )
        response.raise_for_status()
        data = response.content
        self.offset += len(data)
        return data


def official_urls() -> list[str]:
    source = urllib.request.urlopen(URLS_SOURCE, timeout=90).read().decode()
    return re.findall(
        r'"(https://docs-assets\.developer\.apple\.com/[^" ]+\.zip)"', source
    )


def selected_members(archive: zipfile.ZipFile, scene: str, count: int):
    frames: dict[str, set[str]] = {}
    for info in archive.infolist():
        match = FRAME_RE.match(info.filename)
        if match and match.group("channel") in CHANNELS:
            frames.setdefault(match.group("prefix"), set()).add(match.group("channel"))

    complete = sorted(
        prefix for prefix, channels in frames.items() if channels == CHANNELS
    )
    selected = complete[:count]
    return [
        info
        for prefix in selected
        for channel in sorted(CHANNELS)
        for info in [archive.getinfo(f"{prefix}.{channel}.hdf5")]
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("DATA/datasets/HYPERSIM_HDR"),
    )
    parser.add_argument("--frames-per-scene", type=int, default=50)
    parser.add_argument("--scene", action="append", help="Restrict to scene name")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.frames_per_scene < 1:
        parser.error("--frames-per-scene must be positive")

    wanted = set(args.scene or [])
    urls = official_urls()
    if not urls:
        raise RuntimeError("No official Hypersim scene URLs found")

    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": URLS_SOURCE,
        "frames_per_scene": args.frames_per_scene,
        "channels": sorted(CHANNELS),
        "scenes": {},
    }
    session = requests.Session()

    for url in urls:
        scene = SCENE_RE.search(url).group(1)
        if wanted and scene not in wanted:
            continue
        print(f"Indexing {scene}...", flush=True)
        with zipfile.ZipFile(RemoteZipFile(url, session)) as archive:
            members = selected_members(archive, scene, args.frames_per_scene)
            prefixes = sorted(
                {FRAME_RE.match(m.filename).group("prefix") for m in members}
            )
            manifest["scenes"][scene] = [p.split("/frame.")[-1] for p in prefixes]
            print(f"{scene}: {len(prefixes)} frames, {len(members)} files", flush=True)
            if args.dry_run:
                continue
            for info in members:
                target = args.output / info.filename
                if target.is_file() and target.stat().st_size == info.file_size:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix(target.suffix + ".part")
                with archive.open(info) as source, temporary.open("wb") as destination:
                    while chunk := source.read(4 * 1024 * 1024):
                        destination.write(chunk)
                if temporary.stat().st_size != info.file_size:
                    raise IOError(f"Short extraction: {temporary}")
                temporary.replace(target)
        (args.output / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
