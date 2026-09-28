#!/usr/bin/env python3
"""Acquire the non-surgical expansion with deterministic splits and manifests.

Uses official MIT Places and Oxford DTD sources, plus pinned Hypersim and
Flickr2K mirrors. Never rewrites the original curated datasets. Run again to resume.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import shutil
import sys
import tarfile
import threading
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
GIB = 1024**3
FLICKR_URL = (
    "https://huggingface.co/datasets/yangtao9009/Flickr2K/resolve/"
    "790432e75172aaf1c2c350825fb7b2b821603881/Flickr2K.zip"
)
FLICKR_SHA256 = "6efb757849c39926258108cee2111a9d26976c6e3726a09bf179834f17ba78f8"
HYPERSIM_REPO = "omrastogi/Hypersim-Processed"
HYPERSIM_REVISION = "3acda2f2c9b7c14148f0e71afbd3f132582b3922"
HYPERSIM_SPLITS = {"train": "train", "val": "val", "test": "test"}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


class StorageBudget:
    """Bound total dataset storage, including archives and partial downloads."""

    def __init__(self, root, limit_gb, reserve_gb):
        self.root = root
        self.limit = limit_gb * GIB
        self.reserve = reserve_gb * GIB
        self.used = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
        self.lock = threading.Lock()

    def claim(self, size):
        with self.lock:
            if self.used + size > self.limit:
                raise RuntimeError(
                    "Dataset storage budget reached; increase --max-total-gb to resume"
                )
            if shutil.disk_usage(self.root).free - size < self.reserve:
                raise RuntimeError("Free-space reserve reached")
            self.used += size


def download(url, path, budget, max_bytes=32 * GIB):
    """Range-resume to a temporary file; reject short or oversized responses."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    for attempt in range(5):
        try:
            offset = part.stat().st_size if part.exists() else 0
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={offset}-"} if offset else {}
            )
            with urllib.request.urlopen(req, timeout=90) as response:
                append = response.status == 206 and offset > 0
                if append and not response.headers.get("Content-Range", "").startswith(
                    f"bytes {offset}-"
                ):
                    raise ValueError("Server returned an unexpected byte range")
                start = offset if append else 0
                length = int(response.headers.get("Content-Length", "0"))
                if start + length > max_bytes:
                    raise ValueError(f"Asset exceeds size limit: {url}")
                received = 0
                with part.open("ab" if append else "wb") as handle:
                    while chunk := response.read(1024 * 1024):
                        if start + received + len(chunk) > max_bytes:
                            raise ValueError(f"Asset exceeds size limit: {url}")
                        budget.claim(len(chunk))
                        handle.write(chunk)
                        received += len(chunk)
                if length and received != length:
                    raise IOError(f"Short download: {received}/{length} bytes")
            part.replace(path)
            return path
        except (OSError, ValueError) as exc:
            if attempt == 4:
                raise
            print(f"Retry {path.name}: {exc}", flush=True)
            time.sleep(2**attempt)


def valid_image(path):
    with Image.open(path) as image:
        image.verify()


def copy_stream(stream, target, budget):
    if target.exists():
        valid_image(target)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    with part.open("wb") as handle:
        while chunk := stream.read(1024 * 1024):
            budget.claim(len(chunk))
            handle.write(chunk)
    valid_image(part)
    part.replace(target)


def complete(destination, rows, source):
    counts = defaultdict(int)
    for row in rows:
        if not (destination / row["path"]).is_file():
            raise RuntimeError(f"Missing image: {row['path']}")
        counts[row["split"]] += 1
    write_json(destination / "manifest.json", {"source": source, "images": rows})
    write_json(destination / ".ura_download_complete", dict(counts))
    print(f"COMPLETE {destination.name}: {dict(counts)}", flush=True)


def hypersim(args, budget):
    """Fetch a deterministic frame subset of the pinned Hypersim RGB mirror.

    The mirror ships ~166 RGB frames per scene, but consecutive frames are
    near-duplicate viewpoints of the same synthetic room. Keeping every frame
    would cost ~68 GB while adding almost no scene diversity, so frames are
    spread deterministically across cameras and frame indices instead.
    """
    import huggingface_hub

    destination = args.root / "HYPERSIM"
    destination.mkdir(exist_ok=True)
    spec = {
        "frames_per_scene": args.frames_per_scene,
        "revision": HYPERSIM_REVISION,
        "seed": args.seed,
    }
    selection_path = destination / "selection.json"
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        if selection["spec"] != spec:
            raise ValueError(
                "Existing Hypersim selection differs; use its original frames-per-scene/seed or a separate root"
            )
        rows = selection["images"]
    else:
        api = huggingface_hub.HfApi()
        folders = {
            split: sorted(
                entry.path.rsplit("/", 1)[-1]
                for entry in api.list_repo_tree(
                    HYPERSIM_REPO,
                    path_in_repo=split,
                    revision=HYPERSIM_REVISION,
                    repo_type="dataset",
                )
                if entry.__class__.__name__ == "RepoFolder"
            )
            for split in HYPERSIM_SPLITS
        }
        names = [name for split in HYPERSIM_SPLITS for name in folders[split]]
        if len(set(names)) != len(names):
            raise ValueError("Hypersim scene names repeat across splits")
        for split_a, split_b in (("train", "val"), ("train", "test"), ("val", "test")):
            if set(folders[split_a]) & set(folders[split_b]):
                raise ValueError(
                    f"Hypersim scene overlap between {split_a} and {split_b}"
                )

        def scan(item):
            scene, split = item
            entries = [
                entry
                for entry in api.list_repo_tree(
                    HYPERSIM_REPO,
                    path_in_repo=f"{HYPERSIM_SPLITS[split]}/{scene}",
                    revision=HYPERSIM_REVISION,
                    repo_type="dataset",
                )
                if entry.__class__.__name__ == "RepoFile"
                and entry.path.rsplit("/", 1)[-1].startswith("rgb_")
            ]
            return scene, [entry.path.rsplit("/", 1)[-1] for entry in entries]

        inventory = {}
        scene_split = {
            scene: split for split in HYPERSIM_SPLITS for scene in folders[split]
        }
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for scene, scene_frames in pool.map(scan, sorted(scene_split.items())):
                inventory[scene] = scene_frames
        rows = []
        for split in HYPERSIM_SPLITS:
            for scene in folders[split]:
                candidates = inventory.get(scene)
                if not candidates:
                    raise ValueError(f"No RGB frames listed for scene {scene}")
                ranked = sorted(
                    candidates,
                    key=lambda name: hashlib.sha256(
                        f"{args.seed}/{scene}/{name}".encode()
                    ).digest(),
                )
                keep = min(args.frames_per_scene, len(ranked))
                stride = max(len(ranked) // keep, 1)
                chosen = sorted(ranked[::stride][:keep])
                for name in chosen:
                    rows.append(
                        {
                            "scene": scene,
                            "frame": name,
                            "split": split,
                            "path": f"{split}/rgb/{scene}__{name}",
                        }
                    )
        write_json(
            selection_path,
            {
                "spec": spec,
                "repo": HYPERSIM_REPO,
                "revision": HYPERSIM_REVISION,
                "scenes": {split: folders[split] for split in HYPERSIM_SPLITS},
                "selection": "hash-ranked frames, evenly strided per scene",
                "images": rows,
            },
        )

    def fetch(row):
        path = destination / row["path"]
        url = (
            f"https://huggingface.co/datasets/{HYPERSIM_REPO}/resolve/"
            f"{HYPERSIM_REVISION}/{HYPERSIM_SPLITS[row['split']]}/{row['scene']}/{row['frame']}"
        )
        try:
            download(url, path, budget, 32 * 1024**2)
            try:
                valid_image(path)
            except (OSError, SyntaxError):
                path.unlink(missing_ok=True)
                raise
            return None
        except Exception as exc:
            return {"path": row["path"], "error": str(exc)}

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(rows), 200):
            failures.extend(
                result
                for result in pool.map(fetch, rows[start : start + 200])
                if result
            )
            print(
                f"Hypersim {min(start + 200, len(rows))}/{len(rows)}, failures={len(failures)}",
                flush=True,
            )
            write_json(
                destination / "progress.json",
                {
                    "processed": min(start + 200, len(rows)),
                    "total": len(rows),
                    "failures": len(failures),
                },
            )
            if failures and any(
                "budget" in r["error"] or "reserve" in r["error"]
                for r in failures[-200:]
            ):
                break
    write_json(destination / "failures.json", failures)
    if failures:
        raise RuntimeError(
            f"Hypersim incomplete: {len(failures)} failures; rerun to retry"
        )
    complete(
        destination,
        rows,
        {
            "repo": HYPERSIM_REPO,
            "revision": HYPERSIM_REVISION,
            "license": "Hypersim (CC BY-SA 3.0), RGB only",
            "frames_per_scene": args.frames_per_scene,
        },
    )


def places(args, budget):
    """Keep the exact existing train/val assignment to avoid resolution-version leakage."""
    source = args.root / "PLACES365"
    split_by_name = {
        p.name: split
        for split in ("train", "val")
        for p in (source / split).glob("*.jpg")
    }
    if len(split_by_name) != 36500:
        raise ValueError(
            "Expected the existing 36,500-image Places split before creating its high-resolution counterpart"
        )
    url = "https://data.csail.mit.edu/places/places365/val_large.tar"
    archive = download(url, args.root / ".archives" / "places-val-large.tar", budget)
    destination = args.root / "PLACES365_HR"
    rows = []
    with tarfile.open(archive) as handle:
        for member in handle:
            name = Path(member.name).name
            if not member.isfile() or name not in split_by_name:
                continue
            split = split_by_name[name]
            relative = f"{split}/{name}"
            with handle.extractfile(member) as stream:
                copy_stream(stream, destination / relative, budget)
            rows.append({"path": relative, "split": split})
    if len(rows) != len(split_by_name):
        raise ValueError(
            "High-resolution Places archive does not match existing image IDs"
        )
    complete(destination, rows, url)


def flickr(args, budget):
    archive = download(
        FLICKR_URL, args.root / ".archives" / "Flickr2K-mirror.zip", budget
    )
    print("Verifying pinned Flickr2K archive SHA256", flush=True)
    with archive.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != FLICKR_SHA256:
        raise ValueError("Flickr2K checksum mismatch")
    destination = args.root / "FLICKR2K_EXPANDED"
    rows = []
    with zipfile.ZipFile(archive) as handle:
        members = [
            m
            for m in handle.namelist()
            if m.lower().endswith(".png")
            and Path(m).parts
            and Path(m).parts[0].lower() in {"flickr2k", "flickr2k_hr"}
        ]
        if len(members) != 2650:
            raise ValueError(
                f"Expected 2650 HR PNGs, found {len(members)}; inspect archive layout"
            )
        members.sort(key=lambda s: hashlib.sha256(f"{args.seed}/{s}".encode()).digest())
        for index, member in enumerate(members):
            split = "val" if index < 150 else "train"
            relative = f"{split}/{Path(member).name}"
            with handle.open(member) as stream:
                copy_stream(stream, destination / relative, budget)
            rows.append({"path": relative, "split": split, "archive_member": member})
    complete(
        destination, rows, {"url": FLICKR_URL, "sha256": digest, "seed": args.seed}
    )


def dtd(args, budget):
    url = "https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz"
    archive = download(url, args.root / ".archives" / "dtd-r1.0.1.tar.gz", budget)
    destination = args.root / "DTD"
    rows = []
    with tarfile.open(archive) as handle:
        for split in ("train", "val", "test"):
            with handle.extractfile(f"dtd/labels/{split}1.txt") as labels:
                names = labels.read().decode().splitlines()
            for name in names:
                category, filename = name.split("/")
                relative = f"{split}/{category}__{filename}"
                with handle.extractfile(f"dtd/images/{name}") as stream:
                    copy_stream(stream, destination / relative, budget)
                rows.append({"path": relative, "split": split, "category": category})
    if len(rows) != 5640:
        raise ValueError(f"Unexpected DTD count: {len(rows)}")
    complete(destination, rows, {"url": url, "official_split": 1})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["hypersim", "places", "flickr", "dtd"],
        default=["dtd", "places", "flickr", "hypersim"],
    )
    parser.add_argument("--root", type=Path, default=ROOT / "DATA/datasets")
    parser.add_argument(
        "--frames-per-scene",
        type=int,
        default=8,
        help="Hypersim RGB frames kept per scene; consecutive frames are near-duplicates",
    )
    parser.add_argument("--seed", type=int, default=20260925)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--max-total-gb", type=float, default=250)
    parser.add_argument("--reserve-gb", type=float, default=100)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify completed expansion manifests and split membership without downloading",
    )
    args = parser.parse_args()
    if min(args.frames_per_scene, args.workers, args.max_total_gb) <= 0:
        parser.error("Frames per scene, workers and budget must be positive")
    if args.dry_run:
        print(json.dumps(vars(args), default=str, indent=2))
        return
    if args.verify:
        locations = {
            "dtd": "DTD",
            "places": "PLACES365_HR",
            "flickr": "FLICKR2K_EXPANDED",
            "hypersim": "HYPERSIM",
        }
        for name in args.datasets:
            directory = args.root / locations[name]
            if not (directory / ".ura_download_complete").exists():
                raise SystemExit(f"NOT READY: {name}; missing completion marker")
            manifest = json.loads((directory / "manifest.json").read_text())
            paths = [row["path"] for row in manifest["images"]]
            if len(paths) != len(set(paths)):
                raise SystemExit(f"Duplicate manifest paths: {name}")
            ids = [
                (row.get("scene", ""), Path(row["path"]).name)
                for row in manifest["images"]
            ]
            if len(ids) != len(set(ids)):
                raise SystemExit(f"Image identity appears in multiple splits: {name}")
            if name == "hypersim":
                scenes = defaultdict(set)
                for row in manifest["images"]:
                    scenes[row["split"]].add(row["scene"])
                overlap = (
                    set.intersection(
                        *(scenes[split] for split in scenes if len(scenes) > 1)
                    )
                    if len(scenes) > 1
                    else set()
                )
                if overlap:
                    raise SystemExit(
                        f"Scene leak across Hypersim splits: {sorted(overlap)[:5]}"
                    )
            counts = defaultdict(int)
            for row in manifest["images"]:
                path = directory / row["path"]
                if not path.is_file() or path.stat().st_size == 0:
                    raise SystemExit(f"Missing/empty image: {path}")
                counts[row["split"]] += 1
            if dict(counts) != json.loads(
                (directory / ".ura_download_complete").read_text()
            ):
                raise SystemExit(f"Completion counts do not match manifest: {name}")
            print(f"VERIFIED {name}: {dict(counts)}")
        return
    args.root.mkdir(parents=True, exist_ok=True)
    lock = (args.root / ".expansion.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    log = (args.root / "expansion.log").open("a", buffering=1)

    class Tee:
        def write(self, text):
            sys.__stdout__.write(text)
            log.write(text)

        def flush(self):
            sys.__stdout__.flush()
            log.flush()

    sys.stdout = Tee()
    budget = StorageBudget(args.root, args.max_total_gb, args.reserve_gb)
    failures = {}
    active = list(dict.fromkeys(args.datasets))
    write_json(
        args.root / "expansion_status.json",
        {"active": active, "datasets": args.datasets, "failures": failures},
    )

    def acquire(name):
        print(f"START {name}", flush=True)
        {"hypersim": hypersim, "places": places, "flickr": flickr, "dtd": dtd}[name](
            args, budget
        )

    with ThreadPoolExecutor(max_workers=len(active)) as pool:
        pending = {pool.submit(acquire, name): name for name in active}
        for future in as_completed(pending):
            name = pending[future]
            try:
                future.result()
            except Exception as exc:
                failures[name] = str(exc)
                print(f"INCOMPLETE {name}: {exc}", flush=True)
            active.remove(name)
            write_json(
                args.root / "expansion_status.json",
                {"active": active, "datasets": args.datasets, "failures": failures},
            )
    write_json(
        args.root / "expansion_status.json",
        {"datasets": args.datasets, "failures": failures},
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
