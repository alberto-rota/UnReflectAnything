#!/usr/bin/env python3
"""Download the bounded, curated training corpus used by train_rewrite.yaml.

The script never reads project environment files. It downloads into DATA/datasets
by default, keeps all selected datasets below an estimated 90 GB peak footprint,
and preserves the layouts declared in dataset/wrappers.py.

Examples:
    python scripts/download_datasets.py --dry-run
    python scripts/download_datasets.py --datasets coco ade20k div2k
    python scripts/download_datasets.py --datasets all
"""

from __future__ import annotations

import argparse
import shutil
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Dict, Iterable


DATASET_ROOT = Path(__file__).resolve().parents[1] / "DATA" / "datasets"
DATASET_ESTIMATES_GB = {
    "coco": 40,
    "ade20k": 5,
    "places365": 5,
    "div2k": 9,
    "flickr2k": 18,
    "kvasirseg": 1,
}
DEFAULT_DATASETS = ("coco", "ade20k", "places365", "div2k")


def _download(url: str, destination: Path) -> None:
    """Download one archive atomically, resuming transiently interrupted transfers."""
    if destination.exists():
        valid = (
            zipfile.is_zipfile(destination)
            if destination.suffix == ".zip"
            else tarfile.is_tarfile(destination)
        )
        if valid:
            print(f"Using existing archive: {destination.name}")
            return
        print(f"Removing incomplete archive: {destination.name}")
        destination.unlink()
    print(f"Downloading {url}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(5):
        offset = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(
            url,
            headers={"Range": f"bytes={offset}-"} if offset else {},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                status = response.getcode()
                # A server that ignores Range starts a fresh archive safely.
                append = offset > 0 and status == 206
                with partial.open("ab" if append else "wb") as handle:
                    shutil.copyfileobj(response, handle, length=1024 * 1024)
            valid = (
                zipfile.is_zipfile(partial)
                if destination.suffix == ".zip"
                else tarfile.is_tarfile(partial)
            )
            if not valid:
                raise RuntimeError(
                    f"Downloaded archive is incomplete: {destination.name}"
                )
            partial.replace(destination)
            return
        except Exception as exc:
            if attempt == 4:
                raise
            print(
                f"Download interrupted ({exc}); retrying {destination.name} "
                f"({attempt + 1}/4)."
            )
            time.sleep(2**attempt)


def _safe_members(members: Iterable[tarfile.TarInfo], destination: Path):
    destination = destination.resolve()
    for member in members:
        target = (destination / member.name).resolve()
        if destination not in target.parents and target != destination:
            raise ValueError(
                f"Archive member escapes extraction directory: {member.name}"
            )
        if member.issym() or member.islnk():
            raise ValueError(f"Archive contains unsupported link: {member.name}")
        yield member


def _extract(archive: Path, destination: Path) -> None:
    """Extract zip or tar archives while rejecting path traversal members."""
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as handle:
            for member in handle.infolist():
                target = (destination / member.filename).resolve()
                if (
                    destination.resolve() not in target.parents
                    and target != destination.resolve()
                ):
                    raise ValueError(
                        f"Archive member escapes extraction directory: {member.filename}"
                    )
            handle.extractall(destination)
    else:
        with tarfile.open(archive) as handle:
            handle.extractall(
                destination, members=_safe_members(handle.getmembers(), destination)
            )


def _prepare_destination(destination: Path, force: bool) -> bool:
    marker = destination / ".ura_download_complete"
    if marker.exists() and not force:
        print(f"Skipping existing dataset: {destination}")
        return False
    if not destination.exists():
        return True
    print(f"Removing incomplete dataset: {destination}")
    shutil.rmtree(destination)
    return True


def _mark_complete(destination: Path) -> None:
    (destination / ".ura_download_complete").touch()


def _download_coco(root: Path, archives: Path, force: bool) -> None:
    destination = root / "COCO"
    if not _prepare_destination(destination, force):
        return
    destination.mkdir(parents=True)
    for split in ("train2017", "val2017"):
        archive = archives / f"{split}.zip"
        _download(
            f"https://s3.amazonaws.com/images.cocodataset.org/zips/{split}.zip",
            archive,
        )
        _extract(archive, destination)
    _mark_complete(destination)


def _download_ade20k(root: Path, archives: Path, force: bool) -> None:
    destination = root / "ADE20K"
    if not _prepare_destination(destination, force):
        return
    archive = archives / "ADEChallengeData2016.zip"
    _download(
        "https://data.csail.mit.edu/places/ADEchallenge/ADEChallengeData2016.zip",
        archive,
    )
    with tempfile.TemporaryDirectory(dir=root, prefix=".ade20k-") as tmp:
        staging = Path(tmp)
        _extract(archive, staging)
        images = staging / "ADEChallengeData2016" / "images"
        if not images.is_dir():
            raise RuntimeError(
                "ADE20K archive did not contain ADEChallengeData2016/images"
            )
        destination.mkdir(parents=True)
        shutil.move(str(images), str(destination / "images"))
    _mark_complete(destination)


def _split_flat_images(source: Path, destination: Path, validation_count: int) -> None:
    images = sorted(
        path
        for path in source.rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if len(images) <= validation_count:
        raise RuntimeError(
            f"Expected more than {validation_count} images in {source}, found {len(images)}"
        )
    train_dir = destination / "train"
    val_dir = destination / "val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)
    for index, path in enumerate(images):
        target_dir = val_dir if index < validation_count else train_dir
        shutil.move(str(path), str(target_dir / path.name))


def _download_places365(root: Path, archives: Path, force: bool) -> None:
    destination = root / "PLACES365"
    if not _prepare_destination(destination, force):
        return
    archive = archives / "val_256.tar"
    _download("https://data.csail.mit.edu/places/places365/val_256.tar", archive)
    with tempfile.TemporaryDirectory(dir=root, prefix=".places365-") as tmp:
        staging = Path(tmp)
        _extract(archive, staging)
        source = staging / "val_256"
        if not source.is_dir():
            raise RuntimeError("Places365 archive did not contain val_256")
        _split_flat_images(source, destination, validation_count=2_000)
    _mark_complete(destination)


def _download_div2k(root: Path, archives: Path, force: bool) -> None:
    destination = root / "DIV2K"
    if not _prepare_destination(destination, force):
        return
    destination.mkdir(parents=True)
    for split in ("DIV2K_train_HR", "DIV2K_valid_HR"):
        archive = archives / f"{split}.zip"
        _download(f"https://data.vision.ee.ethz.ch/cvl/DIV2K/{split}.zip", archive)
        _extract(archive, destination)
    _mark_complete(destination)


def _download_flickr2k(root: Path, archives: Path, force: bool) -> None:
    destination = root / "FLICKR2K"
    if not _prepare_destination(destination, force):
        return
    archive = archives / "Flickr2K.tar"
    _download("https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar", archive)
    with tempfile.TemporaryDirectory(dir=root, prefix=".flickr2k-") as tmp:
        staging = Path(tmp)
        _extract(archive, staging)
        source = staging / "Flickr2K"
        if not source.is_dir():
            raise RuntimeError("Flickr2K archive did not contain Flickr2K")
        destination.mkdir(parents=True)
        shutil.move(str(source), str(destination / "Flickr2K_HR"))
    _mark_complete(destination)


def _download_kvasirseg(root: Path, archives: Path, force: bool) -> None:
    destination = root / "KVASIRSEG"
    if not _prepare_destination(destination, force):
        return
    archive = archives / "kvasir-seg.zip"
    _download("https://datasets.simula.no/downloads/kvasir-seg.zip", archive)
    with tempfile.TemporaryDirectory(dir=root, prefix=".kvasirseg-") as tmp:
        staging = Path(tmp)
        _extract(archive, staging)
        source = staging / "Kvasir-SEG" / "images"
        if not source.is_dir():
            raise RuntimeError("Kvasir-SEG archive did not contain Kvasir-SEG/images")
        _split_flat_images(source, destination, validation_count=100)
    _mark_complete(destination)


DOWNLOADERS: Dict[str, Callable[[Path, Path, bool], None]] = {
    "coco": _download_coco,
    "ade20k": _download_ade20k,
    "places365": _download_places365,
    "div2k": _download_div2k,
    "flickr2k": _download_flickr2k,
    "kvasirseg": _download_kvasirseg,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=[*DOWNLOADERS, "all"],
        default=["all"],
        help="Curated datasets to download (default: all).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=DATASET_ROOT,
        help="Dataset root (default: repository DATA/datasets).",
    )
    parser.add_argument(
        "--force", action="store_true", help="Replace an existing selected dataset."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the bounded plan without downloading.",
    )
    parser.add_argument(
        "--max-disk-gb",
        type=float,
        default=350.0,
        help="Refuse selections whose estimated peak exceeds this budget (default: 350).",
    )
    args = parser.parse_args()

    selected = list(DEFAULT_DATASETS) if "all" in args.datasets else args.datasets
    peak_gb = sum(DATASET_ESTIMATES_GB[name] for name in selected)
    if peak_gb > args.max_disk_gb:
        parser.error(
            f"Selected datasets need an estimated {peak_gb} GB peak, over --max-disk-gb={args.max_disk_gb:g}."
        )
    root = args.root.expanduser().resolve()
    free_gb = shutil.disk_usage(root if root.exists() else root.parent).free / 1024**3
    print(f"Dataset root: {root}")
    print(f"Selection: {', '.join(selected)}")
    print(
        f"Estimated peak footprint: {peak_gb} GB (budget: {args.max_disk_gb:g} GB; free: {free_gb:.1f} GB)"
    )
    if free_gb < peak_gb:
        parser.error("Not enough free disk for the selected datasets.")
    if args.dry_run:
        return

    root.mkdir(parents=True, exist_ok=True)
    archives = root / ".archives"
    for name in selected:
        DOWNLOADERS[name](root, archives, args.force)


if __name__ == "__main__":
    main()
