#!/usr/bin/env python3
"""Download the public surgical / endoscopic training sets and lay them out
for dataset/wrappers.py (<ROOT>/<sequence>/<RGB_DIR_NAME>/*).

All sets come from ungated Hugging Face mirrors (the original hosts need a
registration or are slow from here). Licences are the original ones, all
research-only or attribution:

    CHOLECSEG8K   laparoscopic cholecystectomy, 8080 frames from Cholec80
                  videos 01-55 (disjoint from the benchmark's Cholec80 70-80).
                  CC BY-NC-SA 4.0. Mirror: minwoosun/CholecSeg8k.
    ENDOVIS18     robotic (da Vinci) porcine nephrectomy, EndoVis 2018 scene
                  segmentation, left frames. Challenge terms (research).
                  Mirror: BeileiCui/EndoVis18.
    HAMLYN        in vivo laparoscopy / endoscopy, rectified left frames
                  (Recasens et al. 2021). Mirror: Recasens/HamlynRectifiedDataset.
    HYPERKVASIR   gastro-intestinal endoscopy (upper + lower GI), 10662
                  labelled frames. CC BY 4.0. Mirror: sahilur/hyper-kvasir-labeled-images.
    C3VD          colonoscopy of silicone colon phantoms with a clinical
                  colonoscope, every 4th frame. Mirror: BeileiCui/C3VD.

Not downloaded on purpose: SCARED, StereoMIS and Cholec80 70-80 are
benchmark test data (DATA/benchmark).

Usage:
    python scripts/download_surgical_datasets.py               # all
    python scripts/download_surgical_datasets.py --datasets hamlyn c3vd
    python scripts/download_surgical_datasets.py --organize-only
"""

from __future__ import annotations

import argparse
import os
import shutil
import time
import zipfile
from pathlib import Path

DATASET_ROOT = Path(__file__).resolve().parents[1] / "DATA" / "datasets"
C3VD_STRIDE = 4  # consecutive colonoscope frames are near duplicates


def _retry(fn, attempts=12, wait=330):
    """Hugging Face rate-limits listings of many-file repos (1000 calls / 5 min)."""
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - network errors of any kind
            if i == attempts - 1:
                raise
            print(f"  retry in {wait}s after: {str(exc).splitlines()[0][:120]}")
            time.sleep(wait)


def fetch(name: str, raw: Path) -> None:
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    dst = raw / name
    if name == "cholecseg8k":
        _retry(lambda: hf_hub_download("minwoosun/CholecSeg8k", "data/CholecSeg8k.zip",
                                       repo_type="dataset", local_dir=dst))
    elif name == "hamlyn":
        _retry(lambda: snapshot_download("Recasens/HamlynRectifiedDataset", repo_type="dataset",
                                         local_dir=dst, max_workers=4))
    elif name == "endovis18":
        _retry(lambda: snapshot_download("BeileiCui/EndoVis18", repo_type="dataset", local_dir=dst,
                                         allow_patterns=["*/left_frames/*"], max_workers=2))
    elif name == "hyperkvasir":
        _retry(lambda: snapshot_download("sahilur/hyper-kvasir-labeled-images", repo_type="dataset",
                                         local_dir=dst, max_workers=4))
    elif name == "c3vd":
        files = _retry(lambda: HfApi().list_repo_files("BeileiCui/C3VD", repo_type="dataset"))
        keep = [f for f in files if f.endswith("_color.png")
                and int(f.rsplit("/", 1)[-1].split("_")[0]) % C3VD_STRIDE == 0]
        _retry(lambda: snapshot_download("BeileiCui/C3VD", repo_type="dataset", local_dir=dst,
                                         allow_patterns=keep, max_workers=2))
    else:
        raise ValueError(name)


def _extract(zf: zipfile.ZipFile, member: str, target: Path) -> None:
    """Write one member to a path we chose (never a path taken from the archive)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    with zf.open(member) as src, open(target, "wb") as out:
        shutil.copyfileobj(src, out)


def _move_tree(files, dst_of) -> int:
    n = 0
    for f in files:
        target = dst_of(f)
        if target is None:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            os.link(f, target) if f.stat().st_dev == target.parent.stat().st_dev else shutil.copy2(f, target)
        n += 1
    return n


def organize(name: str, raw: Path, root: Path) -> int:
    src = raw / name
    if name == "cholecseg8k":
        out = root / "CHOLECSEG8K"
        n = 0
        with zipfile.ZipFile(src / "data" / "CholecSeg8k.zip") as zf:
            for m in zf.namelist():
                parts = m.split("/")
                if len(parts) != 4 or not parts[3].endswith(".png"):
                    continue
                video, clip, fname = parts[1], parts[2], parts[3]
                stem = fname[: -len(".png")]
                if stem.endswith("_endo"):
                    folder, base = "rgb", stem[: -len("_endo")]
                elif stem.endswith("_endo_watershed_mask"):
                    # Per-class label ids; scripts/notebooks use them to check
                    # the instrument/tissue material split. The loader ignores it.
                    folder, base = "labels", stem[: -len("_endo_watershed_mask")]
                else:
                    continue
                _extract(zf, m, out / video / folder / f"{clip}_{base}.png")
                n += folder == "rgb"
        return n
    if name == "hamlyn":
        out = root / "HAMLYN"
        n = 0
        for z in sorted(src.glob("rectified*.zip")):
            with zipfile.ZipFile(z) as zf:
                for m in zf.namelist():
                    parts = m.split("/")
                    if len(parts) == 3 and parts[1] == "image01" and parts[2].endswith(".jpg"):
                        _extract(zf, m, out / z.stem / "image01" / parts[2])
                        n += 1
        return n
    if name == "endovis18":
        out = root / "ENDOVIS18"
        files = sorted(src.glob("*/seq_*/left_frames/*.png"))
        return _move_tree(files, lambda f: out / f"{f.parents[2].name}_{f.parents[1].name}" / "rgb" / f.name)
    if name == "hyperkvasir":
        out = root / "HYPERKVASIR"
        n = 0
        for split in ("train", "valid", "test"):
            z = src / f"{split}.zip"
            if not z.exists():
                continue
            with zipfile.ZipFile(z) as zf:
                for m in zf.namelist():
                    parts = m.split("/")
                    if len(parts) == 3 and parts[2].lower().endswith(".jpg"):
                        _extract(zf, m, out / split / "rgb" / f"{parts[1]}__{parts[2]}")
                        n += 1
        return n
    if name == "c3vd":
        out = root / "C3VD"
        files = sorted(src.glob("*/*_color.png"))
        return _move_tree(files, lambda f: out / f.parent.name / "color" / f.name.replace("_color", ""))
    raise ValueError(name)


ALL = ("cholecseg8k", "endovis18", "hamlyn", "hyperkvasir", "c3vd")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=list(ALL), choices=ALL)
    p.add_argument("--root", type=Path, default=DATASET_ROOT)
    p.add_argument("--organize-only", action="store_true")
    args = p.parse_args()
    raw = args.root / ".archives" / "surgical"
    for name in args.datasets:
        if not args.organize_only:
            print(f"[{name}] fetching")
            fetch(name, raw)
        print(f"[{name}] organizing")
        print(f"[{name}] {organize(name, raw, args.root)} frames")


if __name__ == "__main__":
    main()
