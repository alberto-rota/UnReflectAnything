"""Precompute Marigold teacher highlight maps for a fixed subset of training frames.

    PYTHONPATH=tmp/teachers/site python scripts/precompute_teacher_maps.py <config.yaml> <maps_dir> \\
        [--per-dataset COCO=6000,ADE20K=3000,...] [--resolution 384] [--steps 1] [--max-minutes 100] [--shard k/n]

Writes <maps_dir>/<DATASET>/<raw path relative to the dataset root>.png: the
teacher score (scripts/teacher_maps.py marigold_score) of the whole original
frame at --resolution long side, the photo-excess score in <maps_dir> and the
residual-layer score in <maps_dir>_res (one Marigold pass, both kept); the training loader upsamples it and applies
the frame's own resize, crop and augmentation (TEACHER_LABELS, dataset
teacher_maps_dir). The subset is a prefix of one fixed shuffle of each
dataset's training frames, so a larger --per-dataset extends a smaller one. Maps already written
are skipped, and the script stops after --max-minutes, so it runs in short
resumable chunks on the shared GPU; with TEACHER_LABELS.ONLY_MAPPED training
uses exactly the frames that have a map.
"""

import argparse
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

import numpy as np
from PIL import Image

from teacher_maps import marigold_teacher
from utilities.config import _load_config_yaml, create_datasets_from_config, load_and_process_config

DEFAULT = "COCO=6000,ADE20K=3000,PLACES365=3000,SCANNET=1500,DIV2K=800"


def training_frames(config_path, names):
    """{dataset name: training dataset} as training builds them (splits, subsampling, filters)."""
    params = _load_config_yaml(Path(config_path).resolve())["parameters"]
    flat = {k: v.get("value") for k, v in params.items() if v is not None}
    flat.update(NO_WANDB=True, MLCP_ENABLED=False, INIT_WEIGHTS=None)
    flat["TEACHER_LABELS"] = {"ENABLED": False}  # list every frame, mapped or not
    cfg = load_and_process_config(config_path=config_path, config=flat)
    built = create_datasets_from_config(cfg, dataset_names=list(names))
    train = built["Training"]
    parts = getattr(train, "datasets", [train])
    return {d.dataset_name: d for d in parts if d.dataset_name in names}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    p.add_argument("maps_dir")
    p.add_argument("--per-dataset", default=DEFAULT, help="NAME=frames,... (0 = all)")
    p.add_argument("--resolution", type=int, default=384)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-minutes", type=float, default=100.0)
    p.add_argument("--shard", default="0/1", help="k/n: compute every n-th missing map from the k-th (parallel workers)")
    a = p.parse_args()
    budget = {k: int(v) for k, v in (kv.split("=") for kv in a.per_dataset.split(","))}
    datasets = training_frames(a.config, budget)
    maps_dir = os.path.expandvars(a.maps_dir).rstrip("/")
    todo = []
    for name, n in budget.items():
        if name not in datasets:
            print(f"{name}: not among the config's training datasets, skipped", flush=True)
            continue
        ds = datasets[name]
        ds.teacher_maps_dir = maps_dir
        raws = sorted(pair[0] for pair in ds.scene_pairs)
        # One fixed shuffle, then a prefix: a larger --per-dataset extends a
        # smaller one, so earlier maps stay part of the subset.
        random.Random(a.seed).shuffle(raws)
        raws = raws[:n] if n else raws
        missing = []
        for r in raws:
            outs = {"": ds.teacher_map_path(r)}
            outs["_res"] = maps_dir + "_res" + outs[""][len(maps_dir):]
            if not all(os.path.exists(o) for o in outs.values()):
                missing.append((r, outs))
        print(f"{name}: {len(raws)} frames in the subset, {len(missing)} to compute", flush=True)
        todo += missing
    k, n = map(int, a.shard.split("/"))
    todo = todo[k::n]
    if not todo:
        print("all maps present", flush=True)
        return
    run = marigold_teacher("cuda", a.resolution, a.steps)
    t0 = time.time()
    done = 0
    for raw, outs in todo:
        if (time.time() - t0) / 60 > a.max_minutes:
            print(f"time budget reached: {done} maps written, {len(todo) - done} left (run again to resume)", flush=True)
            return
        rgb = np.asarray(Image.open(raw).convert("RGB"), np.float32) / 255.0
        scores = run(rgb)
        for suffix, out in outs.items():
            os.makedirs(os.path.dirname(out), exist_ok=True)
            tmp = out + ".tmp.png"
            Image.fromarray((np.clip(scores[suffix], 0, 1) * 255).round().astype(np.uint8)).save(tmp)
            os.replace(tmp, out)  # never leave a half-written map behind
        done += 1
        if done % 500 == 0:
            print(f"{done}/{len(todo)} maps, {(time.time() - t0) / done:.2f} s/frame", flush=True)
    print(f"done: {done} maps, {(time.time() - t0) / max(1, done):.2f} s/frame", flush=True)


if __name__ == "__main__":
    main()
