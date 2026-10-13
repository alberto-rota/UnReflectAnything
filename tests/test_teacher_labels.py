import os
import random

import numpy as np
import torch
from PIL import Image

from dataset.augment import TrainAugment
from dataset.unreflectdataset import UnReflectAnything_Dataset


def _toy(tmp_path, n=3, h=60, w=90):
    rgb_dir = tmp_path / "data" / "scene" / "rgb"
    rgb_dir.mkdir(parents=True)
    maps = tmp_path / "maps" / "TOY" / "scene" / "rgb"
    maps.mkdir(parents=True)
    for i in range(n):
        img = np.zeros((h, w, 3), np.uint8)
        img[:, : w // 2] = 255  # left half bright
        Image.fromarray(img).save(rgb_dir / f"{i}.png")
        if i < n - 1:  # the last frame has no map
            m = np.zeros((h // 3, w // 3), np.uint8)
            m[:, : w // 6] = 255  # low-resolution map of the same left half
            Image.fromarray(m).save(maps / f"{i}.png")
    return str(tmp_path / "data"), str(tmp_path / "maps")


def _dataset(root, maps, **kw):
    return UnReflectAnything_Dataset(
        root,
        dataset_name="TOY",
        teacher_maps_dir=maps,
        load_rgb_only=True,
        target_size=(32, 32),
        resize_mode="resize+crop",
        use_cache=False,
        **kw,
    )


def test_teacher_map_is_upsampled_and_follows_the_frame_geometry(tmp_path):
    root, maps = _toy(tmp_path)
    ds = _dataset(root, maps)
    assert len(ds) == 3
    s = ds[0]
    assert s["teacher_valid"] and s["teacher_highlight"].shape == (1, 32, 32)
    # resize+crop: the map's bright half lines up with the photo's bright half
    bright = s["raw"].mean(0) > 0.5
    assert torch.equal(s["teacher_highlight"][0] > 0.5, bright)
    missing = ds[2]
    assert not missing["teacher_valid"] and missing["teacher_highlight"].abs().sum() == 0


def test_teacher_map_follows_augmentation(tmp_path):
    root, maps = _toy(tmp_path)
    aug = TrainAugment(hflip=1.0, random_resized_crop={"SCALE": (0.5, 0.5), "PROB": 1.0})
    ds = _dataset(root, maps, transform=aug)
    random.seed(0)
    torch.manual_seed(0)
    s = ds[0]
    bright = s["raw"].mean(0) > 0.5
    # Same crop and flip as the photo (bilinear edges may differ by a column).
    agree = ((s["teacher_highlight"][0] > 0.5) == bright).float().mean()
    assert agree > 0.95


def test_teacher_maps_only_keeps_mapped_frames(tmp_path):
    root, maps = _toy(tmp_path)
    ds = _dataset(root, maps, teacher_maps_only=True)
    assert len(ds) == 2
    assert all(os.path.exists(ds.teacher_map_path(p[0])) for p in ds.scene_pairs)


def test_teacher_radiance_floor_is_a_lower_bound():
    from losses import UnReflectLoss

    loss = UnReflectLoss(weight_teacher_radiance=1.0)
    b, h, w = 1, 16, 16
    floor = torch.zeros(b, 1, h, w)
    floor[..., 4:8, 4:8] = 0.2
    gt = {"teacher_radiance_floor": floor, "rgb_highlighted": torch.full((b, 3, h, w), 0.5)}
    out = {}
    loss._unmix_losses(out, {"radiance": torch.zeros(b, 3, h, w)}, gt, torch.ones(b, 1, h, w))
    assert abs(float(out["TeacherRadiance"]) - 0.2) < 1e-6  # short by the whole floor
    above = torch.full((b, 3, h, w), 0.5)  # more than the floor is never penalised
    loss._unmix_losses(out, {"radiance": above}, gt, torch.ones(b, 1, h, w))
    assert float(out["TeacherRadiance"]) == 0
