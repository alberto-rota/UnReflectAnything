import os

import numpy as np
import pytest
import torch
from PIL import Image

from utilities import real_paired_eval


def _write(path, array):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray((np.clip(array, 0, 1) * 255).astype(np.uint8)).save(path)


@pytest.fixture
def benchmark(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    base = tmp_path / "EVAL_ONLY" / "TOY" / "test"
    for i in range(3):
        diffuse = rng.uniform(0.2, 0.5, (40, 60, 3))
        mask = np.zeros((40, 60), bool)
        mask[10:20, 20:30] = True
        rgb = diffuse + 0.4 * mask[..., None]
        _write(base / "rgb" / f"{i}.png", rgb)
        _write(base / "diffuse" / f"{i}.png", diffuse)
        _write(base / "mask" / f"{i}.png", mask.astype(float))
    monkeypatch.setattr(real_paired_eval, "ROOT", str(tmp_path / "EVAL_ONLY"))
    return real_paired_eval.list_pairs("TOY")


def test_identity_model_scores_the_do_nothing_baseline(benchmark):
    def identity(rgb):
        assert rgb.shape[-2:] == (80, 80)
        bright = (rgb.amax(1, keepdim=True) > 0.6).float()
        return {"diffuse": rgb, "highlight": bright}

    scores, panels = real_paired_eval.evaluate(identity, benchmark, 0.5, 80, torch.device("cpu"), panels=2)
    assert len(benchmark) == 3 and len(panels) == 2
    assert scores["psnr"] == pytest.approx(scores["psnr_input"], abs=1e-4)
    assert scores["recall"] > 0.8 and scores["precision"] > 0.8 and scores["ber"] < 10
    assert panels[0].shape == (3, 40, 300)


def test_perfect_removal_beats_input(benchmark):
    def oracle(rgb):
        return {"diffuse": rgb.clamp(max=0.55), "highlight": torch.zeros_like(rgb[:, :1])}

    scores, _ = real_paired_eval.evaluate(oracle, benchmark, 0.5, 80, torch.device("cpu"))
    assert scores["psnr"] > scores["psnr_input"] + 2
    assert scores["psnr_mask"] > scores["psnr_mask_input"] + 2
    assert scores["recall"] == 0 and "precision" not in scores


def test_eval_only_datasets_are_refused_for_training():
    from dataset.wrappers import DATASET_DEFAULTS

    assert DATASET_DEFAULTS["SHIQ"]["EVAL_ONLY"] and DATASET_DEFAULTS["PSD"]["EVAL_ONLY"]
    assert "EVAL_ONLY" in DATASET_DEFAULTS["PSD"]["ROOT_DIR"]


def test_dim_highlight_band_marks_dim_spots_on_glossy_material_only():
    from utilities.real_highlights import dim_highlight_band

    rgb = torch.full((2, 3, 64, 64), 0.3)
    rgb[:, :, 30:34, 30:34] = 0.6  # a dim highlight: well below the 0.9 threshold
    gloss = torch.ones(2, 1, 64, 64)
    gloss[1] = 0.0  # second image: a matte material
    band = dim_highlight_band(rgb, gloss, dict(SPOT_CONTRAST=0.08, MIN_GLOSS=0.3, GROW=2))
    assert band[0, 0, 32, 32] and not band[1].any()
    assert not band[0, 0, 5, 5]  # flat surroundings stay supervised
    rgb[:, 0, 30:34, 30:34] = 0.9  # a red spot is not whiter than its surroundings
    whiter = dim_highlight_band(rgb, gloss, dict(SPOT_CONTRAST=0.08, MIN_GLOSS=0.3, WHITER=True))
    assert not whiter[0, 0, 32, 32]


def test_tiled_feeds_fixed_square_windows_and_blends_without_seams():
    seen = []

    def model(rgb):
        seen.append(tuple(rgb.shape[-2:]))
        return {"diffuse": rgb * 0.5, "highlight": torch.ones_like(rgb[:, :1])}

    x = torch.rand(1, 3, 32, 75)
    out = real_paired_eval.tiled(model, x, 32)
    assert set(seen) == {(32, 32)} and len(seen) == 3
    assert torch.allclose(out["diffuse"], x * 0.5, atol=1e-6)
    assert torch.allclose(out["highlight"], torch.ones(1, 1, 32, 75))
    assert real_paired_eval.windows(32, 32) == [0]
