"""Unmix-then-inpaint composite and its losses (CPU, no backbone)."""

import types

import torch

from losses import UnReflectLoss
from utilities.specular_rendering import compose_sensor


def _composite_owner(**cfg):
    from models import UnReflect_Model_TokenInpainter as Model

    owner = types.SimpleNamespace(
        unmix_cfg={"enabled": True, **cfg}, pixel_refiner=None
    )
    return lambda *a: Model._unmix_composite(owner, *a)


def test_unmix_inverts_unclipped_highlight_exactly():
    torch.manual_seed(0)
    # Mid-tones: nothing clips and the radiance never dominates the pixel.
    clean = 0.3 + torch.rand(1, 3, 32, 32) * 0.3
    radiance = torch.zeros(1, 3, 32, 32)
    radiance[..., 8:24, 8:24] = 0.2
    highlighted, _, _, _ = compose_sensor(clean, radiance, torch.zeros(1, 3, 32, 32))
    composite = _composite_owner()
    out = composite(
        highlighted,
        torch.zeros_like(clean),  # an inpaint path that would be visibly wrong
        radiance,
        torch.ones(1, 1, 2, 2),
    )
    assert out["inpaint_weight"].max() == 0
    assert torch.allclose(out["diffuse"], clean, atol=1e-4)


def test_clipped_core_uses_inpaint_and_blends_smoothly():
    clean = torch.full((1, 3, 64, 64), 0.6)
    radiance = torch.zeros(1, 3, 64, 64)
    radiance[..., 24:40, 24:40] = 1.0  # saturates the sensor
    highlighted, _, _, _ = compose_sensor(clean, radiance, torch.zeros(1, 3, 64, 64))
    composite = _composite_owner()
    inpainted = torch.full_like(clean, 0.6)
    out = composite(highlighted, inpainted, radiance, torch.ones(1, 1, 4, 4))
    weight = out["inpaint_weight"]
    assert weight[..., 32, 32] == 1
    assert weight[..., 0, 0] == 0
    # Feathered: there are intermediate weights, no single-pixel step to 0.
    assert ((weight > 0.05) & (weight < 0.95)).any()
    assert torch.allclose(out["diffuse"], clean, atol=1e-4)


def test_bright_white_surface_without_radiance_is_untouched():
    white = torch.ones(1, 3, 32, 32)
    composite = _composite_owner()
    out = composite(
        white, torch.zeros_like(white), torch.zeros(1, 3, 32, 32), torch.ones(1, 1, 2, 2)
    )
    assert out["inpaint_weight"].max() == 0
    assert torch.allclose(out["diffuse"], white)


def test_unmix_losses_and_dataset_hole_bound():
    loss = UnReflectLoss(
        weight_radiance=1.0,
        weight_unmix=1.0,
        weight_diffuse_region=1.0,
        weight_diffuse_grad_region=1.0,
        weight_dataset_hole_brightness=1.0,
    )
    b, h, w = 2, 32, 32
    clean = torch.full((b, 3, h, w), 0.4)
    hole = torch.zeros(b, 1, h, w, dtype=torch.bool)
    hole[..., 10:20, 10:20] = True
    pred = {
        "diffuse": torch.ones(b, 3, h, w),  # white fill: must be penalized
        "diffuse_unmixed": clean.clone(),
        "radiance": torch.zeros(b, 3, h, w),
        "inpaint_weight": torch.zeros(b, 1, h, w),
    }
    gt = {
        "diffuse": clean,
        "rgb_highlighted": clean,
        "radiance_target": torch.zeros(b, 3, h, w),
        "repair_region": hole.clone(),
        "dataset_hole": hole,
    }
    out = {}
    loss._unmix_losses(out, pred, gt, torch.ones(b, 1, h, w))
    assert out["Radiance"] == 0 and out["Unmix"] == 0
    assert out["DiffuseRegion"] > 0
    assert out["DatasetHoleBrightness"] > 0.4  # 1.0 vs ring luma <= 0.4
    pred["diffuse"] = clean.clone()
    loss._unmix_losses(out, pred, gt, torch.ones(b, 1, h, w))
    assert out["DatasetHoleBrightness"] == 0
