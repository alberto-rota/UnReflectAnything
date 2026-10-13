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
    owner._unmix_lost = lambda *a: Model._unmix_lost(owner, *a)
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


def test_patch_feather_removes_square_steps():
    # Lost region crossing into a patch that was not replaced.
    clean = torch.full((1, 3, 64, 64), 0.6)
    radiance = torch.zeros(1, 3, 64, 64)
    radiance[..., 20:44, 20:44] = 1.0
    highlighted, _, _, _ = compose_sensor(clean, radiance, torch.zeros(1, 3, 64, 64))
    patches = torch.zeros(1, 1, 4, 4)
    patches[..., :, :2] = 1  # left half replaced (16 px patches)
    hard = _composite_owner()(highlighted, clean, radiance, patches)["inpaint_weight"]
    soft = _composite_owner(patch_feather=6, smooth_feather=True)(
        highlighted, clean, radiance, patches
    )[
        "inpaint_weight"
    ]
    row = 32
    assert hard[0, 0, row, 31] == 1 and hard[0, 0, row, 32] == 0  # hard cut at x=32
    step_soft = (soft[0, 0, row, 1:] - soft[0, 0, row, :-1]).abs().max()
    assert step_soft < 0.2
    assert soft[0, 0, row, 24] == 1  # interior untouched


def test_radiance_chroma_loss_grades_tint_not_strength():
    loss = UnReflectLoss(weight_radiance_chroma=1.0)
    b, h, w = 1, 8, 8
    target = torch.zeros(b, 3, h, w)
    target[..., 2:6, 2:6] = torch.tensor([0.05, 0.05, 0.05]).view(1, 3, 1, 1)  # faint white
    gt = {"radiance_target": target}
    valid = torch.ones(b, 1, h, w)

    def chroma(pred_rgb):
        pred = {"radiance": target * 0 + pred_rgb.view(1, 3, 1, 1) * (target > 0)}
        return float(loss._unmix_losses({}, pred, gt, valid)["RadianceChroma"])

    assert chroma(torch.tensor([0.10, 0.10, 0.10])) < 1e-6  # brighter, same colour
    assert chroma(torch.tensor([0.08, 0.04, 0.03])) > 0.2  # warm tint


def test_smooth_feather_has_no_step_at_core_edge():
    from models import UnReflect_Model_TokenInpainter as Model

    clean = torch.full((1, 3, 64, 64), 0.6)
    radiance = torch.zeros(1, 3, 64, 64)
    radiance[..., 20:44, 20:44] = 1.0
    highlighted, _, _, _ = compose_sensor(clean, radiance, torch.zeros(1, 3, 64, 64))
    owner = types.SimpleNamespace(
        unmix_cfg={"enabled": True, "grow": 3, "feather": 6, "smooth_feather": True}
    )
    row = Model._unmix_lost(owner, highlighted, radiance)[0, 0, 32]
    assert (row[1:] - row[:-1]).abs().max() < 0.2
    assert row[32] == 1 and row[0] == 0


def test_lama_fill_mode_fills_the_whole_lost_region_with_the_generator():
    from core_generator import CoreGenerator
    from models import UnReflect_Model_TokenInpainter as Model

    class Constant(torch.nn.Module):  # stand-in generator: paints 0.25 everywhere
        def forward(self, x):
            return torch.full_like(x[:, :3], 0.25)

    core = CoreGenerator(threshold=0.95, grow=0, min_core=1)
    core.generator = Constant()
    owner = types.SimpleNamespace(
        unmix_cfg={"enabled": True}, pixel_refiner=None, core_generator=core,
        _core_threshold=0.95, fill_mode="tokens",
    )
    owner._unmix_lost = lambda *a: Model._unmix_lost(owner, *a)
    Model.set_fill_mode(owner, "lama", threshold=0.5)
    assert owner.fill_mode == "lama" and core.threshold == 0.5
    clean = torch.full((1, 3, 32, 32), 0.4)
    radiance = torch.zeros(1, 3, 32, 32)
    radiance[..., 8:24, 8:24] = 5.0  # clips: the surface under it is lost
    highlighted, _, _, _ = compose_sensor(clean, radiance, torch.zeros(1, 3, 32, 32))
    out = Model._unmix_composite(owner, highlighted, None, radiance, torch.ones(1, 1, 2, 2))
    assert "diffuse_inpainted" not in out
    lost = out["inpaint_weight"] >= 0.5
    assert lost.any()
    assert torch.allclose(out["diffuse"][lost.expand(-1, 3, -1, -1)], torch.tensor(0.25))
    assert torch.allclose(out["diffuse"][..., :4, :4], clean[..., :4, :4], atol=1e-4)
    Model.set_fill_mode(owner, "tokens")
    assert core.threshold == 0.95
