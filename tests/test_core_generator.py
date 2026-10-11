import os

import pytest
import torch

from core_generator import CoreGenerator, FFCResNetGenerator
from utilities.core_gan import CoreGAN

LAMA = "DATA/models/lama/big-lama.pt"


def _small(**kw):
    cg = CoreGenerator(**kw)
    cg.generator = FFCResNetGenerator(ngf=8, n_downsampling=3, n_blocks=1)
    return cg


def _weight(b=2, h=64, w=64):
    weight = torch.zeros(b, 1, h, w)
    weight[:, :, 20:40, 24:44] = 1.0  # core
    weight[:, :, 16:44, 20:48] = torch.maximum(weight[:, :, 16:44, 20:48], torch.tensor(0.5))
    return weight


def test_masks_cover_the_core_and_ramp_out():
    cg = _small(grow=4, crop=0)
    hole, ramp = cg.masks(_weight())
    core = _weight() >= 0.95
    assert hole[core].eq(1).all() and ramp[core].eq(1).all()
    assert hole.sum() > core.sum()  # grown
    assert (ramp <= hole).all() and ramp[(hole > 0) & ~core].lt(1).any()


def test_eval_fill_only_changes_the_grown_core():
    torch.manual_seed(0)
    cg = _small(grow=4, crop=0).eval()
    context = torch.rand(2, 3, 64, 64)
    out = cg(context, _weight())
    hole = out["core_hole"]
    assert torch.equal(out["diffuse"] * (1 - hole), context * (1 - hole))
    assert not torch.allclose(out["diffuse"], context)
    # No core: the composite is returned untouched.
    none = cg(context, torch.zeros(2, 1, 64, 64))
    assert torch.equal(none["diffuse"], context)


def test_training_crops_carry_gradient_and_leave_the_rest():
    torch.manual_seed(0)
    cg = _small(grow=4, crop=32).train()
    assert not cg.generator.training  # frozen BatchNorm statistics
    context = torch.rand(2, 3, 64, 64)
    weight = _weight()
    weight[1] = 0  # second image has no core: no crop
    out = cg(context, weight)
    assert len(out["core_crops"]) == 1 and out["core_crops"][0][0] == 0
    assert torch.equal(out["diffuse"][1], context[1])
    out["diffuse"].sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in cg.generator.parameters())


def test_core_gan_grades_the_generator_and_steps_the_discriminator():
    torch.manual_seed(0)
    cg = _small(grow=4, crop=32).train()
    gan = CoreGAN(weight_adv=1.0, weight_fm=1.0, weight_perceptual=1.0)
    context = torch.rand(2, 3, 64, 64)
    pred = cg(context, _weight())
    crops = gan.batch(pred, {"diffuse": torch.rand(2, 3, 64, 64)})
    assert crops["fake"].shape == (2, 3, 32, 32)
    losses = gan.generator_losses(crops)
    assert all(torch.isfinite(v) for v in losses.values())
    losses["CoreTotal"].backward()
    assert all(p.grad is None for p in gan.discriminator.parameters())
    before = [p.detach().clone() for p in gan.discriminator.parameters()]
    stats = gan.discriminator_step(crops)
    assert all(map(lambda v: v == v, stats.values()))
    assert any(not torch.equal(a, p) for a, p in zip(before, gan.discriminator.parameters()))
    assert gan.batch({"core_crops": []}, {}) is None


def test_core_generator_gets_its_own_param_group_and_freezes_without_lr():
    from dotmap import DotMap

    from utilities.engine_initializers import optimizers

    model = torch.nn.Module()
    model.core_generator = _small()
    model.decoders = torch.nn.ModuleDict({"diffuse": torch.nn.Linear(2, 2)})

    def config(lr):
        return DotMap(
            {
                "OPTIMIZER_BOOTSTRAP_NAME": "AdamW",
                "WEIGHT_DECAY": 0.0,
                "MODEL": {
                    "RGB_ENCODER": {"RGB_ENCODER_LR": 0.0},
                    "TOKEN_INPAINTER": {"TOKEN_INPAINTER_LR": 0.0},
                    "UNMIX": {"CORE_GENERATOR": {"ENABLED": True, "LR": lr}},
                    "DECODERS": {"diffuse": {"DECODER_LR": 1e-4}},
                },
            }
        )

    groups = optimizers(model, config(1e-5))["optimizer"].param_groups
    assert sorted(g["lr"] for g in groups) == [1e-5, 1e-4]
    optimizers(model, config(0.0))
    assert not any(p.requires_grad for p in model.core_generator.parameters())


@pytest.mark.skipif(not os.path.exists(LAMA), reason="big-lama weights not present")
def test_big_lama_loads_into_the_python_generator():
    torch.manual_seed(0)
    scripted = torch.jit.load(LAMA, map_location="cpu").eval()
    cg = CoreGenerator(weights=LAMA, grow=0, threshold=0.5).eval()
    x = torch.rand(1, 3, 64, 64)
    m = torch.zeros(1, 1, 64, 64)
    m[..., 16:40, 20:44] = 1
    with torch.no_grad():
        assert torch.allclose(scripted(x, m), cg(x, m)["diffuse"], atol=1e-5)
