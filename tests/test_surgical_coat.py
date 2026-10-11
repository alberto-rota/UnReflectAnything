"""Surgical coat model pieces (utilities/surgical_highlights.py, render_specular irradiance)."""

import math

import torch
import torch.nn.functional as F

from utilities import surgical_highlights as sh
from utilities.specular_rendering import render_specular, srgb_to_linear


def _plane(b=1, h=24, w=24):
    ys, xs = torch.meshgrid(torch.linspace(-0.5, 0.5, h), torch.linspace(-0.5, 0.5, w), indexing="ij")
    points = torch.stack((xs, ys, torch.ones_like(xs)), 0)[None].repeat(b, 1, 1, 1)
    normals = torch.tensor([0.0, 0.0, -1.0]).view(1, 3, 1, 1).expand(b, 3, h, w).clone()
    depth = points[:, 2:3].clone()
    k = torch.tensor([[[w, 0, w / 2], [0, h, h / 2], [0, 0, 1.0]]]).repeat(b, 1, 1)
    return points, normals, depth, k


def test_irradiance_map_reproduces_the_point_source():
    points, normals, depth, k = _plane()
    light = [(torch.tensor([[0.05, 0.0, 0.0]]), torch.ones(1), torch.ones(1, 3), torch.full((1,), 0.02))]
    kw = dict(roughness=0.3, f0=0.04, material_variation=0.0)
    ref, *_ = render_specular(points, normals, depth, k, light, **kw)
    p = points / depth.mean()
    delta = torch.tensor([0.05, 0.0, 0.0]).view(1, 3, 1, 1) - p
    d2 = delta.square().sum(1, keepdim=True)
    nl = (normals * F.normalize(delta, dim=1)).sum(1, keepdim=True).clamp(0, 1)
    irr = nl / (d2 + 0.02**2)
    out, *_ = render_specular(points, normals, depth, k, light, irradiance=irr, **kw)
    assert torch.allclose(out, ref, rtol=1e-4, atol=1e-7)


def test_scope_irradiance_of_a_uniform_frame():
    rgb = torch.full((2, 3, 32, 32), 0.6)
    fov = torch.ones(2, 1, 32, 32)
    albedo = torch.tensor([0.5, 0.8])
    e = sh.scope_irradiance(rgb, fov, 4.0, albedo)
    lum = srgb_to_linear(torch.tensor(0.6))
    assert torch.allclose(e[:, 0, 16, 16], math.pi * lum / albedo, rtol=1e-4)


def test_relief_is_flat_on_a_flat_frame_and_follows_texture():
    fov = torch.ones(1, 1, 32, 32)
    flat = sh.relief_slope(torch.full((1, 3, 32, 32), 0.5), fov, 1.6)
    assert flat.abs().max() < 1e-5
    g = torch.Generator().manual_seed(0)
    tex = (0.5 + 0.1 * torch.rand(1, 1, 32, 32, generator=g)).expand(1, 3, 32, 32)
    slope = sh.relief_slope(tex, fov, 1.6)
    assert slope.shape == (1, 2, 32, 32) and slope.abs().max() > 0.1


def test_coat_is_an_option_and_shading_stays_the_default():
    opts = sh.surgical_options()
    assert opts["TISSUE_MODEL"] == "shading"
    assert sh.surgical_options(overrides={"tissue_model": "coat"})["TISSUE_MODEL"] == "coat"
