"""Batched single-view GGX relighting. All image work stays on the tensor device.

The photograph is existing illumination, not albedo: add only new specular
radiance. Material maps and spherical-emitter filtering are approximations;
screen-space visibility cannot recover occluders outside the observed view.
"""

import math

import torch
import torch.nn.functional as F


def srgb_to_linear(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).pow(2.4))


def linear_to_srgb(x):
    x = x.clamp(0, 1)
    return torch.where(
        x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(1e-8).pow(1 / 2.4) - 0.055
    )


def compose_sensor(rgb, radiance, stokes):
    """Fusable sensor response and supervision/diagnostic maps."""
    composed = linear_to_srgb(srgb_to_linear(rgb.float()) + radiance)
    composed = torch.where(radiance.sum(1, keepdim=True) > 0, composed, rgb.float())
    highlight = (composed - rgb).abs().amax(1, keepdim=True)
    dop = stokes[:, 1:].norm(dim=1, keepdim=True) / stokes[:, :1].clamp_min(1e-8)
    aop = 0.5 * torch.atan2(stokes[:, 2:3], stokes[:, 1:2])
    return composed.to(rgb.dtype), highlight, dop, aop


def sample_parameter(value, batch, device):
    if isinstance(value, (list, tuple)):
        lo, hi = value
        return torch.rand(batch, 1, 1, 1, device=device) * (hi - lo) + lo
    value = torch.as_tensor(value, device=device, dtype=torch.float32)
    if value.ndim in (1, 2):
        value = value.reshape(batch, 1, 1, 1)
    return value


def screen_visibility(points, depth, intrinsic, light, valid, steps):
    """Low-resolution fixed-step shadow rays, ignoring unknown/off-screen space."""
    size = (max(1, depth.shape[-2] // 2), max(1, depth.shape[-1] // 2))
    p = F.interpolate(points, size=size, mode="nearest")
    visibility = torch.ones_like(p[:, :1])
    h, w = depth.shape[-2:]
    # Bias grows with ray length to suppress self-shadowing on uncertain geometry.
    depth = torch.where(valid, depth, 0)
    bias = (
        depth.sum(dim=(-2, -1), keepdim=True)
        / valid.sum(dim=(-2, -1), keepdim=True).clamp_min(1)
    ).clamp_min(1e-3) * 0.015
    for i in range(steps):
        t = (i + 1) / (steps + 1)
        q = p + t * (light - p)
        projected = intrinsic @ q.flatten(2)
        z = projected[:, 2:3].clamp_min(1e-6)
        u, v = projected[:, 0:1] / z, projected[:, 1:2] / z
        grid = torch.stack((2 * (u + 0.5) / w - 1, 2 * (v + 0.5) / h - 1), dim=-1)
        grid = grid.reshape(p.shape[0], *size, 2)
        observed = F.grid_sample(depth, grid, mode="nearest", align_corners=False)
        known = (
            F.grid_sample(valid.float(), grid, mode="nearest", align_corners=False)
            > 0.5
        )
        inside = (grid.abs() <= 1).all(-1).unsqueeze(1) & (q[:, 2:3] > 0)
        blocked = known & inside & (q[:, 2:3] > observed + bias)
        visibility = visibility * (~blocked).float()
    return F.interpolate(visibility, size=(h, w), mode="bilinear", align_corners=False)


def render_specular(
    points,
    normals,
    depth,
    intrinsic,
    lights,
    *,
    roughness=(0.12, 0.4),
    f0=0.04,
    light_radius=(0.02, 0.12),
    intensity=1.0,
    material_variation=0.2,
    shadow_steps=0,
):
    """Return linear specular radiance and summed Stokes, without peak normalization.

    Light coordinates/radius are relative to each image's mean valid depth.
    lights is [(position[B,3], weight[B], linear_color[B,3]), ...]. Intensity
    is radiant intensity in these scene-normalized units, not alpha opacity.
    Roughness is perceptual GGX roughness (alpha = roughness squared).
    Finite source size is a variance-broadening approximation, not area quadrature.
    """
    b, _, h, w = points.shape
    valid = (
        (depth > 0)
        & torch.isfinite(depth)
        & torch.isfinite(normals).all(1, keepdim=True)
    )
    valid = valid & (normals.square().sum(1, keepdim=True) > 1e-8)
    scale = (
        torch.where(valid, depth, 0).sum((-2, -1), keepdim=True)
        / valid.sum((-2, -1), keepdim=True).clamp_min(1)
    ).clamp_min(1e-3)
    p = torch.nan_to_num(points.float()) / scale
    n = F.normalize(torch.nan_to_num(normals.float()), dim=1, eps=1e-6)
    view = F.normalize(-p, dim=1, eps=1e-6)
    nv = (n * view).sum(1, keepdim=True).clamp(0, 1)
    r = sample_parameter(roughness, b, p.device).clamp(0.045, 1)
    radius = sample_parameter(light_radius, b, p.device).clamp_min(0)
    power = sample_parameter(intensity, b, p.device)
    if power.ndim == 1:
        power = power[:, None, None, None]
    if material_variation:
        # Smooth, coherent material variation rather than independent pixel noise.
        noise = F.interpolate(
            torch.rand(b, 1, max(2, h // 32), max(2, w // 32), device=p.device),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        r = (r * (1 + float(material_variation) * (2 * noise - 1))).clamp(0.045, 1)
    # Normal variance reduces subpixel sparkling (specular antialiasing).
    mean_n = F.avg_pool2d(F.pad(n, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    variance = (1 - mean_n.square().sum(1, keepdim=True)).clamp(0, 0.25)
    alpha2 = r.pow(4) + variance
    radiance = torch.zeros_like(p)
    stokes = torch.zeros_like(p)
    first_dir = None
    for position, weight, color in lights:
        light = position.float().view(b, 3, 1, 1)
        delta = light - p
        distance2 = delta.square().sum(1, keepdim=True).clamp_min(1e-6)
        direction = F.normalize(delta, dim=1, eps=1e-6)
        if first_dir is None:
            first_dir = direction
        half = F.normalize(direction + view, dim=1, eps=1e-6)
        nl = (n * direction).sum(1, keepdim=True).clamp(0, 1)
        nh = (n * half).sum(1, keepdim=True).clamp(0, 1)
        vh = (view * half).sum(1, keepdim=True).clamp(0, 1)
        filtered = (alpha2 + radius.square() / distance2).clamp(1e-6, 1)
        # GGX NDF and height-correlated Smith visibility (G / (4 N.L N.V)).
        distribution = filtered / (
            math.pi * (nh.square() * (filtered - 1) + 1).square().clamp_min(1e-10)
        )
        smith_l = nv * (nl.square() * (1 - filtered) + filtered).sqrt()
        smith_v = nl * (nv.square() * (1 - filtered) + filtered).sqrt()
        visibility = 0.5 / (smith_l + smith_v).clamp_min(1e-6)
        fresnel = f0 + (1 - f0) * (1 - vh).pow(5)
        energy = (
            distribution
            * visibility
            * fresnel
            * nl
            * power
            / (distance2 + radius.square())
        )
        energy = energy * valid * (nv > 0) * weight.view(b, 1, 1, 1)
        if shadow_steps:
            energy = energy * screen_visibility(
                points, depth, intrinsic, light * scale, valid, shadow_steps
            )
        rgb_energy = energy * color.view(b, 3, 1, 1)
        radiance = radiance + rgb_energy
        # Fresnel polarization at the microfacet, with independent lights adding
        # Stokes vectors, not angles/DoLP. Dielectric IOR inferred from F0.
        sqrt_f0 = math.sqrt(min(f0, 0.999))
        ior = (1 + sqrt_f0) / max(1 - sqrt_f0, 1e-6)
        ct = (1 - (1 - vh.square()) / (ior * ior)).clamp_min(0).sqrt()
        rs = ((vh - ior * ct) / (vh + ior * ct).clamp_min(1e-6)).square()
        rp = ((ior * vh - ct) / (ior * vh + ct).clamp_min(1e-6)).square()
        dop = (rs - rp).abs() / (rs + rp).clamp_min(1e-6)
        plane = torch.cross(view, direction, dim=1)
        angle = torch.atan2(plane[:, 1:2], plane[:, :1])
        lum = (
            rgb_energy
            * rgb_energy.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)
        ).sum(1, keepdim=True)
        stokes = stokes + torch.cat(
            (lum, lum * dop * (2 * angle).cos(), lum * dop * (2 * angle).sin()), 1
        )
    return radiance, stokes, first_dir, view
