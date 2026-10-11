import math
import random
import time
from collections import defaultdict
from functools import wraps
from typing import Tuple, Union, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms

# Note: transformers imports removed as they are not used
from moge.model.v2 import MoGeModel as MoGeV2Model
from moge.model.v3 import MoGeModel as MoGeV3Model
from utilities.masking import inpaint_pixel_mask
from utilities.specular_rendering import render_specular, compose_sensor
from utilities import material_highlights as mh
from utilities import surgical_highlights as sh
from utilities.material_prior import (
    MaterialPrior,
    fill_transparent,
    gloss_probability,
    sample_material_maps,
    upsample_maps,
)


# ---------------------------
# helper: smoothstep
def _smoothstep(x, e0, e1):
    t = ((x - e0) / (e1 - e0)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def _resolve_highlight_param(
    value: Union[float, Sequence[float]],
    batch_size: int,
    device: torch.device,
    log_uniform: bool = False,
) -> Union[float, torch.Tensor]:
    """
    Resolve a highlight config value to a scalar or per-sample tensor [B].
    If value is a sequence of two numbers [min, max], sample batch_size values:
    - log_uniform=True: log-uniform in [min, max] (for surface roughness).
    - log_uniform=False: uniform in [min, max] (for intensity).
    Otherwise return the scalar as-is (backward compatible).
    """
    if isinstance(value, (list, tuple)) and len(value) == 2:
        lo, hi = float(value[0]), float(value[1])
        if log_uniform:
            u = torch.rand(batch_size, device=device, dtype=torch.float32)
            log_lo = math.log(lo)
            log_hi = math.log(hi)
            return torch.exp(log_lo + u * (log_hi - log_lo))  # [B]
        u = torch.rand(batch_size, device=device, dtype=torch.float32)
        return u * (hi - lo) + lo  # [B]
    return value


def _resolve_num_lights(
    value: Union[int, Sequence[int]], batch_size: int, device: torch.device
) -> Tuple[int, torch.Tensor]:
    """
    Resolve the per-sample number of point lights.

    value: int K (every sample gets K lights) or [min, max] (uniform integer
    per sample). Returns (K_max, weights) where weights is a [B, K_max-1]
    float tensor with 1.0 for every *extra* light (index >= 1) that is active
    for that sample and 0.0 otherwise, so a single batched render can host a
    variable light count.
    """
    if isinstance(value, (list, tuple)) and len(value) == 2:
        lo, hi = int(value[0]), int(value[1])
        lo, hi = max(1, min(lo, hi)), max(1, max(lo, hi))
        k = torch.randint(lo, hi + 1, (batch_size,), device=device)  # [B]
    else:
        k_int = max(1, int(value) if value is not None else 1)
        k = torch.full((batch_size,), k_int, device=device, dtype=torch.long)
    k_max = hi if isinstance(value, (list, tuple)) and len(value) == 2 else k_int
    if k_max <= 1:
        return 1, torch.zeros((batch_size, 0), device=device)
    idx = torch.arange(1, k_max, device=device).view(1, -1)  # extra light indices
    weights = (idx < k.view(-1, 1)).float()  # [B, K_max-1]
    return k_max, weights


def sample_light_color(
    batch_size: int,
    saturation_max: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Sample a per-sample light tint as RGB in [0,1] with max channel == 1.

    Hue is uniform, HSV saturation is uniform in [0, saturation_max], value is
    1. saturation_max == 0 returns pure white (v1 behaviour). Real light sources
    (halogen, LED, xenon endoscope sources) are never perfectly white, and the
    tint is what produces the colour fringes at the border of clipped
    highlights once the composite is additive + clamped.
    """
    if saturation_max is None or saturation_max <= 0.0:
        return torch.ones((batch_size, 3), device=device, dtype=dtype)
    h = torch.rand(batch_size, device=device, dtype=dtype) * 6.0  # hue sector
    s = torch.rand(batch_size, device=device, dtype=dtype) * float(saturation_max)
    c = s  # chroma with v = 1
    x = c * (1.0 - (torch.remainder(h, 2.0) - 1.0).abs())
    zeros = torch.zeros_like(c)
    sector = h.floor().long().clamp(0, 5)
    r = torch.stack([c, x, zeros, zeros, x, c], dim=1)
    g = torch.stack([x, c, c, x, zeros, zeros], dim=1)
    b = torch.stack([zeros, zeros, x, c, c, x], dim=1)
    rgb = torch.stack(
        [
            r.gather(1, sector[:, None]),
            g.gather(1, sector[:, None]),
            b.gather(1, sector[:, None]),
        ],
        dim=1,
    ).squeeze(-1)  # [B,3] chroma components
    m = 1.0 - c  # value 1 -> add (v - c)
    return (rgb + m[:, None]).clamp(0.0, 1.0)


def apply_highlight_falloff(
    H: torch.Tensor,
    falloff: Union[float, torch.Tensor],
    concentration: Union[float, torch.Tensor] = 0.0,
) -> torch.Tensor:
    """
    Steepen the highlight edge and shrink the soft halo to synthesize
    hard-edged, high-gradient specular highlights (the kind the model currently
    fails to remove). Operates on the per-image-normalized highlight H in [0,1].

    `falloff` in [0, 1): everything below this fraction of the peak is cropped to
    0 and the surviving band [falloff, 1] is rescaled back to [0, 1]. This turns
    the smooth Blinn-Phong lobe into a smaller, crisper highlight with a steep
    intensity gradient at its boundary. falloff == 0 leaves H unchanged (soft
    lobe). `falloff` may be a scalar or a per-sample tensor [B].

    `concentration` >= 0 brightens / saturates the pixels that survive the
    falloff crop by applying a gamma = 1/(1+concentration) power curve to the
    rescaled band, pushing the surviving values up toward 1 (so the kept
    highlight reads as a "more concentrated", brighter core). concentration == 0
    is a no-op (linear rescale, the previous behaviour). `concentration` may be a
    scalar or a per-sample tensor [B].

    H: [B,1,H,W] in [0,1]. Returns [B,1,H,W] in [0,1].
    """

    def _apply_concentration(t: torch.Tensor) -> torch.Tensor:
        # t: [B,1,H,W] rescaled band in [0,1]. gamma<1 brightens the survivors.
        if torch.is_tensor(concentration):
            c = concentration.view(-1, 1, 1, 1).to(t.dtype).clamp_min(0.0)  # [B,1,1,1]
            gamma = 1.0 / (1.0 + c)  # [B,1,1,1]
            return t.clamp_min(0.0).pow(gamma)
        if concentration is None or concentration <= 0.0:
            return t
        gamma = 1.0 / (1.0 + float(concentration))
        return t.clamp_min(0.0).pow(gamma)

    if not torch.is_tensor(falloff):
        if falloff is None or falloff <= 0.0:
            return _apply_concentration(H)
        f = float(falloff)
        t = ((H - f) / max(1.0 - f, 1e-6)).clamp(0.0, 1.0)  # [B,1,H,W]
        return _apply_concentration(t)
    f = falloff.view(-1, 1, 1, 1).to(H.dtype)  # [B,1,1,1]
    t = ((H - f) / (1.0 - f).clamp_min(1e-6)).clamp(0.0, 1.0)  # [B,1,H,W]
    return _apply_concentration(t)


@torch.no_grad()
def make_large_highlight_mask(
    B: int,
    H: int,
    W: int,
    device: torch.device,
    prob: float = 1.0,
    n_blobs: int = 1,
    size_frac: Union[float, Sequence[float]] = (0.12, 0.38),
    elongation: float = 0.5,
    core_frac: float = 0.22,
    peak: Union[float, Sequence[float]] = (0.9, 1.5),
    edge_wobble: float = 0.25,
    warp_scale: int = 24,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Generate large highlight blobs with a realistic *domed* intensity profile.

    This synthesizes the large contiguous specular morphology (e.g. a wet surface
    under strong light) that the smooth scene-wide Blinn-Phong lobe and the small
    GEOMETRIC_HIGHLIGHTS micro-blobs never produce, so the token inpainter is
    trained on large holes whose interior has no nearby visible context (the
    flat-gray-center failure case).

    The blob is NOT a uniform flat-topped plate (which composites to a frame-wide
    blown-out 255 plateau): it has a small bright core (radius `core_frac` of the
    blob) that falls off smoothly to 0 at the boundary. The per-blob `peak` may
    exceed 1.0 so the core genuinely saturates and clips to pure white over a small
    plateau (real strong glare), while values <1 stay soft — sampling a [min,max]
    that straddles 1.0 gives a realistic mix. The caller composites it with its OWN
    alpha (NOT scaled by the Blinn-Phong `intensity`), so brightness stays
    controlled and a texture gradient survives in the halo.

    Randomness is drawn from the *global* torch RNG (CPU draws for the per-blob
    scalars, a device randn for the border-warp field), so under
    `torch.manual_seed` (FREEZE_VAL_HIGHLIGHTS) the blobs are reproducible and the
    eval metric stays comparable across runs.

    Args:
        B, H, W: batch size and spatial dims of the highlight map to match.
        prob: per-sample probability of receiving a large highlight (else zeros).
        n_blobs: number of blobs per selected sample.
        size_frac: blob diameter as a fraction of min(H,W); scalar or [min,max]
                   (sampled uniformly per blob).
        elongation: 0 = circular, ->1 = increasingly elongated on average.
        core_frac: fraction of the blob *radius* held at full brightness before the
                   smooth falloff begins (small -> tight bright core + wide halo).
        peak: per-blob peak alpha; scalar or [min,max] sampled uniformly. >=1 makes
              the flat core clip to pure white (a saturated plateau); <1 stays soft.
        edge_wobble: amplitude of the irregular border perturbation (0..1). Kept
                     low so the blob stays a single coherent region, not fragments.
        warp_scale: spatial scale (px) of the border perturbation.

    Returns:
        [B,1,H,W] float alpha map (>=0; core may exceed 1 to force a clipped white
        plateau on composite, 0 outside the halo).
    """
    out = torch.zeros(B, 1, H, W, device=device, dtype=dtype)
    if isinstance(size_frac, (list, tuple)):
        size_lo, size_hi = float(size_frac[0]), float(size_frac[1])
    else:
        size_lo = size_hi = float(size_frac)
    if isinstance(peak, (list, tuple)):
        peak_lo, peak_hi = float(peak[0]), float(peak[1])
    else:
        peak_lo = peak_hi = float(peak)
    core = min(max(float(core_frac), 0.0), 0.95)
    nb = max(1, int(n_blobs))
    min_hw = float(min(H, W))

    # Base pixel grid (built once, reused for every blob).
    yy, xx = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij",
    )

    # Host-side scalar draws (CPU RNG is seeded by torch.manual_seed during frozen
    # eval) — one sync instead of one per scalar. Columns: keep, cx, cy, size,
    # axis-ratio, theta, exponent, peak.
    keep = torch.rand(B).tolist()
    rs = torch.rand(B, nb, 7).tolist()

    sc = max(6, int(warp_scale))
    for b in range(B):
        if keep[b] > prob:
            continue
        # Independent border-warp field per sample (device randn -> CUDA RNG).
        h0, w0 = max(2, H // sc), max(2, W // sc)
        warp = F.interpolate(
            torch.randn(1, 2, h0, w0, device=device, dtype=dtype),
            size=(H, W),
            mode="bicubic",
            align_corners=False,
        )
        warp = warp / (warp.std(dim=(-2, -1), keepdim=True) + 1e-8)  # [1,2,H,W]

        mask = torch.zeros(H, W, device=device, dtype=dtype)
        for j in range(nb):
            u_cx, u_cy, u_sz, u_ar, u_th, u_p, u_pk = rs[b][j]
            D = max(8.0, (size_lo + (size_hi - size_lo) * u_sz) * min_hw)
            cx, cy = u_cx * W, u_cy * H
            ratio = max(0.25, min(1.0, 1.0 - elongation * u_ar))
            a = D * 0.5
            bax = D * 0.5 * ratio
            theta = u_th * math.pi
            p = 2.0 + 1.4 * u_p  # super-ellipse exponent in [2.0, 3.4]
            pk = peak_lo + (peak_hi - peak_lo) * u_pk
            wob = edge_wobble * 0.35 * D
            Xc = xx + wob * warp[0, 0] - cx
            Yc = yy + wob * warp[0, 1] - cy
            ct, st = math.cos(theta), math.sin(theta)
            xr = ct * Xc + st * Yc
            yr = -st * Xc + ct * Yc
            f = (xr.abs() / (a + 1e-6)).pow(p) + (yr.abs() / (bax + 1e-6)).pow(p)
            # Normalized radius s in [0,1] (s=1 at the boundary). Domed profile:
            # flat peak for s<=core, smooth falloff to 0 at s=1.
            s = f.clamp_min(0.0).pow(1.0 / p)
            fall = ((1.0 - s) / max(1.0 - core, 1e-6)).clamp(0.0, 1.0)
            blob = pk * _smoothstep(fall, 0.0, 1.0)
            mask = torch.maximum(mask, blob)
        out[b, 0] = mask
    return out


@torch.no_grad()
def add_geometric_roughness_torch(
    normals: torch.Tensor,  # [B,3,H,W], in [-1,1] or [0,1]
    # --- blob controls ---
    n_blobs: int = 16,  # number of blobs
    avg_blob_size: float = 0.10,  # avg diameter (fraction of min(H,W) or pixels)
    size_unit: str = "fraction",
    size_spread: float = 0.6,  # lognormal spread; >0 => many small blobs
    elongation_bias: float = 0.6,  # 0: circular, 1: very elongated on avg
    falloff_mean: float = 10,  # mean softness (0=hard edge, 0.5=soft halo)
    falloff_jitter: float = 10,  # variation of falloff per blob
    edge_wobble: float = 0.6,  # amplitude of border perturbation (0..1)
    warp_scale: int = 20,  # spatial scale (px) of border perturbation
    min_separation: float = 0.06,  # keep centers apart (fraction of min(H,W))
    # --- micro-geometry controls (unchanged) ---
    wavelength_px: float = 12.0,
    wavelength_jitter: float = 0.5,
    orientation_anisotropy: float = 0.4,
    octaves: int = 2,
    roughness_strength: float = 10,  # average angular deviation (radians)
    # misc
    seed=None,
    return_mask: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor | None]:
    B, C, H, W = normals.shape
    assert C == 3
    dev = normals.device

    g = torch.Generator(device=dev)
    # if seed is None:
    g.manual_seed(random.randint(0, 1000000))
    # else:
    # g.manual_seed(seed)
    # normalize input to [-1,1]
    n = normals.clone()
    if n.min() >= 0:
        n = n * 2 - 1.0
    n = F.normalize(n, dim=1)

    # base grids
    yy, xx = torch.meshgrid(
        torch.arange(H, device=dev, dtype=torch.float32),
        torch.arange(W, device=dev, dtype=torch.float32),
        indexing="ij",
    )

    # fbm-like noise field for warping (edge perturbations)
    def _smooth_noise(scale=28):
        h0, w0 = max(2, H // scale), max(2, W // scale)
        base = torch.randn(
            1, 2, h0, w0, generator=g, device=dev
        )  # 2 channels -> 2D warp
        field = F.interpolate(base, size=(H, W), mode="bicubic", align_corners=False)
        return field  # [1,2,H,W]

    warp_field = _smooth_noise(scale=max(6, warp_scale))  # shared statistics
    warp_field = warp_field / (
        warp_field.std(dim=(-2, -1), keepdim=True) + 1e-8
    )  # normalize

    # ---------- soft, perturbed super-ellipse blobs ----------
    def make_soft_blob_mask() -> torch.Tensor:
        mask = torch.zeros(1, H, W, device=dev)
        d_mean = (
            (avg_blob_size * min(H, W))
            if size_unit == "fraction"
            else float(avg_blob_size)
        )
        d_mean = max(4.0, d_mean)
        min_sep_px = max(4.0, min_separation * min(H, W))

        centers = []
        tries = 0
        while len(centers) < n_blobs and tries < 6000:
            tries += 1
            cx = torch.empty((), device=dev).uniform_(0, W, generator=g).item()
            cy = torch.empty((), device=dev).uniform_(0, H, generator=g).item()
            if all(
                ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5 >= min_sep_px
                for px, py in centers
            ):
                centers.append((cx, cy))

        for cx, cy in centers:
            # sample size from lognormal (many small, some large)
            ln_sigma = size_spread * 0.5  # softer control
            s = torch.exp(
                torch.empty((), device=dev).normal_(0, ln_sigma, generator=g)
            )  # ~lognormal
            D = d_mean * s
            # elongation: sample axis ratio biased to small values
            r = torch.clamp(
                1.0
                - torch.empty((), device=dev).uniform_(0, elongation_bias, generator=g),
                0.15,
                1.0,
            )
            a = D * 0.5  # major semi-axis
            b = D * 0.5 * r  # minor semi-axis
            theta = torch.empty((), device=dev).uniform_(0, 3.1416, generator=g)
            p = torch.empty((), device=dev).uniform_(
                1.8, 3.2, generator=g
            )  # super-ellipse exponent

            # coordinate warp for irregularity
            wob_amp = (
                edge_wobble * 0.35 * D
            )  # scale by size so small blobs aren't shredded
            X = xx + wob_amp * warp_field[:, 0] - cx
            Y = yy + wob_amp * warp_field[:, 1] - cy

            ct, st = torch.cos(theta), torch.sin(theta)
            xr = ct * X + st * Y
            yr = -st * X + ct * Y

            # super-ellipse implicit metric f= (|xr/a|^p + |yr/b|^p)
            f = torch.pow(torch.abs(xr) / (a + 1e-8), p) + torch.pow(
                torch.abs(yr) / (b + 1e-8), p
            )

            # soft falloff via smoothstep around f=1 with randomized width
            soft = (
                falloff_mean
                * (
                    1.0
                    + torch.empty((), device=dev).uniform_(
                        -falloff_jitter, falloff_jitter, generator=g
                    )
                )
            ).clamp(0.05, 0.7)
            edge0 = 1.0 - soft  # inside value to start softening
            edge1 = 1.0 + soft  # outside value where it goes to 0
            blob = (1.0 - _smoothstep(f, edge0, edge1)).clamp(
                0, 1
            )  # 1 at core -> 0 outside
            blob = blob.unsqueeze(0)

            mask = (mask + blob).clamp(0, 1)

        # mild blur to merge micro-holes but keep shapes
        mask = (
            F.gaussian_blur(mask, (5, 5), sigma=(1.2, 1.2))
            if hasattr(F, "gaussian_blur")
            else mask
        )
        return mask  # [1,H,W]

    mask = torch.cat([make_soft_blob_mask() for _ in range(B)], dim=0)  # [B,1,H,W]

    # ---------- micro-geometry (same as before) ----------
    # band-limited Gabor-like height
    yyn, xxn = torch.meshgrid(
        torch.linspace(-1, 1, H, device=dev),
        torch.linspace(-1, 1, W, device=dev),
        indexing="ij",
    )
    height = torch.zeros(B, 1, H, W, device=dev)
    for o in range(octaves):
        lam = wavelength_px * (0.5**o)
        base_freq = 1.0 / max(lam, 1.0)
        dom = torch.empty(B, device=dev).uniform_(0, 3.1416, generator=g)
        theta = dom + torch.empty(B, device=dev).uniform_(
            -3.1416 * orientation_anisotropy * 0.25,
            3.1416 * orientation_anisotropy * 0.25,
            generator=g,
        )
        freq = base_freq * torch.clamp(
            1.0
            + torch.empty(B, device=dev).uniform_(
                -wavelength_jitter, wavelength_jitter, generator=g
            ),
            0.25,
            4.0,
        )
        phase = torch.empty(B, device=dev).uniform_(0, 6.2832, generator=g)
        for b in range(B):
            ct, st = torch.cos(theta[b]), torch.sin(theta[b])
            u = ct * xxn + st * yyn
            height[b : b + 1] += torch.sin(2 * 3.1416 * freq[b] * u + phase[b]) * (
                1.0 / (2**o)
            )
    height = height - height.mean(dim=(-2, -1), keepdim=True)
    height = (
        F.gaussian_blur(height, (5, 5), sigma=(1.0, 1.0))
        if hasattr(F, "gaussian_blur")
        else height
    )
    height = height * mask

    # slopes
    kx = (
        torch.tensor(
            [[1, 0, -1], [2, 0, -2], [1, 0, -1]], device=dev, dtype=torch.float32
        ).view(1, 1, 3, 3)
        / 8.0
    )
    ky = (
        torch.tensor(
            [[1, 2, 1], [0, 0, 0], [-1, -2, -1]], device=dev, dtype=torch.float32
        ).view(1, 1, 3, 3)
        / 8.0
    )
    dhdx = F.conv2d(height, kx, padding=1)
    dhdy = F.conv2d(height, ky, padding=1)

    # TBN from n
    ref = torch.tensor([0.0, 0.0, 1.0], device=dev).view(1, 3, 1, 1).expand(B, -1, H, W)
    parallel = torch.abs((n * ref).sum(1, keepdim=True)) > 0.99
    ref = torch.where(
        parallel, torch.tensor([0.0, 1.0, 0.0], device=dev).view(1, 3, 1, 1), ref
    )
    t = F.normalize(torch.cross(ref, n, dim=1), dim=1)
    b = F.normalize(torch.cross(n, t, dim=1), dim=1)

    # unscaled perturbation from slopes
    offset = (-dhdx) * t + (-dhdy) * b

    # scale so average deviation ≈ roughness_strength (radians)
    test = F.normalize(n + offset, dim=1)
    cosang = (n * test).sum(1).clamp(-1, 1)
    mean_angle = torch.acos(cosang).mean().detach().item() + 1e-8
    scale = roughness_strength / mean_angle
    n_pert = F.normalize(n + offset * scale, dim=1)

    # blend by soft mask
    noisy = F.normalize(torch.lerp(n, n_pert, mask), dim=1)
    return (noisy, mask) if return_mask else (noisy, None)


def time_module(module_name):
    """
    Decorator to time method execution when timing is enabled.

    Args:
        module_name: String identifier for the module being timed

    Usage:
        @time_module("depth_estimation")
        def compute_depth(self, image):
            # method implementation
    """

    def decorator(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            if not getattr(self, "_timing_enabled", False):
                return func(self, *args, **kwargs)

            # Ensure GPU operations are complete before timing
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            start_time = time.perf_counter()
            try:
                result = func(self, *args, **kwargs)
            finally:
                # Ensure GPU operations are complete after timing
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                end_time = time.perf_counter()
                elapsed = (end_time - start_time) * 1000  # Convert to milliseconds
                self.timing_results[module_name].append(elapsed)

            return result

        return wrapper

    return decorator



def _merge_rows(parts, batch):
    """Scatter per-group renderer outputs ([(row_index, result), ...]) back into batch order."""
    out = {}
    first = parts[0][1]
    for key, value in first.items():
        if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == len(parts[0][0]):
            values = [p[1][key] for p in parts]
            shape = (batch,) + tuple(values[0].shape[1:])
            if any(tuple(v.shape[1:]) != shape[1:] for v in values):
                out[key] = value
                continue
            merged = values[0].new_zeros(shape)
            for (idx, _), v in zip(parts, values):
                merged[idx] = v.to(merged.dtype)
            out[key] = merged
        else:
            out[key] = value
    return out

class HighlightRender(nn.Module):
    def __init__(
        self,
        geometry_model_name="Ruicheng/moge-3-vitl",
        height=852,
        width=1096,
        enable_timing=False,
        n_rel=1.5,
        F0=0.4,
        geometry_resolution_level=4,
        geometry_refine_steps=1,
        geometry_use_fp16=True,
        compile_specular=False,
        load_geometry_model=True,
    ):
        super().__init__()
        # Load MoGe model for joint depth and normal estimation
        model_class = (
            MoGeV3Model if "moge-3" in str(geometry_model_name).lower() else MoGeV2Model
        )
        self.geometry_model = (
            model_class.from_pretrained(geometry_model_name)
            if load_geometry_model
            else None
        )
        if self.geometry_model is not None:
            self.geometry_model.eval()
            self.geometry_model.requires_grad_(False)
        self.geometry_is_v3 = model_class is MoGeV3Model
        self.geometry_infer_kwargs = dict(
            resolution_level=geometry_resolution_level, use_fp16=geometry_use_fp16
        )
        if self.geometry_is_v3:
            self.geometry_infer_kwargs["refine_steps"] = geometry_refine_steps
        if compile_specular:
            self.specular_kernel = torch.compile(
                render_specular, options={"triton.cudagraphs": False}, dynamic=False
            )
            self.sensor_kernel = torch.compile(
                compose_sensor, options={"triton.cudagraphs": False}, dynamic=False
            )
        self.height = height
        self.width = width
        self.resizer = transforms.Resize((height, width))

        # Material properties
        self.n_rel = n_rel
        self.F0 = F0

        # Timing functionality
        self._timing_enabled = enable_timing
        self.timing_results = defaultdict(list)

    def enable_timing_mode(self, enabled=True):
        """Enable or disable timing mode."""
        self._timing_enabled = enabled

    def train(self, mode=True):
        super().train(mode)
        if self.geometry_model is not None:
            self.geometry_model.eval()
        return self

    def reset_timing_stats(self):
        """Clear all timing statistics."""
        self.timing_results.clear()

    def get_timing_stats(self, detailed=False):
        """
        Get timing statistics for all modules.

        Args:
            detailed: If True, return all measurements. If False, return summary stats.

        Returns:
            dict: Timing statistics in milliseconds
        """
        if not self.timing_results:
            return {}

        if detailed:
            return dict(self.timing_results)

        # Return summary statistics
        stats = {}
        for module_name, times in self.timing_results.items():
            times_array = np.array(times)
            stats[module_name] = {
                "mean_ms": float(np.mean(times_array)),
                "std_ms": float(np.std(times_array)),
                "min_ms": float(np.min(times_array)),
                "max_ms": float(np.max(times_array)),
                "total_ms": float(np.sum(times_array)),
                "count": len(times),
            }
        return stats

    def print_timing_stats(self):
        """Print a formatted timing report."""
        stats = self.get_timing_stats()
        if not stats:
            print("No timing data available. Enable timing mode first.")
            return

        print("\n" + "=" * 60)
        print("HighlightRender Timing Report")
        print("=" * 60)
        print(f"{'Module':<25} {'Mean (ms)':<10} {'Std (ms)':<10} {'Count':<8}")
        print("-" * 60)

        total_time = 0
        for module_name, module_stats in sorted(stats.items()):
            mean_time = module_stats["mean_ms"]
            std_time = module_stats["std_ms"]
            count = module_stats["count"]
            total_time += module_stats["total_ms"]

            print(f"{module_name:<25} {mean_time:<10.2f} {std_time:<10.2f} {count:<8}")

        print("-" * 60)
        print(f"{'Total time':<25} {total_time:<10.2f} ms")
        print("=" * 60)

    def make_pixel_grid(self, B, H, W, device):
        """Return homogeneous pixel grid [B,3,H,W] with x,y in pixels, 1's row."""
        ys, xs = torch.meshgrid(
            torch.arange(H, device=device),
            torch.arange(W, device=device),
            indexing="ij",
        )
        ones = torch.ones_like(xs, dtype=torch.float32)
        pix = torch.stack([xs.float(), ys.float(), ones], dim=0)  # [3,H,W]
        return pix.unsqueeze(0).expand(B, -1, -1, -1)  # [B,3,H,W]

    def backproject_depth(self, depth, K):
        """
        Backproject to 3D camera coordinates.
        depth: [B,1,H,W] (meters)
        K:     [B,3,3] intrinsics
        Returns P_cam: [B,3,H,W]
        """
        B, _, H, W = depth.shape
        grid = self.make_pixel_grid(B, H, W, depth.device)  # [B,3,H,W]
        # Sanitize intrinsics and use pseudo-inverse for numerical stability
        K = torch.nan_to_num(K, nan=0.0, posinf=1e6, neginf=-1e6)
        # inv_ex avoids the host synchronization of checked CUDA inversion.
        Kinv, info = torch.linalg.inv_ex(K)
        Kinv = torch.where((info == 0)[:, None, None], Kinv, 0)
        rays = (Kinv @ grid.flatten(2)).view(B, 3, H, W)  # [B,3,H,W]
        # Camera looks along +Z; 3D point = ray * depth
        P = rays * depth  # [B,3,H,W]
        return P

    def normalize_vector(self, v, eps=1e-8):
        """Normalize vectors along dim=1"""
        return v / (v.norm(dim=1, keepdim=True).clamp_min(eps))

    def _gaussian_kernel1d(self, sigma: float, dtype, device):
        radius = max(int(3.0 * sigma + 0.5), 1)
        x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
        w = torch.exp(-(x * x) / (2.0 * sigma * sigma))
        w = w / (w.sum() + 1e-12)
        return w.view(1, 1, -1)

    def gaussian_blur(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        """
        Separable Gaussian blur for [B,C,H,W]. If sigma<=0, returns x.
        """
        if sigma is None or sigma <= 0:
            return x
        B, C, H, W = x.shape
        k1d = self._gaussian_kernel1d(float(sigma), x.dtype, x.device)  # [1,1,K]
        # Horizontal
        pad = k1d.shape[-1] // 2
        w_h = k1d.view(1, 1, 1, -1).repeat(C, 1, 1, 1)
        x = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), w_h, groups=C)
        # Vertical
        w_v = k1d.view(1, 1, -1, 1).repeat(C, 1, 1, 1)
        x = F.conv2d(F.pad(x, (0, 0, pad, pad), mode="reflect"), w_v, groups=C)
        return x

    @time_module("depth_estimation")
    @time_module("geometry_estimation")
    def compute_geometry(self, image):
        """
        Compute depth and normals from RGB image using MoGe.

        Args:
            image: [B,3,H,W] RGB image (0-1 normalized)

        Returns:
            depth: [B,1,H,W] depth map
            normals: [B,3,H,W] surface normals
        """
        if self.geometry_model is None:
            raise RuntimeError(
                "Pass geometry=(depth, normals, pixel_intrinsics) when load_geometry_model=False"
            )
        with torch.no_grad():
            mogeout = self.geometry_model.infer(image, **self.geometry_infer_kwargs)

        # Extract depth [B,H,W] and normals [B,H,W,3]
        depth = mogeout["depth"]  # [B,H,W]
        normals = mogeout["normal"]  # [B,H,W,3]
        intrinsics = mogeout["intrinsics"].clone()
        # MoGe returns normalized intrinsics, using pixel centers (x+.5)/W.
        intrinsics[:, 0, :] *= self.width
        intrinsics[:, 1, :] *= self.height
        intrinsics[:, 0, 2] -= 0.5
        intrinsics[:, 1, 2] -= 0.5
        valid = mogeout.get("mask", torch.ones_like(depth, dtype=torch.bool))
        depth = torch.where(valid & torch.isfinite(depth) & (depth > 0), depth, 0)
        normals = torch.where(valid[..., None], normals, 0)
        # Sanitize potential NaN/Inf from the geometry model
        depth = torch.nan_to_num(depth, nan=0.0, posinf=1e6, neginf=-1e6)
        normals = torch.nan_to_num(normals, nan=0.0, posinf=0.0, neginf=0.0)
        intrinsics = torch.nan_to_num(intrinsics, nan=0.0, posinf=1e6, neginf=-1e6)

        # Resize to target dimensions if needed
        if depth.shape[-2:] != (self.height, self.width):
            depth = self.resizer(depth.unsqueeze(1)).squeeze(1)  # [B,H,W]
            # Resize normals - reshape for resize then back
            normals = normals.permute(0, 3, 1, 2)  # [B,3,H,W]
            normals = self.resizer(normals)  # [B,3,H,W]
            normals = torch.nan_to_num(normals, nan=0.0, posinf=0.0, neginf=0.0)
            normals = F.normalize(
                normals, p=2, dim=1, eps=1e-6
            )  # Re-normalize after resize
        else:
            normals = normals.permute(0, 3, 1, 2)  # [B,3,H,W]
            normals = torch.nan_to_num(normals, nan=0.0, posinf=0.0, neginf=0.0)
            normals = F.normalize(normals, p=2, dim=1, eps=1e-6)

        # Add channel dimension to depth
        depth = depth.unsqueeze(1)  # [B,1,H,W]

        return depth, normals, intrinsics

    def sample_light_source(
        self,
        dist_to_camera,
        left_right_angle=None,
        above_below_angle=None,
        batch_size=1,
        device="cuda",
    ):
        """
        Sample random light source positions in 3D space using spherical coordinates with intuitive angle controls.
        Camera coordinate system: Z points forward, Y points down, X points right.

        Spherical coordinates: (r, θ, φ) where:
        - r = distance from camera
        - θ = azimuth angle (left-right rotation around Y axis)
        - φ = elevation angle (above-below rotation from horizontal plane)

        Args:
            dist_to_camera: tuple (min_dist, max_dist) - range of distances from camera in meters
            left_right_angle: tuple (min_left, max_right) - horizontal angle range in degrees
                             Negative values = left of camera, positive = right of camera
                             If None, defaults to (-180, 180) degrees (full horizontal range)
            above_below_angle: tuple (min_above, max_below) - vertical angle range in degrees
                              Negative values = above camera, positive = below camera
                              If None, defaults to (-90, 90) degrees (full vertical range)
            batch_size: number of light positions to generate
            device: torch device for the output tensor

        Returns:
            positions: Light source positions in camera space [batch_size,3]
        """
        # Set default angle ranges if not provided
        if left_right_angle is None:
            left_right_angle = (-180, 180)  # Full horizontal range
        if above_below_angle is None:
            above_below_angle = (-90, 90)  # Full vertical range

        # Unpack ranges
        min_dist, max_dist = dist_to_camera
        min_left, max_right = left_right_angle
        min_above, max_below = above_below_angle

        # Sample random values within ranges
        # Distance: uniform sampling
        dist = (
            torch.rand(batch_size, device=device) * (max_dist - min_dist) + min_dist
        )  # [B]

        # Azimuth (left-right): uniform sampling in degrees, then convert to radians
        az_deg = (
            torch.rand(batch_size, device=device) * (max_right - min_left) + min_left
        )  # [B]
        az_rad = az_deg * (np.pi / 180.0)  # [B]

        # Elevation (above-below): uniform sampling in degrees, then convert to radians
        elev_deg = (
            torch.rand(batch_size, device=device) * (max_below - min_above) + min_above
        )  # [B]
        elev_rad = elev_deg * (np.pi / 180.0)  # [B]

        # Convert spherical to Cartesian coordinates
        # Camera coordinate system: Z forward, Y down, X right
        x = dist * torch.cos(elev_rad) * torch.sin(az_rad)  # [B] left-right
        y = dist * torch.sin(
            elev_rad
        )  # [B] above-below (negative for upward elevation)
        z = dist * torch.cos(elev_rad) * torch.cos(az_rad)  # [B] behind-front

        # Stack into position tensor
        positions = torch.stack([x, y, z], dim=-1)  # [B,3]

        return positions

    def compute_fresnel_gamma(self, theta, n_rel=1.5, eps=1e-8):
        """
        Intrinsic DoLP of specular for unpolarized incident light at incidence theta.
        gamma = |Rs - Rp| / (Rs + Rp), with Snell.

        Args:
            theta: [B,1,H,W] incidence angle in radians
            n_rel: relative refractive index n2/n1
            eps: small value for numerical stability

        Returns:
            gamma: [B,1,H,W] degree of linear polarization in [0,1]
        """
        n1 = 1.0
        n2 = n_rel
        sin_t = (n1 / n2) * torch.sin(theta).clamp(-1 + 1e-7, 1 - 1e-7)
        theta_t = torch.asin(sin_t)
        cos_t = torch.cos(theta)
        cos_tt = torch.cos(theta_t)

        # Fresnel reflectances for s (perp) and p (parallel)
        Rs_num = n2 * cos_t - n1 * cos_tt
        Rs_den = n2 * cos_t + n1 * cos_tt
        Rp_num = n1 * cos_t - n2 * cos_tt
        Rp_den = n1 * cos_t + n2 * cos_tt

        Rs = (Rs_num / (Rs_den.clamp_min(eps))) ** 2
        Rp = (Rp_num / (Rp_den.clamp_min(eps))) ** 2

        gamma = (Rs - Rp).abs() / (Rs + Rp + eps)
        return gamma.clamp(0.0, 1.0)

    def schlick_fresnel(self, cos_theta, F0=0.04):
        """
        Scalar Schlick Fresnel for intensity modulation (approximate).
        cos_theta: [B,1,H,W]
        F0: fresnel reflectance at normal incidence
        """
        return F0 + (1 - F0) * (1 - cos_theta).clamp(0, 1) ** 5

    def aop_from_geometry(self, v, l):
        """
        Compute angle of linear polarization (AoLP) for specular:
        polarization dir is perpendicular to the plane of incidence ~ k = v x l

        Args:
            v: [B,3,H,W] surface->camera unit vectors
            l: [B,3,H,W] surface->light unit vectors

        Returns:
            phi: [B,1,H,W] AoLP in radians, reference x-axis is camera +X
        """
        k = torch.cross(v, l, dim=1)  # [B,3,H,W]
        k = self.normalize_vector(k)  # ensure unit
        ex = k[:, 0:1]  # x-component [B,1,H,W]
        ey = k[:, 1:2]  # y-component [B,1,H,W]
        phi = torch.atan2(ey, ex)  # [-pi,pi] [B,1,H,W]
        return phi

    @time_module("viewing_lighting_geometry")
    def compute_viewing_lighting_geometry(self, depth, normals, K, light_pos):
        """
        Compute viewing and lighting geometry for specular reflection.
        Physics: v = P/|P| (view direction), l = (L-P)/|L-P| (light direction), where P are 3D surface points.
        The geometry determines the reflection conditions via the surface normal n.

        Args:
            depth: [B,1,H,W] depth map in meters
            normals: [B,3,H,W] surface normals
            light_pos: [B,3] light positions
            K: [B,3,3] camera intrinsics

        Returns:
            tuple: (v, l, n, nl, nv, light_pos) - view dirs, light dirs, normals, dot products, light positions
        """
        B, _, H, W = depth.shape

        # Reconstruct 3D points and view direction
        P = self.backproject_depth(depth, K)  # [B,3,H,W]
        v = self.normalize_vector(-P)  # [B,3,H,W] surface->camera direction

        # Sample random light position and compute light direction
        L = light_pos.view(B, 3, 1, 1)  # [B,3,1,1]
        l = self.normalize_vector(L - P)  # [B,3,H,W] surface->light direction

        # Normalize surface normals
        n = self.normalize_vector(normals)  # [B,3,H,W]

        # Compute dot products for lighting calculations
        nl = (n * l).sum(1, keepdim=True).clamp_min(0.0)  # cos(theta_l) [B,1,H,W]
        nv = (n * v).sum(1, keepdim=True).clamp_min(0.0)  # cos(theta_v) [B,1,H,W]

        return v, l, n, nl, nv, light_pos, P

    @time_module("blinn_phong_specular")
    def compute_blinn_phong_specular(
        self,
        v,
        l,
        n,
        nv,
        surface_roughness,
        intensity,
        F0,
    ):
        """
        Compute Blinn-Phong specular lobe with Schlick Fresnel approximation.
        Physics: I_spec = intensity * F(θ) * (n·h)^α, where h = (v+l)/|v+l| is the half-vector.
        Fresnel term F(θ) ≈ F0 + (1-F0)(1-cosθ)^5 modulates reflection strength.

        Args:
            v: [B,3,H,W] view directions
            l: [B,3,H,W] light directions
            n: [B,3,H,W] surface normals
            nv: [B,1,H,W] n·v dot product
            surface_roughness: specular exponent α
            intensity: specular strength
            F0: Fresnel reflectance at normal incidence

        Returns:
            H: [B,1,H,W] highlight luminance
        """
        # Compute half-vector
        h = self.normalize_vector(l + v)  # [B,3,H,W] half-vector

        # Compute n·h
        nh = (n * h).sum(1, keepdim=True).clamp(0.0, 1.0)

        # Allow surface_roughness to be scalar or broadcastable tensor
        if torch.is_tensor(surface_roughness):
            if surface_roughness.ndim == 1:
                # [B] -> [B,1,1,1]
                surface_roughness = surface_roughness.view(
                    surface_roughness.shape[0], 1, 1, 1
                )
            elif surface_roughness.ndim == 2:
                # [B,1] -> [B,1,1,1]
                surface_roughness = surface_roughness.view(
                    surface_roughness.shape[0], 1, 1, 1
                )
            # else: assume broadcastable to [B,1,H,W]
        spec_lobe = nh**surface_roughness  # [B,1,H,W]

        # Allow intensity to be scalar or per-sample tensor [B] -> [B,1,1,1]
        intensity_bc = intensity
        if torch.is_tensor(intensity):
            if intensity.ndim == 1:
                intensity_bc = intensity.view(intensity.shape[0], 1, 1, 1)
            elif intensity.ndim == 2:
                intensity_bc = intensity.view(intensity.shape[0], 1, 1, 1)

        # Apply Schlick Fresnel approximation
        F = self.schlick_fresnel(nv, F0=F0)  # [B,1,H,W]
        H = intensity_bc * F * spec_lobe  # [B,1,H,W]
        return H

    @time_module("polarization_parameters")
    def compute_polarization_parameters(self, v, l, nl, n_rel):
        """
        Compute polarization parameters from Fresnel reflection theory.
        Physics: DoLP γ = |Rs-Rp|/(Rs+Rp) from Fresnel equations, AoLP φ from plane of incidence.
        The plane of incidence is spanned by incident and reflected rays, perpendicular to v×l.

        Args:
            v: [B,3,H,W] view directions
            l: [B,3,H,W] light directions
            nl: [B,1,H,W] n·l dot product
            n_rel: relative refractive index

        Returns:
            tuple: (gamma_spec, phi_spec) - degree and angle of linear polarization
        """
        # Compute incidence angle and intrinsic DoLP from Fresnel theory
        theta = torch.acos(nl.clamp(-1 + 1e-7, 1 - 1e-7))  # [B,1,H,W]
        gamma_spec = self.compute_fresnel_gamma(theta, n_rel=n_rel)  # [B,1,H,W]

        # Compute AoLP from geometry (plane of incidence)
        phi_spec = self.aop_from_geometry(v, l)  # [B,1,H,W]

        return gamma_spec, phi_spec

    @time_module("highlight_stokes_vector")
    def compute_highlight_stokes_vector(self, H, gamma_spec, phi_spec):
        """
        Construct Stokes vector for specular highlight.
        Physics: S = [S0, S1, S2] where S1 = γS0cos(2φ), S2 = γS0sin(2φ).
        This represents partially linearly polarized light with DoLP γ and AoLP φ.

        Args:
            H: [B,1,H,W] highlight intensity (S0)
            gamma_spec: [B,1,H,W] degree of linear polarization
            phi_spec: [B,1,H,W] angle of linear polarization

        Returns:
            tuple: (S0_H, S1_H, S2_H) - highlight Stokes components
        """
        S0_H = H  # total highlight intensity [B,1,H,W]
        c2p = torch.cos(2.0 * phi_spec)  # [B,1,H,W]
        s2p = torch.sin(2.0 * phi_spec)  # [B,1,H,W]
        S1_H = gamma_spec * S0_H * c2p  # [B,1,H,W]
        S2_H = gamma_spec * S0_H * s2p  # [B,1,H,W]

        return S0_H, S1_H, S2_H

    def update_stokes_with_highlight(self, stokes, S0_H, S1_H, S2_H):
        """
        Add highlight contribution to existing Stokes parameters.
        Physics: Incoherent addition S_total = S_scene + S_highlight for independent sources.
        Each Stokes component adds linearly for incoherent superposition.

        Args:
            stokes: [B,3,H,W] input Stokes parameters (S0,S1,S2)
            S0_H, S1_H, S2_H: [B,1,H,W] highlight Stokes components

        Returns:
            S_new: [B,3,H,W] updated Stokes parameters
        """
        S0, S1, S2 = stokes[:, 0:1], stokes[:, 1:2], stokes[:, 2:3]  # [B,1,H,W] each
        S0_new = S0 + S0_H  # [B,1,H,W]
        S1_new = S1 + S1_H  # [B,1,H,W]
        S2_new = S2 + S2_H  # [B,1,H,W]
        S_new = torch.cat([S0_new, S1_new, S2_new], dim=1)  # [B,3,H,W]

        return S_new

    def update_rgb_with_highlight(
        self, rgb, H, intensity=1.0, light_color=None, mode="over"
    ):
        """
        Compose a specular highlight onto an RGB image.

        Args:
            rgb: [B,3,H,W] input RGB image, all values in [0,1]
            H: [B,1,H,W] single-channel highlight map in [0,1]
            intensity: scalar or [B]/[B,1,1,1] tensor; scales highlight strength per sample.
            light_color: optional [B,3] light tint in [0,1] (None = white).
            mode: "over" (v1) alpha-blends the tint over the image with alpha =
                  clamp(H * intensity); "additive" (v2) adds the specular
                  radiance intensity * tint * H per channel and lets the
                  sensor clip, which produces the saturated cores and the
                  per-channel colour fringes of real specularities.

        Returns:
            [B,3,H,W]: RGB result with highlights composed, values clamped to [0,1].
        """
        # Per-sample intensity: ensure broadcastable [B,1,1,1]
        if torch.is_tensor(intensity):
            if intensity.ndim == 1:
                intensity = intensity.view(intensity.shape[0], 1, 1, 1)
            elif intensity.ndim == 2:
                intensity = intensity.view(intensity.shape[0], 1, 1, 1)
        if light_color is None:
            tint = torch.ones(
                (rgb.shape[0], 3, 1, 1), device=rgb.device, dtype=rgb.dtype
            )
        else:
            tint = light_color.to(rgb.dtype).view(-1, 3, 1, 1)
        if mode == "additive":
            spec = (H * intensity).clamp_min(0.0) * tint  # [B,3,H,W] radiance
            return (rgb + spec).clamp(0, 1)
        # "over": use H as an alpha map to blend the (tinted) highlight over rgb
        alpha = (H * intensity).clamp(0, 1)  # [B,1,H,W]
        alpha_rgb = alpha.expand_as(rgb)  # [B,3,H,W]
        composed = rgb * (1.0 - alpha_rgb) + alpha_rgb * tint
        composed = composed.clamp(0, 1)
        return composed

    @time_module("highlight_synthesis")
    def synthesize_highlight_with_stokes(
        self,
        rgb_lin,
        stokes,
        depth,
        normals,
        K,
        light_pos=None,
        surface_roughness=64.0,
        intensity=1.0,
        clamp_H=True,
        falloff=0.0,
        concentration=0.0,
        extra_lights=None,
    ):
        """
        Synthesize specular highlights and build the corresponding Stokes vector.

        extra_lights: optional list of (light_pos [B,3], weight [B]) for
        additional point lights. Their Blinn-Phong lobes are summed (radiance
        adds) with the primary lobe *before* per-image normalisation, so a
        sample can carry several highlights of different size and strength.
        weight is 1.0 / 0.0 per sample to allow a variable light count in one
        batched render.

        Args:
            rgb_lin: [B,3,H,W] linear RGB (0-1)
            stokes: [B,3,H,W] input Stokes (S0,S1,S2); only used for shape/context
            depth: [B,1,H,W] metric depth (meters)
            normals: [B,3,H,W] unit surface normals
            K: [B,3,3] camera intrinsics
            light_pos: Optional [B,3] light positions (camera coordinates); if None, sampled
            surface_roughness: Base Blinn-Phong exponent α (higher = sharper highlight)
            intensity: Scalar specular scale
            clamp_H: If True, normalizes each image's highlight to [0,1]

        Returns:
            H: [B,1,H,W] highlight luminance
            H_stokes: [B,3,H,W] highlight Stokes (S0,S1,S2)
            H_aop: [B,1,H,W] angle of polarization (radians)
            H_dop: [B,1,H,W] degree of linear polarization [0,1]
            light_pos: [B,3] light positions used
            pcloud: [B,3,H,W] reconstructed 3D points
            l: [B,3,H,W] light directions
            v: [B,3,H,W] view directions
        """
        B, _, H, W = rgb_lin.shape
        device = rgb_lin.device
        # 0) Sample random light positions (one per image)
        if light_pos is None:
            light_pos = self.sample_light_source(
                dist_to_camera=(0.3, 1),  # 0.3m to 1m from camera
                left_right_angle=(-110, 110),  # 110° left to 110° right
                above_below_angle=(-90, 90),  # 90° above to 90° below
                batch_size=B,
                device=device,
            )  # [B,3]
        # 1) Compute viewing and lighting geometry
        v, l, n, nl, nv, light_pos, pcloud = self.compute_viewing_lighting_geometry(
            depth,
            normals,
            K,
            light_pos,  # * torch.tensor([-1, -1, 1]).to(device)
        )

        # 2) Compute Blinn-Phong specular lobe with Fresnel modulation
        H = self.compute_blinn_phong_specular(
            v,
            l,
            n,
            nv,
            surface_roughness,
            intensity,
            self.F0,
        )
        # 2b) Additional point lights (v2): radiance adds, so sum the lobes.
        if extra_lights:
            for lp_k, w_k in extra_lights:
                v_k, l_k, n_k, _, nv_k, _, _ = self.compute_viewing_lighting_geometry(
                    depth, normals, K, lp_k
                )
                H_k = self.compute_blinn_phong_specular(
                    v_k, l_k, n_k, nv_k, surface_roughness, intensity, self.F0
                )
                H = H + H_k * w_k.to(H.dtype).view(-1, 1, 1, 1)
        if clamp_H:
            H = H / (
                H.amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
            )  # normalize to [0,1]

        # 3b) Optionally steepen the falloff to synthesize hard-edged,
        # high-gradient highlights (operates on the normalized lobe in [0,1]).
        # `concentration` additionally brightens the surviving core.
        H = apply_highlight_falloff(H, falloff, concentration)

        # 4) Compute polarization parameters from Fresnel theory
        H_dop, H_aop = self.compute_polarization_parameters(v, l, nl, self.n_rel)

        # 5) Build highlight Stokes vector
        S0_H, S1_H, S2_H = self.compute_highlight_stokes_vector(H, H_dop, H_aop)
        H_stokes = torch.cat([S0_H, S1_H, S2_H], dim=1)

        return H, H_stokes, H_aop, H_dop, light_pos, pcloud, l, v

    # @time_module("forward_pass")
    @torch.no_grad()
    def forward(
        self,
        rgb,
        pol=None,
        light_pos=None,
        intrinsic="compute",
        surface_roughness=80.0,
        intensity=10.0,
        highlight_falloff=0.0,
        highlight_density=0.0,
        # v2 supervision knobs. Defaults reproduce v1 exactly.
        light_color_jitter=0.0,
        num_lights=1,
        light_sampling_ranges=None,
        composite_mode="over",
        bloom_sigma=0.0,
        bloom_strength=0.0,
        # Large contiguous highlight parameters (direct injection into H; see
        # make_large_highlight_mask). large_highlight_prob=0 disables (default).
        large_highlight_prob=0.0,
        large_highlight_count=1,
        large_highlight_size=(0.12, 0.38),
        large_highlight_elongation=0.5,
        large_highlight_core_frac=0.22,
        large_highlight_peak=(0.7, 1.0),
        large_highlight_edge_wobble=0.25,
        # Geometric roughness parameters
        n_blobs=0,
        avg_blob_size=0.10,
        size_unit="fraction",
        size_spread=0.6,
        elongation_bias=0.6,
        falloff_mean=100,
        falloff_jitter=10,
        edge_wobble=1,
        warp_scale=18,
        min_separation=0.06,
        wavelength_px=1.0,
        wavelength_jitter=0.5,
        orientation_anisotropy=0.4,
        octaves=2,
        roughness_strength=1.5,
        seed=0,
        return_dataset_highlights=True,
        dataset_highlight_dilation=None,
        dataset_highlight_threshold=None,
        dataset_highlight_use_luminance=False,
        rendering_model="blinn_phong",
        geometry=None,
        pbr_roughness=(0.12, 0.4),
        pbr_f0=0.04,
        pbr_light_radius=(0.02, 0.12),
        pbr_material_variation=0.2,
        pbr_shadow_steps=0,
        material_options=None,
        surgical=None,
        surgical_options=None,
    ):
        """
        Forward pass for polar highlight synthesis with geometric roughness.

        Args:
            rgb: [B,3,H,W] RGB image (0-1 normalized)
            pol: Optional [B,3,H,W] Stokes (S0,S1,S2); if provided, returns stokes_highlighted
            light_pos: Optional [B,3] light positions; sampled if None
            intrinsic: [B,3,3] intrinsics or "compute" to use MoGe intrinsics
            surface_roughness: Base Blinn-Phong exponent α (float or [min, max]; if range, sampled log-uniform per sample)
            intensity: Specular strength multiplier (float or [min, max]; if range, sampled uniform per sample)
            highlight_falloff: Edge-hardness crop in [0,1) (float or [min,max]; uniform per sample). 0 = soft lobe.
            highlight_density: Brightness boost (>=0) of the pixels that survive the falloff crop
                                     (float or [min,max]; uniform per sample). Applies a gamma=1/(1+c) curve
                                     to the rescaled band, pushing survivors toward 1. 0 = no boost.
            light_color_jitter: Max HSV saturation of a random per-sample light tint (0 = white light, v1).
            num_lights: Number of point lights per sample; int or [min, max] (uniform integer per sample).
                        Extra lights are sampled with `light_sampling_ranges`
                        (dict: dist_to_camera, left_right_angle, above_below_angle) and their lobes summed.
            composite_mode: "over" (v1 alpha blend of white) or "additive" (v2: rgb + intensity*tint*H, clamped).
            bloom_sigma / bloom_strength: Add bloom_strength * GaussianBlur(H, bloom_sigma) to H (lens PSF /
                        veiling glare halo around the saturated core). 0 disables.
            # Geometric roughness parameters
            n_blobs: number of blobs
            avg_blob_size: avg diameter (fraction of min(H,W) or pixels)
            size_unit: "fraction" or "pixels"
            size_spread: lognormal spread; >0 => many small blobs
            elongation_bias: 0: circular, 1: very elongated on avg
            falloff_mean: mean softness (0=hard edge, 0.5=soft halo)
            falloff_jitter: variation of falloff per blob
            edge_wobble: amplitude of border perturbation (0..1)
            warp_scale: spatial scale (px) of border perturbation
            min_separation: keep centers apart (fraction of min(H,W))
            wavelength_px: wavelength in pixels
            wavelength_jitter: variation in wavelength
            orientation_anisotropy: anisotropy factor
            octaves: number of octaves for micro-geometry
            roughness_strength: average angular deviation (radians)
            seed: random seed
            return_dataset_highlights: Whether to compute dataset highlight masks
            dataset_highlight_dilation: Dilation kernel size for dataset highlights (optional)
            dataset_highlight_threshold: Brightness/luminance threshold for dataset highlights (optional)
            dataset_highlight_use_luminance: If True, use perceptually-weighted luminance for dataset highlights;
                                            if False, use simple mean brightness (default: False)
            material_options: PBR_MATERIALS overrides (ggx_material only).
            surgical: Optional [B] bool, rows from endoscopic datasets (ggx_material only):
                one headlight at the scope tip, wet-tissue materials
                (utilities/surgical_highlights.py).
            surgical_options: PBR_SURGICAL overrides for those rows.

        Returns:
            dict with keys:
                'highlight': [B,1,H,W]
                'rgb_highlighted': [B,3,H,W]
                'stokes_highlight': [B,3,H,W]
                'stokes_highlighted': Optional [B,3,H,W] if pol provided
                'depth': [B,1,H,W]
                'normals': [B,3,H,W]
                'H_dop': [B,1,H,W]
                'H_aop': [B,1,H,W]
                'intrinsic': [B,3,3]
                'light_pos': [B,3]
                'pcloud': [B,3,H,W]
                'light_dir': [B,3,H,W]
                'view_dir': [B,3,H,W]
                'surface_roughness': float or [B] tensor, resolved value(s) used for specular exponent
                'intensity': float or [B] tensor, resolved value(s) used for specular strength
        """
        # Ensure tensors are on GPU
        device = rgb.device
        rgb = rgb.to(device)
        if pol is not None:
            pol = pol.to(device)

        B, C, H, W = rgb.shape

        # Resolve highlight params: scalar or [min, max] -> per-sample tensor or scalar (sampling done here)
        surface_roughness = _resolve_highlight_param(
            surface_roughness, B, device, log_uniform=True
        )
        intensity = _resolve_highlight_param(intensity, B, device, log_uniform=False)
        # Falloff / edge-hardness: scalar or [min,max] (uniform per-sample). 0 = soft lobe.
        falloff = _resolve_highlight_param(
            highlight_falloff, B, device, log_uniform=False
        )
        # Concentration / brightness boost of the surviving core: scalar or
        # [min,max] (uniform per-sample). 0 = linear rescale (no boost).
        concentration = _resolve_highlight_param(
            highlight_density, B, device, log_uniform=False
        )

        # If intensity is scalar zero, skip all highlight and geometry computations (tensor => never skip)
        if not torch.is_tensor(intensity) and intensity == 0:

            def zeros_1hw(ch):
                return torch.zeros((B, ch, H, W), device=device, dtype=rgb.dtype)

            def zeros_b3():
                return torch.zeros((B, 3), device=device, dtype=rgb.dtype)

            def zeros_b33():
                return torch.zeros((B, 3, 3), device=device, dtype=rgb.dtype)

            result = {
                "highlight": zeros_1hw(1),
                "rgb_highlighted": rgb,
                "stokes_highlight": zeros_1hw(3),
                "depth": zeros_1hw(1),
                "normals": zeros_1hw(3),
                "H_dop": zeros_1hw(1),
                "H_aop": zeros_1hw(1),
                "intrinsic": zeros_b33(),
                "light_pos": zeros_b3(),
                "pcloud": zeros_1hw(3),
                "light_dir": zeros_1hw(3),
                "view_dir": zeros_1hw(3),
                "stokes_highlighted": pol if pol is not None else None,
                "supervision_mask": torch.ones_like(zeros_1hw(1)),
                "pixel_supervision_mask": torch.ones_like(zeros_1hw(1)),
                "surface_roughness": surface_roughness,
                "intensity": intensity,
                "highlight_falloff": falloff,
                "highlight_density": concentration,
                "light_color": torch.ones((B, 3), device=device, dtype=rgb.dtype),
                "n_lights": torch.zeros((B,), device=device, dtype=torch.long),
            }
            if (
                return_dataset_highlights
                and dataset_highlight_threshold is not None
                and dataset_highlight_dilation is not None
            ):
                result["dataset_highlights_soft_mask"] = get_soft_highlight_map(
                    rgb,
                    threshold=dataset_highlight_threshold,
                    use_luminance=dataset_highlight_use_luminance,
                )
                highlight_region = inpaint_pixel_mask(
                    result["dataset_highlights_soft_mask"],
                    0.0,
                    dataset_highlight_dilation,
                )
                result["pixel_supervision_mask"] = (~highlight_region).int()
            if "dataset_highlights_soft_mask" not in result:
                result["dataset_highlights_soft_mask"] = torch.zeros_like(
                    result["highlight"]
                )
            return result

        if rendering_model not in ("blinn_phong", "ggx", "ggx_material"):
            raise ValueError(f"Unknown rendering_model: {rendering_model}")
        depth, normals, moge_intrinsics = (
            self.compute_geometry(rgb) if geometry is None else geometry
        )
        if depth.shape != (B, 1, H, W) or normals.shape != rgb.shape:
            raise ValueError(
                "Geometry must match RGB: depth [B,1,H,W], normals [B,3,H,W]"
            )
        if rendering_model == "ggx_material":
            kw = dict(
                num_lights=num_lights,
                color_jitter=light_color_jitter,
                light_radius=pbr_light_radius,
                shadow_steps=pbr_shadow_steps,
                bloom_sigma=bloom_sigma,
                bloom_strength=bloom_strength,
            )
            k_used = moge_intrinsics if isinstance(intrinsic, str) else intrinsic
            rows = (
                torch.as_tensor(surgical, device=device).bool().view(-1)
                if surgical is not None
                else torch.zeros(B, dtype=torch.bool, device=device)
            )
            # Everyday and endoscopic rows have different scene models; each
            # group renders on its own and the rows are put back in order.
            parts = []
            for mask, opts in (
                (~rows, mh.material_options(material_options)),
                (rows, sh.surgical_options(material_options, surgical_options)),
            ):
                if bool(mask.any()):
                    idx = mask.nonzero()[:, 0]
                    sel = (lambda x: x) if bool(mask.all()) else (lambda x: x[idx])
                    parts.append((idx, self._forward_ggx_material(
                        sel(rgb), sel(depth), sel(normals), sel(k_used), options=opts, **kw
                    )))  # fmt: skip
            result = parts[0][1] if len(parts) == 1 else _merge_rows(parts, B)
            return self._finish_highlight_result(
                result,
                rgb,
                pol,
                return_dataset_highlights,
                dataset_highlight_threshold,
                dataset_highlight_dilation,
                dataset_highlight_use_luminance,
            )
        if rendering_model == "ggx":
            result = self._forward_ggx(
                rgb,
                pol,
                depth,
                normals,
                moge_intrinsics if isinstance(intrinsic, str) else intrinsic,
                light_pos,
                intensity,
                num_lights,
                light_sampling_ranges,
                light_color_jitter,
                pbr_roughness,
                pbr_f0,
                pbr_light_radius,
                pbr_material_variation,
                pbr_shadow_steps,
                bloom_sigma,
                bloom_strength,
            )
            return self._finish_highlight_result(
                result,
                rgb,
                pol,
                return_dataset_highlights,
                dataset_highlight_threshold,
                dataset_highlight_dilation,
                dataset_highlight_use_luminance,
            )

        # Apply geometric roughness to normals
        if n_blobs > 0:
            normals, _ = add_geometric_roughness_torch(
                normals,
                n_blobs=n_blobs,
                avg_blob_size=avg_blob_size,
                size_unit=size_unit,
                size_spread=size_spread,
                elongation_bias=elongation_bias,
                falloff_mean=falloff_mean,
                falloff_jitter=falloff_jitter,
                edge_wobble=edge_wobble,
                warp_scale=warp_scale,
                min_separation=min_separation,
                wavelength_px=wavelength_px,
                wavelength_jitter=wavelength_jitter,
                orientation_anisotropy=orientation_anisotropy,
                octaves=octaves,
                roughness_strength=roughness_strength,
                seed=seed,
                return_mask=False,
            )

        if isinstance(intrinsic, str):
            intrinsic = moge_intrinsics.to(device)
        else:
            intrinsic = intrinsic.to(device)

        # 3) Synthesize highlights and update Stokes parameters
        # Use dummy pol if not provided for the synthesis function
        pol_input = pol if pol is not None else torch.zeros_like(rgb)

        # Light position gets rescaled in relation to the average depth
        if light_pos is None:
            light_pos = self.sample_light_source(
                batch_size=B,
                device=device,
                **(light_sampling_ranges or {"dist_to_camera": (0.3, 1.0)}),
            )
        scene_scale = depth.sum((-2, -1)) / (depth > 0).sum((-2, -1)).clamp_min(1)
        light_pos_rescaled = light_pos * scene_scale

        # v2: additional point lights. Sampled here (same ranges as the primary
        # light unless `light_sampling_ranges` is given) and summed inside
        # synthesize_highlight_with_stokes before normalisation.
        k_max, extra_weights = _resolve_num_lights(num_lights, B, device)
        extra_lights = []
        if k_max > 1:
            ranges = dict(
                dist_to_camera=(0.3, 1.0),
                left_right_angle=(-110, 110),
                above_below_angle=(-90, 90),
            )
            if light_sampling_ranges:
                ranges.update(
                    {k: v for k, v in light_sampling_ranges.items() if v is not None}
                )
            for k in range(k_max - 1):
                lp_k = (
                    self.sample_light_source(batch_size=B, device=device, **ranges)
                    * scene_scale
                )
                extra_lights.append((lp_k, extra_weights[:, k]))
        n_lights = 1 + extra_weights.sum(dim=1).long()  # [B]

        H, H_stokes, H_aop, H_dop, light_pos_random, pcloud, light_dir, view_dir = (
            self.synthesize_highlight_with_stokes(
                rgb,
                pol_input,
                depth,
                normals,
                intrinsic,
                light_pos=light_pos_rescaled,
                surface_roughness=surface_roughness,
                intensity=intensity,
                falloff=falloff,
                concentration=concentration,
                extra_lights=extra_lights if extra_lights else None,
            )
        )

        # v2: bloom / veiling glare. Real lenses spread a saturated core into a
        # soft halo; adding a blurred copy of H synthesises that halo so both the
        # highlight head and the inpainter see (and are graded on) the seam.
        if (
            bloom_sigma
            and bloom_strength
            and float(bloom_sigma) > 0
            and float(bloom_strength) > 0
        ):
            H = (
                H + float(bloom_strength) * self.gaussian_blur(H, float(bloom_sigma))
            ).clamp(0, 1)

        # v2: per-sample light tint (white when light_color_jitter == 0).
        light_color = sample_light_color(
            B, light_color_jitter, device, rgb.dtype
        )  # [B,3]

        # 3c) Large contiguous highlights (the morphology the smooth Blinn-Phong
        # lobe never produces). `big` is a domed alpha map; we composite it with its
        # OWN alpha AFTER the lobe composite (NOT scaled by `intensity`), so its
        # brightness stays controlled instead of being driven to a blown-out 255
        # plateau. The highlight map records max(H, big) so the downstream inpaint /
        # supervision masks cover the whole blob and the token inpainter is trained
        # to reconstruct large-hole interiors against the clean tokens.
        big = None
        if large_highlight_prob and float(large_highlight_prob) > 0.0:
            big = make_large_highlight_mask(
                B,
                H.shape[-2],
                H.shape[-1],
                device,
                prob=float(large_highlight_prob),
                n_blobs=int(large_highlight_count),
                size_frac=large_highlight_size,
                elongation=float(large_highlight_elongation),
                core_frac=float(large_highlight_core_frac),
                peak=large_highlight_peak,
                edge_wobble=float(large_highlight_edge_wobble),
                dtype=H.dtype,
            )

        rgb_highlighted = self.update_rgb_with_highlight(
            rgb, H, intensity=intensity, light_color=light_color, mode=composite_mode
        )
        if big is not None:
            tint_b = light_color.to(rgb.dtype).view(-1, 3, 1, 1)
            if composite_mode == "additive":
                rgb_highlighted = (rgb_highlighted + big * tint_b).clamp(0, 1)
            else:
                # "over" composite of the (tinted) highlight using the blob's own alpha.
                rgb_highlighted = (rgb_highlighted * (1.0 - big) + big * tint_b).clamp(
                    0, 1
                )
            H = torch.clamp(torch.maximum(H, big), 0, 1)

        # 4) Update scene Stokes parameters with highlight contribution (only if pol provided)
        result = {
            "highlight": H,
            "rgb_highlighted": rgb_highlighted,
            "stokes_highlight": H_stokes,
            "depth": depth,
            "normals": normals,
            "H_dop": H_dop,
            "H_aop": H_aop,
            "intrinsic": intrinsic,
            "light_pos": light_pos_random if light_pos is None else light_pos,
            "pcloud": pcloud,
            "light_dir": light_dir,
            "view_dir": view_dir,
            "surface_roughness": surface_roughness,
            "intensity": intensity,
            "highlight_falloff": falloff,
            "highlight_density": concentration,
            "light_color": light_color,
            "n_lights": n_lights,
        }

        return self._finish_highlight_result(
            result,
            rgb,
            pol,
            return_dataset_highlights,
            dataset_highlight_threshold,
            dataset_highlight_dilation,
            dataset_highlight_use_luminance,
        )

    def _forward_ggx(
        self,
        rgb,
        pol,
        depth,
        normals,
        intrinsic,
        light_pos,
        intensity,
        num_lights,
        ranges,
        color_jitter,
        roughness,
        f0,
        radius,
        variation,
        shadow_steps,
        bloom_sigma,
        bloom_strength,
    ):
        b = rgb.shape[0]
        if not 0 <= f0 <= 1 or not 0 <= variation <= 1:
            raise ValueError("PBR F0 and material variation must be in [0,1]")
        if not 0 <= int(shadow_steps) <= 32:
            raise ValueError("PBR shadow steps must be between 0 and 32")
        k, weights = _resolve_num_lights(num_lights, b, rgb.device)
        ranges = ranges or dict(
            dist_to_camera=(0.3, 1.0),
            left_right_angle=(-110, 110),
            above_below_angle=(-90, 90),
        )
        lights = []
        for i in range(k):
            pos = (
                light_pos
                if i == 0 and light_pos is not None
                else self.sample_light_source(batch_size=b, device=rgb.device, **ranges)
            )
            weight = torch.ones(b, device=rgb.device) if i == 0 else weights[:, i - 1]
            color = sample_light_color(b, color_jitter, rgb.device)
            lights.append((pos, weight, color))
        # Float32 prevents GGX overflow for smooth surfaces under mixed precision.
        with torch.autocast(device_type=rgb.device.type, enabled=False):
            points = self.backproject_depth(
                torch.nan_to_num(depth.float()), intrinsic.float()
            )
            kernel = getattr(self, "specular_kernel", render_specular)
            radiance, stokes, light_dir, view = kernel(
                points,
                normals,
                depth.float(),
                intrinsic.float(),
                lights,
                roughness=roughness,
                f0=f0,
                light_radius=radius,
                intensity=intensity,
                material_variation=variation,
                shadow_steps=int(shadow_steps),
            )
            if bloom_sigma > 0 and bloom_strength > 0:
                # Lens scattering redistributes energy before sensor clipping.
                strength = min(float(bloom_strength), 1.0)
                radiance = (1 - strength) * radiance + strength * self.gaussian_blur(
                    radiance, bloom_sigma
                )
                stokes = (1 - strength) * stokes + strength * self.gaussian_blur(
                    stokes, bloom_sigma
                )
            sensor = getattr(self, "sensor_kernel", compose_sensor)
            composed, highlight, dop, aop = sensor(rgb, radiance, stokes)
        return dict(
            highlight=highlight,
            specular_radiance=radiance,
            rgb_highlighted=composed.to(rgb.dtype),
            stokes_highlight=stokes,
            depth=depth,
            normals=normals,
            intrinsic=intrinsic,
            H_dop=dop,
            H_aop=aop,
            light_pos=lights[0][0],
            pcloud=points,
            light_dir=light_dir,
            view_dir=view,
            surface_roughness=roughness,
            intensity=intensity,
            highlight_falloff=0.0,
            highlight_density=0.0,
            light_color=lights[0][2],
            n_lights=1 + weights.sum(1).long(),
            rendering_model="ggx",
        )

    def material_prior(self, path, device):
        """Lazily loaded DMS46 segmenter, kept out of state_dict/checkpoints."""
        prior = getattr(self, "_material_prior", None)
        if prior is None or getattr(self, "_material_prior_path", None) != path:
            prior = MaterialPrior(path).to(device)
            object.__setattr__(self, "_material_prior", prior)
            object.__setattr__(self, "_material_prior_path", path)
        return prior.to(device)

    def _forward_ggx_material(
        self,
        rgb,
        depth,
        normals,
        intrinsic,
        *,
        num_lights,
        color_jitter,
        light_radius,  # unused: the source size is angular (LIGHT_ANGULAR_RADIUS)
        shadow_steps,
        bloom_sigma,  # unused: per-image glare from BLOOM_SIGMA / BLOOM_STRENGTH
        bloom_strength,
        options=None,
    ):
        """GGX highlights only on glossy materials, lights aimed at them (utilities/material_highlights.py)."""
        opts = mh.material_options(options)
        # Endoscopic rows: headlight at the scope tip, wet-tissue materials.
        surgical = opts.get("DOMAIN") == "surgical"
        coat = surgical and opts.get("TISSUE_MODEL", "shading") == "coat"
        b, _, h, w = rgb.shape
        device = rgb.device
        scale_px = h / 448.0
        # Coarse passes (calibration, guided-filter coefficients) run at ~448 px.
        coarse = int(opts["CALIBRATION_STRIDE"]) or max(1, int(round(scale_px)))
        with torch.autocast(device_type=device.type, enabled=False):
            # Materials at the segmenter's ~512 px; only the final maps are upsampled.
            probs = self.material_prior(opts["MODEL"], device)(rgb, native=True)
            if surgical:
                # No panes in the body: DMS46 "water"/"glass" on tissue is a wet film.
                maps = sh.surgical_material_maps(probs, rgb, opts)
                transparent = filled = torch.zeros_like(maps["spec_weight"])
            else:
                maps = sample_material_maps(
                    probs,
                    gloss_scale=float(opts["GLOSS_SCALE"]),
                    roughness_variation=float(opts["ROUGHNESS_VARIATION"]),
                )
                transparent, filled = fill_transparent(
                    maps, probs, float(opts["TRANSPARENT_MAX_HOLE"])
                )
            # Material-only gloss probability: the engine may label bright
            # pixels on matte materials as clean (MATTE_BRIGHT_NEGATIVES).
            # Endoscopic rows have no such prior (wet tissue shines anywhere).
            maps["gloss_prior"] = (
                torch.ones_like(probs[:, :1]) if surgical else gloss_probability(probs)
            )
            del probs
            maps["transparent"], maps["filled"] = transparent, filled
            maps = upsample_maps(maps, (h, w))
            transparent, filled = maps.pop("transparent"), maps.pop("filled")
            gloss_prior = maps.pop("gloss_prior")
            # Same materials, sharper or broader lobes from image to image.
            rough_scale = mh.log_uniform(opts["ROUGHNESS_SCALE"], b, device).view(b, 1, 1, 1)
            maps["roughness"] = (maps["roughness"] * rough_scale).clamp(0.02, 1)
            depth = torch.nan_to_num(depth.float())
            valid = (
                (depth > 0)
                & torch.isfinite(normals).all(1, keepdim=True)
                & (normals.square().sum(1, keepdim=True) > 1e-8)
            )
            edge = mh.occlusion_edges(
                depth,
                valid,
                float(opts["EDGE_THRESHOLD"]),
                int(round(float(opts["EDGE_DILATION"]) * scale_px)),
            )
            # Depth edges inside a pane belong to the scene behind the glass.
            edge = edge & ~((transparent > 0.5) & valid)
            n = mh.smooth_normals(
                normals, edge, float(opts["NORMAL_SMOOTHING"]) * scale_px
            )
            points = self.backproject_depth(depth, intrinsic.float())
            radius_px = int(round(float(opts["GUIDED_RADIUS"]) * scale_px))
            if bool((transparent > 0.5).any()):
                snapped = mh.guided_filter(
                    mh.grey(rgb), transparent, radius_px, float(opts["GUIDED_EPS"]), coarse
                ).clamp(0, 1)
                # Edge snapping refines a pane's border; it must not carve what is
                # seen through the pane (a fish has strong edges) out of its
                # confident interior, nor filled see-through holes.
                transparent = torch.where(transparent > 0.85, torch.maximum(snapped, transparent), snapped)
                transparent = torch.maximum(transparent, filled)
                rays = self.backproject_depth(torch.ones_like(depth), intrinsic.float())
                pane, coherence, plane_points = mh.pane_normals(
                    n, transparent > 0.5, points=points, rays=rays, weight=valid
                )
                # Pane membership is decided hard and only feathered spatially: a
                # soft weight from uncertain class probabilities would put the
                # blend band (no highlight) in the middle of the glass.
                hard = ((transparent > 0.5) & (coherence < float(opts["PANE_COHERENCE"]))) | (filled > 0.5)
                flatten = mh._blur(hard.float(), 1.0 * scale_px)
                # What is seen through a hole in the pane (a fish) takes the pane's normal.
                flatten = torch.maximum(flatten, filled)
                n = F.normalize(n + flatten * (pane - n), dim=1, eps=1e-6)
                # The blend band sweeps the normal through every orientation
                # between pane and surroundings: a thin false highlight line.
                band = (flatten > 0.05) & (flatten < 0.95)
                edge = edge | (F.max_pool2d(band.float(), 3, stride=1, padding=1) > 0)
                # Positions too: depth on a pane is the scene behind the glass.
                # Pixels without valid depth inside a pane get the plane (the
                # depth model often gives up on glass), not a hole in the gloss.
                inside = (flatten > 0.5) & (transparent > 0.5)
                plane_points = torch.where(
                    valid | inside, plane_points, torch.zeros_like(plane_points)
                )
                points = torch.where(inside & ~valid, plane_points, points)
                points = points + flatten * (plane_points - points) * valid
                valid = valid | inside
                depth = torch.where(valid, points[:, 2:3], depth)
                edge = edge & ~(inside & (flatten > 0.95))
            spec_weight = mh.refine_gloss_mask(
                maps["spec_weight"],
                rgb,
                int(round(float(opts["MASK_OPENING"]) * scale_px)),
                radius_px,
                float(opts["GUIDED_EPS"]),
                coarse,
            )
            spec_weight = torch.maximum(spec_weight, maps["spec_weight"] * filled)
            crease = mh.normal_creases(
                n,
                float(opts["CREASE_THRESHOLD"]),
                max(1, int(round(scale_px))),
            ) & (transparent <= 0.5)
            edge = edge | crease
            # Feathered suppression: a binary cut leaves a hard dark gap.
            keep = (1 - mh._blur(edge.float(), float(opts["FEATHER"]) * scale_px)).clamp(0, 1)
            spec_weight = mh._blur(spec_weight, float(opts["FEATHER"]) * scale_px * 0.5) * keep * (~edge).float()
            if surgical:
                # Vignetting at the scope border reads as a slope to shape from shading.
                spec_weight = spec_weight * sh.fov_fade(maps["fov"], float(opts["FOV_EDGE_FADE"]) * scale_px)
            scale = (
                torch.where(valid, depth, 0).sum((-2, -1), keepdim=True)
                / valid.sum((-2, -1), keepdim=True).clamp_min(1)
            ).clamp_min(1e-3)
            points_n = torch.nan_to_num(points) / scale
            cos_view = (n * F.normalize(-points_n, dim=1, eps=1e-6)).sum(
                1, keepdim=True
            )
            score = mh.glossy_score(
                spec_weight,
                maps["roughness"],
                edge,
                cos_view,
                float(opts["MIN_COS_VIEW"]),
            )
            # Shading normals: geometry plus relief read from image detail on
            # textured materials (lights are still aimed with the geometric normals).
            bump_on = (torch.rand(b, device=device) < float(opts["BUMP_PROB"])).float()
            bump_amount = maps["bump"] * (
                mh.log_uniform(opts["BUMP_STRENGTH"], b, device) * bump_on
            ).view(b, 1, 1, 1)
            n_shade = mh.bump_normals(n, rgb, bump_amount, scale_px)
            if coat:
                # Tissue (SurgAware's scene model): smoothed geometry plus a
                # micro-relief bump from the frame's fine texture; the wet coat
                # breaks into the sparkle of real wet tissue along it.
                n_geo = F.normalize(mh._blur(n, float(opts["COAT_GEOMETRY_SMOOTHING"]) * scale_px), dim=1, eps=1e-6)
                relief = sh.relief_slope(rgb, maps["fov"], float(opts["RELIEF_SIGMA"]) * scale_px)
                amplitude = (mh.uniform(opts["RELIEF_AMPLITUDE"], b, device) * scale_px).view(b, 1, 1, 1)
                n_tissue = sh.tilt_normals(n_geo, relief, amplitude)
                n_shade = F.normalize(n_tissue + maps["metallic"] * (n_shade - n_tissue), dim=1, eps=1e-6)
                shape_confidence = torch.ones_like(spec_weight)
            elif surgical:
                # Tissue: shape from the image's shading under the scope light,
                # a little smoothed geometry, optional texture glints.
                # Instruments keep the geometric (+ bump) normals.
                rays = self.backproject_depth(torch.ones_like(depth), intrinsic.float())
                view = F.normalize(-rays, dim=1, eps=1e-6)
                n_tissue, shape_confidence = sh.shading_normals(
                    rgb,
                    maps["fov"],
                    view,
                    mh.log_uniform(opts["SHADE_SIGMA"], b, device),
                    mh.log_uniform(opts["SHADE_REF_SIGMA"], b, device),
                    mh.uniform(opts["SHADE_GAIN"], b, device),
                    scale_px,
                    ridge_length=mh.log_uniform(opts["RIDGE_LENGTH"], b, device),
                )
                n_geo = F.normalize(mh._blur(n, float(opts["GEOMETRY_SMOOTHING"]) * scale_px), dim=1, eps=1e-6)
                blend = mh.uniform(opts["GEOMETRY_BLEND"], b, device).view(b, 1, 1, 1)
                n_tissue = F.normalize(n_tissue + blend * (n_geo - n_tissue), dim=1, eps=1e-6)
                glint_on = (torch.rand(b, device=device) < float(opts["GLINT_PROB"])).float()
                glint = (mh.log_uniform(opts["GLINT_SLOPE"], b, device) * glint_on).view(b, 1, 1, 1)
                n_tissue = sh.tilt_normals(n_tissue, sh.texture_slope(rgb, maps["fov"], scale_px), glint)
                n_shade = F.normalize(n_tissue + maps["metallic"] * (n_shade - n_tissue), dim=1, eps=1e-6)
            glossy_fraction = (score > 0).float().mean((1, 2, 3))
            has_highlight = glossy_fraction >= float(opts["MIN_GLOSSY_FRACTION"])
            tint = (
                mh.metal_tint(rgb, maps["metallic"])
                if bool((maps["metallic"] > 0.01).any())
                else None
            )
            k, extra = _resolve_num_lights(opts["NUM_LIGHTS"] if surgical else num_lights, b, device)
            exposure = mh.log_uniform(opts["EXPOSURE"], b, device)
            kernel = getattr(self, "specular_kernel", render_specular)
            shading = dict(
                f0=maps["f0"],
                intensity=1.0,
                material_variation=0.0,
                shadow_steps=int(shadow_steps),
                max_normal_variance=float(opts["MAX_NORMAL_VARIANCE"]),
            )

            grazing_score = score * (1 - cos_view).clamp(0, 1).square()

            def sub(x):  # coarse grid by striding: no averaging across edges
                return None if x is None else x[..., ::coarse, ::coarse]

            k_coarse = intrinsic.float().clone()
            k_coarse[:, :2] = k_coarse[:, :2] / coarse
            k_coarse[:, :2, 2] = (intrinsic[:, :2, 2].float() + 0.5) / coarse - 0.5
            coarse_inputs = dict(
                shading,
                f0=sub(maps["f0"]),
                roughness=sub(maps["roughness"]),
                spec_weight=sub(spec_weight),
                specular_color=sub(tint),
            )
            if surgical:
                # Typical film roughness, for the exposure dimming below.
                w_gloss = spec_weight.flatten(1)
                r_surgical = (maps["roughness"].flatten(1) * w_gloss).sum(1) / w_gloss.sum(1).clamp_min(1e-6)
            lights, first = [], None
            for i in range(k):
                angular = mh.log_uniform(opts["LIGHT_ANGULAR_RADIUS"], b, device)
                if surgical:
                    # The source sits at the scope tip, next to the lens: no
                    # aiming, highlights land where wet tissue faces the scope.
                    distance = torch.ones(b, device=device)
                    pos = sh.headlight_positions(b, opts["LIGHT_OFFSET"], device)
                    target = score.flatten(1).argmax(1)
                else:
                    distance = mh.uniform(opts["LIGHT_DISTANCE"], b, device)
                    grazing = torch.rand(b, device=device) < float(opts["GRAZING_PROB"])
                    aim = torch.where(grazing.view(b, 1, 1, 1), grazing_score, score)
                    pos, target = mh.place_mirror_lights(
                        points_n, n, aim, distance, float(opts["AIM_JITTER_DEG"])
                    )
                # Strip/tube sources: axis across the light direction, random length.
                p_t = points_n.flatten(2).gather(2, target.view(b, 1, 1).expand(-1, 3, 1))[..., 0]
                to_light = F.normalize(pos - p_t, dim=1, eps=1e-6)
                axis = torch.randn(b, 3, device=device)
                axis = F.normalize(axis - (axis * to_light).sum(1, keepdim=True) * to_light, dim=1, eps=1e-6)
                is_tube = (torch.rand(b, device=device) < float(opts["TUBE_PROB"])).float()
                tube_len = angular * distance * mh.log_uniform(opts["TUBE_ASPECT"], b, device) * is_tube
                # Effective lobe width at the aimed pixel (roughness + source size).
                r_t = (
                    r_surgical
                    if surgical
                    else maps["roughness"].flatten(1).gather(1, target[:, None])[:, 0]
                )
                alpha_eff = (r_t.clamp(0.045, 1).pow(4) + angular.square()).sqrt()
                dimming = (float(opts["EXPOSURE_REF_ALPHA"]) / alpha_eff).clamp(max=1)
                # Sometimes a wide lobe stays bright: long, saturated falloffs.
                dimming = dimming.pow(mh.uniform(opts["DIMMING_POWER"], b, device))
                color = mh.light_colors(b, opts, device, sample_light_color)
                if surgical:
                    color = sh.camera_highlight_color(
                        rgb, maps["fov"], color, float(opts["CAMERA_COLOR_PROB"]), float(opts["CAMERA_COLOR_MIN_AREA"])
                    )
                active = has_highlight.float()
                if i > 0:
                    active = active * extra[:, i - 1].float()
                if coat:
                    # No exposure calibration: the frame's irradiance sets the
                    # brightness in the final render.
                    lights.append((pos, active, color, angular * distance, (axis, tube_len)))
                    if first is None:
                        first = (pos, target, color)
                    continue
                # Calibrate this light's power on a coarse render: its peak and
                # its visible footprint are smooth statistics.
                entry_tail = (angular * distance, (axis, tube_len))
                rad_c, _, _, _ = kernel(
                    sub(points),
                    sub(n_shade),
                    sub(depth),
                    k_coarse,
                    [(pos, torch.ones(b, device=device), color) + entry_tail],
                    **coarse_inputs,
                )
                level = exposure if i == 0 else exposure * mh.uniform(
                    opts["SECONDARY_EXPOSURE"], b, device
                )
                level = level * dimming
                gain = level / mh.peak_radiance(rad_c, 5).clamp_min(1e-8)
                max_area = mh.log_uniform(opts["MAX_VISIBLE_AREA"], b, device)
                if surgical:
                    # A large facing region keeps clipped cores and loses its
                    # tails (dimming it would leave a faint wash): the footprint
                    # cap concentrates the lobe instead, peak kept at level.
                    concentration = sh.concentration_power(
                        rad_c * gain.view(b, 1, 1, 1), level, max_area, float(opts["VISIBLE_LEVEL"])
                    )
                    gain = gain * active
                else:
                    cap = mh.core_area_gain(rad_c, max_area, float(opts["VISIBLE_LEVEL"]))
                    gain = torch.minimum(gain, cap) * active
                lights.append((pos, gain, color) + entry_tail)
                if first is None:
                    first = (pos, target, color)
            # One full-resolution render for all lights. Source radii differ per
            # light, so each light carries its own radius.
            if coat:
                # Clear coat over the tissue's own rough lobe, both lit by the
                # irradiance read from the frame (radiance = BRDF * E). Steel
                # keeps its own roughness and F0 in the sharp lobe.
                metal = maps["metallic"]
                irradiance = sh.scope_irradiance(
                    rgb, maps["fov"], float(opts["IRRADIANCE_SIGMA"]) * scale_px,
                    mh.uniform(opts["REFERENCE_ALBEDO"], b, device),
                ) * mh.log_uniform(opts["COAT_EXPOSURE"], b, device).view(b, 1, 1, 1)
                contrast = mh.uniform(opts["WETNESS_CONTRAST"], b, device).view(b, 1, 1, 1)
                wetness = 1 + contrast * (2 * sh.smooth_field(b, h, w, float(opts["WETNESS_CELL"]) * scale_px, device) - 1)
                coat_w = (mh.uniform(opts["COAT_WEIGHT"], b, device).view(b, 1, 1, 1) * wetness).clamp(0, 1)
                r_coat = mh.uniform(opts["COAT_ROUGHNESS"], b, device).view(b, 1, 1, 1)
                lobes = [
                    (r_coat + metal * (maps["roughness"] - r_coat), float(opts["COAT_F0"]) + metal * (maps["f0"] - float(opts["COAT_F0"])), coat_w + metal * (1 - coat_w)),
                    (mh.uniform(opts["BASE_ROUGHNESS"], b, device).view(b, 1, 1, 1).expand_as(coat_w), float(opts["BASE_F0"]), 1 - metal),
                ]
                radiance = stokes = 0
                for r_lobe, f0_lobe, w_lobe in lobes:
                    rad_l, stokes_l, light_dir, view = kernel(
                        points,
                        n_shade,
                        depth,
                        intrinsic.float(),
                        lights,
                        **dict(shading, f0=f0_lobe),
                        roughness=r_lobe,
                        spec_weight=spec_weight * w_lobe,
                        specular_color=tint,
                        irradiance=irradiance,
                    )
                    radiance, stokes = radiance + rad_l, stokes + stokes_l
            elif surgical:
                # Highlights are as bright as the scope light reaching the tissue,
                # and only where the shading carries shape. Final render only:
                # the exposure calibration normalizes to the peak.
                confidence = shape_confidence + maps["metallic"] * (1 - shape_confidence)
                spec_weight = spec_weight * maps["lit"] * confidence
            if not coat:
                radiance, stokes, light_dir, view = kernel(
                    points,
                    n_shade,
                    depth,
                    intrinsic.float(),
                    lights,
                    roughness=maps["roughness"],
                    spec_weight=spec_weight,
                    specular_color=tint,
                    **shading,
                )
            if surgical and not coat:
                radiance, stokes = sh.concentrate(radiance, stokes, level, concentration)
            if surgical:
                # Blurred like the rest of the frame (optics, demosaicing, upscaling).
                blur = mh.log_uniform(opts["OPTICS_BLUR"], b, device) * scale_px
                radiance, stokes = sh.optics_blur(radiance, blur), sh.optics_blur(stokes, blur)
            # Lens veiling glare with a per-image radius and strength: from a
            # tight core to a long halo (replaces HIGHLIGHT_BLOOM here).
            sig = opts["BLOOM_SIGMA"]
            lo, hi = (float(v) * scale_px for v in (sig if isinstance(sig, (list, tuple)) else (sig, sig)))
            levels = [lo, (lo * hi) ** 0.5, hi] if hi > lo else [lo, lo * 1.5, lo * 2.25]
            glare_sigma = mh.log_uniform(opts["BLOOM_SIGMA"], b, device) * scale_px
            glare_strength = mh.log_uniform(opts["BLOOM_STRENGTH"], b, device)
            radiance = mh.veiling_glare(radiance, glare_sigma, glare_strength, levels)
            stokes = mh.veiling_glare(stokes, glare_sigma, glare_strength, levels)
            sensor = getattr(self, "sensor_kernel", compose_sensor)
            composed, highlight, dop, aop = sensor(rgb, radiance, stokes)
        pos, target, color = first
        return dict(
            highlight=highlight,
            specular_radiance=radiance,
            rgb_highlighted=composed.to(rgb.dtype),
            stokes_highlight=stokes,
            depth=depth,
            normals=n_shade,
            intrinsic=intrinsic,
            H_dop=dop,
            H_aop=aop,
            light_pos=pos * scale.view(b, 1),
            pcloud=points,
            light_dir=light_dir,
            view_dir=view,
            surface_roughness=maps["roughness"],
            intensity=exposure,
            highlight_falloff=0.0,
            highlight_density=0.0,
            light_color=color,
            n_lights=(1 + extra.sum(1).long()) * has_highlight.long(),
            rendering_model="ggx_material",
            spec_weight=spec_weight,
            gloss_prior=gloss_prior,
            material=maps["material"],
            metallic=maps["metallic"],
            occlusion_edges=edge,
            glossy_fraction=glossy_fraction,
            has_highlight=has_highlight,
            light_target=target,
        )

    def _finish_highlight_result(
        self,
        result,
        rgb,
        pol,
        return_dataset_highlights,
        dataset_highlight_threshold,
        dataset_highlight_dilation,
        dataset_highlight_use_luminance,
    ):
        # Dataset Highlights are thresholded here
        if (
            return_dataset_highlights
            and dataset_highlight_threshold is not None
            and dataset_highlight_dilation is not None
        ):
            dataset_highlights_soft_mask = get_soft_highlight_map(
                rgb,
                threshold=dataset_highlight_threshold,
                use_luminance=dataset_highlight_use_luminance,
            )
            result["dataset_highlights_soft_mask"] = dataset_highlights_soft_mask
            # The brightness threshold was already applied by the soft-map
            # function. Exclude every detected pixel, then dilate once.
            highlight_region = inpaint_pixel_mask(
                dataset_highlights_soft_mask, 0.0, dataset_highlight_dilation
            )

            # 4. SUPERVISION mask = everywhere except highlights
            result["pixel_supervision_mask"] = (~highlight_region).int()
        # Only compute stokes_highlighted if pol was provided
        if pol is not None:
            H_stokes = result["stokes_highlight"]
            S0_H, S1_H, S2_H = H_stokes[:, 0:1], H_stokes[:, 1:2], H_stokes[:, 2:3]
            stokes_updated = self.update_stokes_with_highlight(pol, S0_H, S1_H, S2_H)
            result["stokes_highlighted"] = stokes_updated
        else:
            result["stokes_highlighted"] = None

        if "dataset_highlights_soft_mask" not in result:
            result["dataset_highlights_soft_mask"] = torch.zeros_like(
                result["highlight"]
            )
        if "pixel_supervision_mask" not in result:
            result["pixel_supervision_mask"] = torch.ones_like(result["highlight"])
        return result


def get_soft_highlight_map(
    rgb_image: torch.Tensor, threshold: float = 0.7, use_luminance: bool = False
) -> torch.Tensor:
    """
    Create a soft map of highlights from an RGB image.

    Returns 0 for brightness/luminance <= threshold, 1 for brightness/luminance == 1,
    with smooth linear interpolation in between.

    Args:
        rgb_image: Input RGB image tensor of shape [B, 3, H, W] with values in [0, 1]
        threshold: Threshold value for highlight detection (default: 0.7)
        use_luminance: If True, use perceptually-weighted luminance (0.299*R + 0.587*G + 0.114*B);
                      if False, use simple mean brightness (default: False)

    Returns:
        Soft highlight map tensor of shape [B, 1, H, W] with values in [0, 1]
    """
    # Compute brightness/luminance
    if use_luminance:
        # Perceptually-weighted luminance: 0.299*R + 0.587*G + 0.114*B
        luminance_weights = torch.tensor(
            [0.299, 0.587, 0.114], dtype=rgb_image.dtype, device=rgb_image.device
        ).view(1, 3, 1, 1)
        brightness = (rgb_image * luminance_weights).sum(
            dim=1, keepdim=True
        )  # Shape: [B, 1, H, W]
    else:
        # Simple mean brightness across RGB channels
        brightness = rgb_image.mean(dim=1, keepdim=True)  # Shape: [B, 1, H, W]

    # Linear interpolation from (threshold, 0) to (1, 1)
    # For brightness > threshold: (brightness - threshold) / (1 - threshold)
    # For brightness <= threshold: 0
    soft_highlights = (brightness - threshold) / (1 - threshold)
    soft_highlights = torch.clamp(
        soft_highlights, min=0.0
    )  # Clamp negative values to 0

    return soft_highlights  # Shape: [B, 1, H, W]
