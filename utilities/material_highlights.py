"""Material-aware GGX highlights: where a highlight can appear and how bright it is.

Pipeline (per image, all on the GPU):

1. Materials: DMS46 class probabilities -> spec_weight / roughness / F0 /
   metallic maps (utilities.material_prior). Stone, fur, foliage, fabric get
   spec_weight 0: they never shine.
2. Geometry: MoGe normals are smoothed inside surfaces (normalized
   convolution that stops at depth edges) and highlights are suppressed on
   occlusion boundaries, where single-view normals are unreliable. On glass,
   water and mirrors the depth model sees through the pane (or into the
   mirror), so each connected pane gets one flat normal, its region mean.
3. Lights: instead of random positions that mostly miss every glossy
   surface, a target pixel is drawn on a glossy, front-facing surface and the
   light is placed along the mirror direction of the view ray there (with a
   small angular jitter), at a random distance. Every light therefore makes a
   visible highlight on a surface that can carry one.
4. Exposure: each light's power is set so its peak added linear radiance hits
   a sampled exposure. Exposures above ~1 clip to a saturated core, as real
   specular highlights usually do. As with a real light of fixed power, wide
   lobes (rough surfaces, large sources) are dimmer: the target exposure is
   scaled by EXPOSURE_REF_ALPHA / effective GGX alpha at the aimed pixel.
   The light's size is angular, so a near light is not automatically a huge one.
   Each light's visible footprint is capped at MAX_VISIBLE_AREA of the frame,
   so a broad lobe never turns a whole scene (or a large pane) into chrome.

Images without any glossy material get no highlight (a clean sample).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from utilities.material_prior import _components
from utilities.specular_rendering import srgb_to_linear

DEFAULT_MATERIAL_OPTIONS = dict(
    MODEL="DATA/models/dms46/DMS46_v1.pt",
    GLOSS_SCALE=1.25,  # multiplies every material's P(glossy); calibrated on Hypersim
    ROUGHNESS_VARIATION=0.15,  # coherent +-15% roughness wear within a surface
    EXPOSURE=(0.2, 40.0),  # peak added linear radiance, log-uniform; >1 clips, ~1/3 of lights stay faint
    SECONDARY_EXPOSURE=(0.25, 1.0),  # extra lights, relative to the first
    EXPOSURE_REF_ALPHA=0.05,  # lobes wider than this GGX alpha get proportionally dimmer peaks
    LIGHT_DISTANCE=(0.3, 2.0),  # light-to-surface distance, mean-depth units
    LIGHT_ANGULAR_RADIUS=(0.01, 0.08),  # source radius / distance (rad), log-uniform
    AIM_JITTER_DEG=4.0,  # angular offset of the light from the exact mirror direction
    MIN_GLOSSY_FRACTION=0.002,  # below this glossy area the image stays clean
    EDGE_THRESHOLD=0.06,  # relative depth jump per pixel (at 448 px) marking an occlusion edge
    EDGE_DILATION=1,  # px at 448
    CREASE_THRESHOLD=0.02,  # 3x3 normal spread (1-|mean n|^2, ~16 deg) treated as an unreliable crease
    MAX_NORMAL_VARIANCE=0.01,  # cap on the kernel's specular-antialiasing widening
    NORMAL_SMOOTHING=3.0,  # Gaussian sigma (px at 448) inside surfaces; glossy lobes magnify normal wobble
    TRANSPARENT_MAX_HOLE=0.03,
    PANE_COHERENCE=0.9,  # flatten a pane only if its normals are less coherent than this (seen-through)  # enclosed non-pane regions below this frame fraction are see-through holes
    MAX_VISIBLE_AREA=(0.004, 0.14),  # per light, log-uniform: cap on the frame fraction with added radiance > VISIBLE_LEVEL
    VISIBLE_LEVEL=0.1,  # linear radiance that is plainly visible on dark surfaces
    MIN_COS_VIEW=0.15,  # skip grazing surfaces when aiming lights
    MASK_OPENING=2,  # px at 448: removes glossy slivers thinner than ~2*this+1 (segmentation boundary bands)
    GUIDED_RADIUS=6,  # px at 448: guided filter snapping material borders to image edges (0 disables)
    GUIDED_EPS=1e-3,
    # Heterogeneity of the supervision (all drawn per image or per light).
    ROUGHNESS_SCALE=(0.75, 1.8),  # per image, log-uniform: sharper or broader lobes on the same materials
    DIMMING_POWER=(0.4, 1.0),  # per light: 1 = wide lobes fully dimmed (physical), 0.4 = wide AND bright
    TUBE_PROB=0.3,  # per light: strip/tube source (anisotropic lobe) instead of a sphere
    TUBE_ASPECT=(2.0, 12.0),  # tube length / source radius
    COLOR_TEMPERATURE=(2700.0, 10000.0),  # per light, kelvin: tungsten to shade/overcast
    DAYLIGHT_SHARE=0.5,  # per light: daylight (DAYLIGHT_SPLIT..max K) vs artificial (min..DAYLIGHT_SPLIT K)
    DAYLIGHT_SPLIT=5000.0,
    TINT=0.04,  # extra green/magenta-ish tint (fluorescent/LED), max HSV saturation
    COLORED_LIGHT_PROB=0.05,  # per light: a clearly coloured source
    COLORED_SATURATION=(0.15, 0.45),
    BLOOM_SIGMA=(1.5, 16.0),  # per image, px at 448, log-uniform: veiling-glare halo radius
    BLOOM_STRENGTH=(0.005, 0.2),  # per image, log-uniform: fraction of energy in the halo
    BUMP_PROB=0.7,  # per image: modulate highlights by image detail on textured materials
    BUMP_STRENGTH=(0.05, 1.0),  # per image, log-uniform
    GRAZING_PROB=0.25,  # per light: aim at grazing surfaces (long streaks on floors and tables)
    CALIBRATION_STRIDE=0,  # per-light calibration grid stride; 0 = auto (~448 px)
    FEATHER=1.5,  # px at 448: soft fade where highlights are suppressed (edges, mask borders)
)


def blackbody_rgb(kelvin: torch.Tensor) -> torch.Tensor:
    """Linear-RGB colour [B,3] (max channel 1) of a blackbody, Tanner Helland's sRGB fit."""
    t = kelvin.float() / 100.0
    r = torch.where(t <= 66, torch.full_like(t, 255.0), 329.698727446 * (t - 60).clamp_min(1e-3).pow(-0.1332047592))
    g = torch.where(
        t <= 66,
        99.4708025861 * t.clamp_min(1e-3).log() - 161.1195681661,
        288.1221695283 * (t - 60).clamp_min(1e-3).pow(-0.0755148492),
    )
    b = torch.where(
        t >= 66,
        torch.full_like(t, 255.0),
        torch.where(t <= 19, torch.zeros_like(t), 138.5177312231 * (t - 10).clamp_min(1e-3).log() - 305.0447927307),
    )
    rgb = srgb_to_linear((torch.stack((r, g, b), 1) / 255.0).clamp(0, 1))
    return rgb / rgb.amax(1, keepdim=True).clamp_min(1e-6)


def light_colors(b: int, opts: dict, device, hsv_tint) -> torch.Tensor:
    """Per-light colour: colour temperature x small tint, occasionally a coloured source."""
    # Two populations: artificial light (lo..split K) and daylight (split..hi K),
    # each uniform in mired (1e6 / K, the perceptually even scale).
    lo, hi = (float(v) for v in opts["COLOR_TEMPERATURE"])
    split = min(max(float(opts["DAYLIGHT_SPLIT"]), lo), hi)
    daylight = torch.rand(b, device=device) < float(opts["DAYLIGHT_SHARE"])
    warm = uniform((1e6 / split, 1e6 / lo), b, device)
    cool = uniform((1e6 / hi, 1e6 / split), b, device)
    kelvin = 1e6 / torch.where(daylight, cool, warm)
    color = blackbody_rgb(kelvin) * hsv_tint(b, float(opts["TINT"]), device)
    colored = torch.rand(b, device=device) < float(opts["COLORED_LIGHT_PROB"])
    if bool(colored.any()):
        lo, hi = opts["COLORED_SATURATION"]
        strong = hsv_tint(b, float(hi), device)  # saturation drawn in [0, hi]
        color = torch.where(colored[:, None], color * strong, color)
    return color / color.amax(1, keepdim=True).clamp_min(1e-6)


def wide_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Gaussian blur; large sigmas run on a downsampled copy (halos are smooth)."""
    if sigma <= 0:
        return x
    down = 1
    while sigma / down > 4 and min(x.shape[-2:]) // (down * 2) >= 16:
        down *= 2
    y = F.avg_pool2d(x, down) if down > 1 else x
    y = _blur(y, sigma / down)
    return F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False) if down > 1 else y


def veiling_glare(x: torch.Tensor, sigma: torch.Tensor, strength: torch.Tensor, levels) -> torch.Tensor:
    """Per-sample lens halo: (1-s) x + s * blur(x, sigma_b), sigma interpolated between fixed levels."""
    blurred = [wide_blur(x, lv) for lv in levels]
    logs = torch.tensor([math.log(lv) for lv in levels], device=x.device)
    pos = ((sigma.log() - logs[0]) / (logs[1:] - logs[:-1]).mean()).clamp(0, len(levels) - 1)
    lo = pos.floor().long().clamp(max=len(levels) - 2)
    frac = (pos - lo.float()).view(-1, 1, 1, 1)
    stack = torch.stack(blurred, 0)  # [L,B,C,H,W]
    bi = torch.arange(x.shape[0], device=x.device)
    halo = (1 - frac) * stack[lo, bi] + frac * stack[lo + 1, bi]
    s = strength.view(-1, 1, 1, 1)
    return (1 - s) * x + s * halo


def bump_normals(normals: torch.Tensor, rgb: torch.Tensor, amount: torch.Tensor, scale_px: float) -> torch.Tensor:
    """Tilt normals by image detail (a height field from band-passed luminance).

    Real highlights on wood grain, leather, tile or brushed paint break up
    along the surface texture; amount [B,1,H,W] is 0 where nothing is bumped.
    """
    g = grey(rgb)

    def grad(x):
        gx = F.pad(x[..., :, 2:] - x[..., :, :-2], (1, 1, 0, 0), mode="replicate") * 0.5
        gy = F.pad(x[..., 2:, :] - x[..., :-2, :], (0, 0, 1, 1), mode="replicate") * 0.5
        return gx * scale_px, gy * scale_px  # per 448-px pixel: resolution-independent

    height = _blur(g, 0.8 * scale_px) - _blur(g, 4.0 * scale_px)
    gx, gy = grad(height)
    # Relief is low-contrast texture. A strong colour edge (an object or paint
    # boundary) is not a ridge: compress large gradients and fade the bump out
    # where the coarse image has a strong edge, or it draws bright contour lines.
    mag = (gx.square() + gy.square()).sqrt()
    squash = 1 / (1 + mag / 0.02)
    cx, cy = grad(_blur(g, 2.0 * scale_px))
    boundary = torch.exp(-(cx.square() + cy.square()) / 0.03**2)
    k = 3.0 * squash * boundary
    tilt = torch.cat((gx, gy, torch.zeros_like(gx)), 1) * (k * amount)
    tilt = tilt - (tilt * normals).sum(1, keepdim=True) * normals  # stay in the tangent plane
    return F.normalize(normals - tilt, dim=1, eps=1e-6)


def material_options(overrides: Optional[dict] = None) -> dict:
    opts = dict(DEFAULT_MATERIAL_OPTIONS)
    for k, v in (overrides or {}).items():
        opts[str(k).upper()] = v
    return opts


def _gaussian_kernel(sigma: float, device, dtype):
    radius = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum(), radius


def _blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    k, r = _gaussian_kernel(sigma, x.device, x.dtype)
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1).expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1).expand(c, 1, -1, 1), groups=c)  # fmt: skip


def box(x: torch.Tensor, r: int) -> torch.Tensor:
    return F.avg_pool2d(F.pad(x, (r, r, r, r), mode="replicate"), 2 * r + 1, stride=1)


def guided_filter(
    guide: torch.Tensor, src: torch.Tensor, r: int, eps: float, subsample: int = 1
) -> torch.Tensor:
    """Grey-guide guided filter (He et al. 2010): src edges follow the image's edges.

    subsample > 1 is the fast guided filter (He & Sun 2015): the linear
    coefficients are smooth, so they are fitted at low resolution and applied
    to the full-resolution guide.
    """
    if r <= 0:
        return src
    full = guide.float()
    if subsample > 1:
        i, p = F.avg_pool2d(full, subsample), F.avg_pool2d(src, subsample)
        r = max(1, round(r / subsample))
    else:
        i, p = full, src
    mean_i, mean_p = box(i, r), box(p, r)
    cov = box(i * p, r) - mean_i * mean_p
    var = box(i * i, r) - mean_i * mean_i
    a = cov / (var + eps)
    a, bias = box(a, r), box(mean_p - a * mean_i, r)
    if subsample > 1:
        a = F.interpolate(a, size=full.shape[-2:], mode="bilinear", align_corners=False)
        bias = F.interpolate(bias, size=full.shape[-2:], mode="bilinear", align_corners=False)
    return a * full + bias


def opening(x: torch.Tensor, r: int) -> torch.Tensor:
    """Grey-scale morphological opening (min then max filter)."""
    if r <= 0:
        return x
    k = 2 * r + 1
    eroded = -F.max_pool2d(F.pad(-x, (r, r, r, r), mode="replicate"), k, stride=1)
    return F.max_pool2d(F.pad(eroded, (r, r, r, r), mode="replicate"), k, stride=1)


def grey(rgb: torch.Tensor) -> torch.Tensor:
    return (rgb.float() * rgb.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)


def refine_gloss_mask(
    spec_weight: torch.Tensor,
    rgb: torch.Tensor,
    opening_px: int,
    radius: int,
    eps: float,
    subsample: int = 1,
) -> torch.Tensor:
    """Drop thin segmentation-boundary slivers, then snap borders to image edges."""
    w = opening(spec_weight, opening_px)
    return guided_filter(grey(rgb), w, radius, eps, subsample).clamp(0, 1)


def occlusion_edges(
    depth: torch.Tensor, valid: torch.Tensor, threshold: float, dilation: int
) -> torch.Tensor:
    """[B,1,H,W] bool: depth discontinuities (relative jump per pixel, 448-px units)."""
    h = depth.shape[-2]
    d = torch.where(valid, depth, torch.zeros_like(depth)).clamp_min(1e-6).log()
    gx = (d[..., :, 1:] - d[..., :, :-1]).abs()
    gy = (d[..., 1:, :] - d[..., :-1, :]).abs()
    gx = F.pad(gx, (0, 1, 0, 0))
    gy = F.pad(gy, (0, 0, 0, 1))
    edge = (torch.maximum(gx, gy) * (h / 448.0)) > threshold
    edge = edge | ~valid
    if dilation > 0:
        k = 2 * dilation + 1
        edge = F.max_pool2d(edge.float(), k, stride=1, padding=dilation) > 0
    return edge


def normal_creases(normals: torch.Tensor, threshold: float, dilation: int) -> torch.Tensor:
    """[B,1,H,W] bool where normals spread over a 3x3 window (folds, silhouettes)."""
    n = torch.nan_to_num(normals.float())
    mean_n = F.avg_pool2d(F.pad(n, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    crease = (1 - mean_n.square().sum(1, keepdim=True)) > threshold
    if dilation > 0:
        crease = F.max_pool2d(crease.float(), 2 * dilation + 1, stride=1, padding=dilation) > 0
    return crease


def smooth_normals(
    normals: torch.Tensor, edge: torch.Tensor, sigma: float
) -> torch.Tensor:
    """Normalized convolution: average normals inside surfaces, never across edges."""
    if sigma <= 0:
        return normals
    w = (~edge).float()
    n = torch.nan_to_num(normals.float())
    num = _blur(n * w, sigma)
    den = _blur(w, sigma)
    smoothed = num / den.clamp_min(1e-4)
    out = torch.where(den > 1e-3, smoothed, n)
    return F.normalize(out, dim=1, eps=1e-6)


def pane_normals(
    normals: torch.Tensor,
    mask: torch.Tensor,
    down: Optional[int] = None,
    points: Optional[torch.Tensor] = None,
    rays: Optional[torch.Tensor] = None,
    weight: Optional[torch.Tensor] = None,
):
    """Mean normal and normal coherence (|mean of unit normals|) of each connected pane.

    Returns (pane_normal [B,3,H,W], coherence [B,1,H,W]); outside panes the
    input normal and coherence 1 are returned. With points [B,3,H,W] it also
    returns the points moved onto each pane's plane (through the pane's mean
    point, along the pixel's camera ray; rays [B,3,H,W] with z = 1). A real window, mirror or tank
    wall has incoherent normals (the depth model sees what is behind or in the
    reflection); a wall mislabelled as mirror has coherent ones.
    """
    b, _, h, w = normals.shape
    down = down or max(1, min(h, w) // 112)  # components on a ~112 px grid
    # Regions come from mask; statistics only from pixels with weight (valid depth).
    m = mask.float()
    wm = m if weight is None else m * weight.float()
    n = torch.nan_to_num(normals.float())
    if down > 1:
        small = F.max_pool2d(m, down) > 0.5
        # Region sums are linear: accumulate per grid cell first. Scattering
        # every full-resolution pixel into a few bins serializes on atomics.
        cell_n, cell_count = F.avg_pool2d(n * wm, down), F.avg_pool2d(wm, down)
    else:
        small, cell_n, cell_count = mask, n * wm, wm
    lab_small = _components(small)  # [B,1,sh,sw]
    sh, sw = lab_small.shape[-2:]
    size = sh * sw + 1
    flat = lab_small.flatten(1)  # [B,sh*sw]
    idx = flat.unsqueeze(1).expand(-1, 3, -1)
    sums = torch.zeros(b, 3, size, device=n.device).scatter_add_(2, idx, cell_n.flatten(2))
    count = torch.zeros(b, size, device=n.device).scatter_add_(1, flat, cell_count.flatten(1))
    coherence = sums.norm(dim=1) / count.clamp_min(1e-6)  # |mean unit normal| per pane
    mean = F.normalize(sums, dim=1, eps=1e-6)
    lab = F.interpolate(lab_small.float(), size=(h, w), mode="nearest").long() * mask.long()
    full = lab.flatten(1)
    pane = mean.gather(2, full.unsqueeze(1).expand(-1, 3, -1)).view(b, 3, h, w)
    coh = coherence.gather(1, full).view(b, 1, h, w)
    inside = lab > 0
    pane = torch.where(inside, pane, n)
    coh = torch.where(inside, coh, torch.ones_like(coh))
    if points is None:
        return pane, coh
    p = torch.nan_to_num(points.float())
    cell_p = F.avg_pool2d(p * wm, down) if down > 1 else p * wm
    psum = torch.zeros(b, 3, size, device=n.device).scatter_add_(2, idx, cell_p.flatten(2))
    p0 = (psum / count.clamp_min(1e-6).unsqueeze(1)).gather(2, full.unsqueeze(1).expand(-1, 3, -1)).view(b, 3, h, w)
    # Camera rays with z = 1. From the intrinsics when given: the depth model
    # may have no valid depth inside a pane at all.
    ray = rays if rays is not None else p / p[:, 2:3].clamp_min(1e-6)
    denom = (pane * ray).sum(1, keepdim=True)
    denom = torch.where(denom.abs() < 1e-3, torch.full_like(denom, -1e-3), denom)
    t = ((pane * p0).sum(1, keepdim=True) / denom).clamp_min(1e-4)
    on_plane = torch.where(inside, ray * t, p)
    return pane, coh, on_plane


def core_area_gain(radiance: torch.Tensor, max_area: torch.Tensor, level: float = 1.0) -> torch.Tensor:
    """Gain [B] keeping the fraction of pixels with added luminance > level below max_area [B]."""
    lum = (radiance * radiance.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    lum = F.avg_pool2d(lum, 2).flatten(1)  # area statistic on a 4x smaller set
    k = (max_area * lum.shape[1]).round().long().clamp(1, lum.shape[1])  # rank from the top
    top = lum.topk(int(k.max()), dim=1).values  # one batched partial sort
    q = top.gather(1, (k - 1)[:, None])[:, 0]
    return level / q.clamp_min(1e-8)


def sample_targets(
    score: torch.Tensor, generator: Optional[torch.Generator] = None
) -> torch.Tensor:
    """score [B,1,h,w] >= 0 -> flat pixel index [B] drawn proportionally."""
    b = score.shape[0]
    # A NaN/inf in one sample's gloss maps must not abort training.
    flat = torch.nan_to_num(score.flatten(1).float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0)
    flat = flat + (flat.sum(1, keepdim=True) <= 0).float()  # uniform if empty
    return torch.multinomial(flat, 1, generator=generator).squeeze(1)


def place_mirror_lights(
    points_n: torch.Tensor,
    normals: torch.Tensor,
    score: torch.Tensor,
    distance: torch.Tensor,
    jitter_deg: float,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Light positions (scene-normalized camera space) mirroring the view ray at a sampled glossy pixel.

    Returns (light_pos [B,3], target_index [B]).
    """
    b, _, h, w = points_n.shape
    # Sample at quarter resolution for speed, then pick the matching full-res pixel.
    s = 4 if min(h, w) >= 128 else 1
    coarse = F.avg_pool2d(score, s) if s > 1 else score
    idx = sample_targets(coarse, generator)
    cw = coarse.shape[-1]
    y = (idx // cw) * s + torch.randint(0, s, (b,), device=idx.device, generator=generator)
    x = (idx % cw) * s + torch.randint(0, s, (b,), device=idx.device, generator=generator)
    y, x = y.clamp(max=h - 1), x.clamp(max=w - 1)
    full_idx = y * w + x
    bi = torch.arange(b, device=points_n.device)
    p = points_n[bi, :, y, x]  # [B,3]
    n = normals[bi, :, y, x]
    v = F.normalize(-p, dim=1, eps=1e-6)
    r = 2 * (n * v).sum(1, keepdim=True) * n - v  # mirror direction
    if jitter_deg > 0:
        noise = torch.randn(b, 3, device=p.device, generator=generator)
        noise = noise - (noise * r).sum(1, keepdim=True) * r
        angle = torch.rand(b, 1, device=p.device, generator=generator) * math.radians(jitter_deg)
        r = F.normalize(r + F.normalize(noise, dim=1, eps=1e-6) * angle.tan(), dim=1)
    # Keep the light in front of the surface.
    r = torch.where((r * n).sum(1, keepdim=True) < 0.05, F.normalize(r + n, dim=1), r)
    return p + r * distance.view(b, 1), full_idx


def log_uniform(rng: Sequence[float], b: int, device, generator=None) -> torch.Tensor:
    lo, hi = (float(rng), float(rng)) if not isinstance(rng, (list, tuple)) else map(float, rng)
    if hi <= 0:  # explicitly disabled (e.g. BLOOM_STRENGTH: 0)
        return torch.zeros(b, device=device)
    u = torch.rand(b, device=device, generator=generator)
    return torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))


def uniform(rng, b: int, device, generator=None) -> torch.Tensor:
    lo, hi = (float(rng), float(rng)) if not isinstance(rng, (list, tuple)) else map(float, rng)
    return lo + (hi - lo) * torch.rand(b, device=device, generator=generator)


def peak_radiance(radiance: torch.Tensor, box_px: int = 5) -> torch.Tensor:
    """Robust per-image peak of added luminance: max of a box mean (5 px at 448)."""
    lum = (radiance * radiance.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    k = max(1, box_px) | 1
    return F.avg_pool2d(lum, k, stride=1, padding=k // 2).flatten(1).amax(1)


def metal_tint(rgb: torch.Tensor, metallic: torch.Tensor) -> torch.Tensor:
    """Specular colour: white for dielectrics, the surface's own chroma for metals."""
    lin = srgb_to_linear(rgb.float())
    chroma = lin / lin.amax(1, keepdim=True).clamp_min(1e-3)
    chroma = 0.25 + 0.75 * chroma  # observed metal colour is darker/greyer than its F0
    return 1 + metallic * (chroma - 1)


def glossy_score(
    spec_weight: torch.Tensor,
    roughness: torch.Tensor,
    edge: torch.Tensor,
    cos_view: torch.Tensor,
    min_cos: float,
) -> torch.Tensor:
    """Where to aim lights: glossy, smooth, front-facing, away from edges."""
    return (
        spec_weight
        * (~edge).float()
        * (cos_view > min_cos).float()
        * (1.0 / roughness.clamp_min(0.05))
    )


def material_summary(maps: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v for k, v in maps.items() if k in ("spec_weight", "roughness", "f0", "metallic", "material")}
