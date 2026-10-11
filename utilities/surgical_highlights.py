"""Endoscopic (surgical) domain for the material-aware highlight renderer.

Rows flagged surgical (datasets with SURGICAL: True in dataset/wrappers.py)
go through the same GGX pipeline as everyday photos
(HighlightRender._forward_ggx_material) with the scene model swapped:

- Light: one small spherical source at the scope tip, a few millimetres
  from the lens (laparoscope fibre ring, colonoscope light guides), white
  balanced. No aiming: highlights land wherever wet tissue faces the scope,
  and the kernel's inverse-square falloff makes near tissue brightest.
- Materials: everything inside the field of view is wet tissue: a thin
  water/mucus film (n ~ 1.33-1.4, F0 0.02-0.035) that is glossy whatever
  the tissue underneath. DMS46 (trained on everyday scenes) calls tissue
  food/skin/paint, so its classes are not used for tissue; only a confident,
  low-saturation "metal" response marks instrument steel, and a confident
  fabric/paper response marks gauze (matte).
- Shape: monocular depth (MoGe) gets the instruments and the layering of
  organs right but sees tissue as smooth blobs, and its fine-scale normals
  are noise, so its highlights land at random. With the light at the lens,
  the image's own shading says how much the tissue faces the scope
  (Lambertian with a co-located source: shading ~ cos(theta) / r^2), the
  classic endoscopic shape-from-shading cue. Tissue normals come from the
  red channel (haemoglobin hides the vessels there, so it is closest to
  pure shading): the slant from shading relative to the brightest nearby
  tissue, the tilt direction down the shading gradient. Highlights then sit
  on the bulges that face the scope (fat lobules, organ domes, fold crests),
  as in real frames. Fine texture can add glints on top (liver capsule,
  mucosa).
- Per image, part of the tissue is drier (smooth, low-frequency patches
  carry no highlight).
- Camera: the highlight takes the frame's own clipped-highlight colour when
  it has one (each scope's white balance and sensor tint), and is blurred
  like the rest of the image (optics, demosaicing, upscaling).
- The black border of the scope image, and flat overlays (text, the
  scope-position box of colonoscopy videos), never carry a highlight; nor
  does dark tissue (far away or shadowed from the scope, e.g. the lumen).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

from utilities.material_prior import _components, class_probability

# Overrides of utilities.material_highlights.DEFAULT_MATERIAL_OPTIONS for
# surgical rows. Config: PBR_SURGICAL (and VAL_PBR_SURGICAL for frozen eval).
SURGICAL_DEFAULT_OPTIONS = dict(
    DOMAIN="surgical",
    NUM_LIGHTS=1,  # one source at the scope tip
    # Source offset from the lens as a fraction of the mean scene depth
    # (laparoscope ring ~3-5 mm at 30-150 mm; colonoscope guides ~4 mm at 10-50 mm).
    LIGHT_OFFSET=(0.0, 0.15),
    LIGHT_ANGULAR_RADIUS=(0.01, 0.06),  # fibre exit seen from the tissue (rad, at mean depth)
    # Highlights on wet tissue are mostly clipped; a third stay faint (drier film, glancing light).
    EXPOSURE=(2.0, 30.0),
    MAX_VISIBLE_AREA=(0.005, 0.08),
    EXPOSURE_REF_ALPHA=0.05,
    DIMMING_POWER=(0.4, 1.0),
    TISSUE_ROUGHNESS=(0.04, 0.15),  # wet film: per image, log-uniform
    TISSUE_F0=(0.02, 0.035),
    METAL_ROUGHNESS=(0.10, 0.35),
    METAL_F0=(0.55, 0.85),  # stainless steel: near-neutral
    METAL_THRESHOLD=(0.3, 0.7),  # smoothstep on P(metal)
    METAL_MAX_SATURATION=(0.25, 0.5),  # steel is grey: full at <= 0.25, none at >= 0.5
    MATTE_THRESHOLD=(0.6, 0.9),  # smoothstep on P(fabric + paper + cardboard): gauze
    ROUGHNESS_SCALE=(1.0, 1.0),  # TISSUE_ROUGHNESS already varies per image
    ROUGHNESS_VARIATION=0.25,
    WET_COVERAGE=(0.55, 1.0),  # fraction of the tissue covered by a glossy film
    # Tissue shape from shading (shading_normals), per image:
    SHADE_SIGMA=(1.0, 2.5),  # smoothing of the shading, px at 448: finer .. broader bulges
    SHADE_REF_SIGMA=(25.0, 60.0),  # neighbourhood of the facing reference, px at 448
    SHADE_GAIN=(1.0, 3.0),  # cos(slant) = (shading / reference)^gain: steeper .. flatter tissue
    RIDGE_LENGTH=(1.5, 5.0),  # shading smoothed along its iso-lines (px at 448): ridge crests stay uniform
    GEOMETRY_BLEND=(0.0, 0.3),  # share of the (smoothed) MoGe normal kept on tissue
    GEOMETRY_SMOOTHING=6.0,  # px at 448: MoGe's fine-scale normals are noise on tissue
    GLINT_PROB=0.4,  # fine texture adds glints (liver capsule, mucosa) ...
    GLINT_SLOPE=(0.03, 0.12),  # ... tilting normals by this much (median texture slope)
    FOV_EDGE_FADE=12.0,  # px at 448: vignetting at the scope border reads as a slope
    # Instruments keep MoGe normals plus image-detail bump.
    BUMP_PROB=0.8,
    BUMP_STRENGTH=(0.1, 1.0),
    TISSUE_BUMP=0.0,
    METAL_BUMP=0.2,
    # Camera: highlight colour from the frame's own clipped highlights (when it
    # has at least CAMERA_COLOR_MIN_AREA of them), blur like the image.
    CAMERA_COLOR_PROB=0.8,
    CAMERA_COLOR_MIN_AREA=0.0005,
    OPTICS_BLUR=(0.3, 1.2),  # px at 448
    # White-balanced xenon / LED source: near neutral, small residual tint.
    COLOR_TEMPERATURE=(5500.0, 7500.0),
    DAYLIGHT_SHARE=1.0,
    DAYLIGHT_SPLIT=5500.0,
    TINT=0.02,
    COLORED_LIGHT_PROB=0.0,
    TUBE_PROB=0.0,
    GRAZING_PROB=0.0,
    BLOOM_SIGMA=(1.0, 6.0),
    BLOOM_STRENGTH=(0.003, 0.06),
    # Lit by the scope: with the light at the lens, a highlight is as bright as
    # the irradiance there, and dark tissue is far away or shadowed (a lumen,
    # the pylorus). Irradiance proxy: blurred luminance relative to the frame's
    # well-lit tissue (90th percentile in view; MoGe depth into a lumen is
    # unreliable, auto-exposure makes absolute levels meaningless). Weight =
    # ratio^LIT_POWER, cut to zero below LIT_LEVEL.
    LIT_LEVEL=(0.15, 0.3),
    LIT_POWER=1.0,  # highlight radiance is linear in irradiance
    FOV_DARK_LEVEL=0.06,  # luminance of the scope's black border
    FOV_FLAT_STD=0.004,  # local std of flat overlays (text boxes)
    MIN_GLOSSY_FRACTION=0.002,
    # Tissue model: "shading" (shape from shading, above) or "coat" (after
    # SurgAware's path-traced scenes: smoothed MoGe geometry, micro-relief bump
    # from the frame's own fine texture, a wet clear coat over a rough base
    # lobe, brightness from the frame's irradiance instead of a peak exposure).
    TISSUE_MODEL="shading",
    COAT_WEIGHT=(0.4, 0.6),  # clear-coat weight (SurgAware fit to CholecSeg8k highlight stats)
    COAT_ROUGHNESS=(0.1, 0.16),  # kept >= 0.1: a sharper coat sparkles as grey grain
    COAT_F0=0.04,
    WETNESS_CONTRAST=(0.3, 0.6),  # coat weight x (1 +- contrast), smooth field
    WETNESS_CELL=40.0,  # px at 448 (film thickness varies over ~1 cm)
    BASE_ROUGHNESS=(0.4, 0.55),  # tissue's own dielectric lobe: a broad faint sheen
    BASE_F0=0.016,
    RELIEF_SIGMA=1.6,  # px at 448: high-pass of the log luminance that reads as relief
    RELIEF_AMPLITUDE=(0.2, 0.6),  # height of the brightest relief, px at 448
    COAT_GEOMETRY_SMOOTHING=4.0,  # px at 448: MoGe normals smoothed before the bump
    IRRADIANCE_SIGMA=20.0,  # px at 448: neighbourhood of the irradiance reference
    REFERENCE_ALBEDO=(0.45, 0.8),  # albedo of the brightest nearby tissue
    COAT_EXPOSURE=(0.8, 2.5),  # exposure jitter (scope gain, film thickness)
)


def surgical_options(material_options: Optional[dict] = None, overrides: Optional[dict] = None) -> dict:
    """Defaults <- surgical defaults <- PBR_SURGICAL. Only MODEL is shared with PBR_MATERIALS."""
    from utilities.material_highlights import DEFAULT_MATERIAL_OPTIONS

    opts = dict(DEFAULT_MATERIAL_OPTIONS)
    opts.update(SURGICAL_DEFAULT_OPTIONS)
    if material_options:
        for k, v in material_options.items():
            if str(k).upper() == "MODEL":
                opts["MODEL"] = v
    for k, v in (overrides or {}).items():
        opts[str(k).upper()] = v
    return opts


def _smooth(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    t = ((x - lo) / max(hi - lo, 1e-6)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def _box(x: torch.Tensor, r: int) -> torch.Tensor:
    return F.avg_pool2d(F.pad(x, (r, r, r, r), mode="replicate"), 2 * r + 1, stride=1)


def endoscope_fov(rgb: torch.Tensor, dark_level: float = 0.06, flat_std: float = 0.004) -> torch.Tensor:
    """[B,1,H,W] float, 1 inside the scope's field of view.

    Outside = dark or perfectly flat regions (black border, text boxes,
    scope-position overlays) connected to the image border. Dark tissue in
    the middle of the view (the colon lumen) stays inside.
    """
    b, _, h, w = rgb.shape
    lum = (rgb * torch.tensor([0.2126, 0.7152, 0.0722], device=rgb.device).view(1, 3, 1, 1)).sum(1, keepdim=True)
    r = max(1, round(min(h, w) / 150))
    mean = _box(rgb, r)
    std = (_box(rgb.square(), r) - mean.square()).clamp_min(0).sqrt().amax(1, keepdim=True)
    dark = lum < dark_level  # raw: a box filter would smear bright text into the border
    flat = (std < flat_std) & (rgb.amax(1, keepdim=True) < 0.95)  # clipped tissue is flat too
    cand = (dark | flat).float()
    # Close gaps up to ~8 px at 448 (text strokes on the black border) before labelling.
    kc = 2 * max(2, round(min(h, w) / 112)) + 1
    cand = -F.max_pool2d(-F.max_pool2d(cand, kc, 1, kc // 2), kc, 1, kc // 2)
    k = 2 * r + 1
    labels = _components(cand > 0.5)
    border = torch.zeros_like(labels, dtype=torch.bool)
    border[..., 0, :] = border[..., -1, :] = True
    border[..., :, 0] = border[..., :, -1] = True
    outside = torch.zeros_like(cand, dtype=torch.bool)
    for i in range(b):
        ids = labels[i][border[i] & (labels[i] > 0)].unique()
        if ids.numel():
            outside[i] = torch.isin(labels[i], ids)
    # Opening by r removes speckle, then a small dilation clears the bright
    # rim (vignetting ring, JPEG ringing) where the border meets tissue.
    outside = F.max_pool2d(outside.float(), k, 1, k // 2) > 0
    return (~outside).float()


def surgical_material_maps(
    probs: torch.Tensor, rgb: torch.Tensor, opts: dict, generator: Optional[torch.Generator] = None
) -> Dict[str, torch.Tensor]:
    """Same keys as material_prior.sample_material_maps, for an endoscopic image.

    Args:
        probs: [B,46,h,w] DMS46 probabilities (segmenter resolution).
        rgb: [B,3,H,W] image; resized to (h, w) here.
    """
    b, _, h, w = probs.shape
    device = probs.device
    small = F.interpolate(rgb, size=(h, w), mode="area")

    def rand(*shape):
        return torch.rand(*shape, device=device, generator=generator)

    def per_image(rng, log=False):
        lo, hi = (float(v) for v in (rng if isinstance(rng, (list, tuple)) else (rng, rng)))
        u = rand(b).view(b, 1, 1, 1)
        if log and lo > 0:
            return torch.exp(torch.log(torch.tensor(lo)) + u * (torch.log(torch.tensor(hi / lo))))
        return lo + (hi - lo) * u

    def lowfreq(cell):
        return F.interpolate(
            rand(b, 1, max(2, h // cell), max(2, w // cell)), size=(h, w), mode="bicubic", align_corners=False
        ).clamp(0, 1)

    fov = endoscope_fov(small, float(opts["FOV_DARK_LEVEL"]), float(opts["FOV_FLAT_STD"]))
    mx, mn = small.amax(1, keepdim=True), small.amin(1, keepdim=True)
    sat = (mx - mn) / mx.clamp_min(1e-3)
    s_lo, s_hi = (float(v) for v in opts["METAL_MAX_SATURATION"])
    metal = _smooth(class_probability(probs, ["metal"]), *opts["METAL_THRESHOLD"]) * (1 - _smooth(sat, s_lo, s_hi))
    matte = _smooth(class_probability(probs, ["fabric", "paper", "cardboard"]), *opts["MATTE_THRESHOLD"]) * (1 - metal)
    # Glossy film over part of the tissue: a smooth random field thresholded
    # at the per-image coverage (soft edge, so dry patches fade out).
    coverage = per_image(opts["WET_COVERAGE"])
    wet = _smooth(lowfreq(24) - (1 - coverage), -0.08, 0.08)
    lum = (small * torch.tensor([0.2126, 0.7152, 0.0722], device=device).view(1, 3, 1, 1)).sum(1, keepdim=True)
    r_lit = max(1, round(min(h, w) / 64))
    lum = _box(lum, r_lit)
    inview = torch.where(fov > 0.5, lum, torch.full_like(lum, float("nan"))).flatten(1)
    ref = torch.nanquantile(inview, 0.9, dim=1).nan_to_num(1.0).clamp_min(0.02).view(b, 1, 1, 1)
    ratio = (lum / ref).clamp(0, 1)
    lit = _smooth(ratio, *opts["LIT_LEVEL"]) * ratio.pow(float(opts["LIT_POWER"]))
    # The irradiance weight is returned separately: exposure is calibrated
    # without it (a light normalized to its peak would undo any global weight)
    # and it is applied in the final render only.
    spec_weight = fov * (1 - matte) * torch.maximum(wet, metal)

    variation = float(opts["ROUGHNESS_VARIATION"])
    r_tissue = per_image(opts["TISSUE_ROUGHNESS"], log=True) * (1 + variation * (2 * lowfreq(16) - 1))
    r_metal = per_image(opts["METAL_ROUGHNESS"])
    f0_tissue = per_image(opts["TISSUE_F0"])
    f0_metal = per_image(opts["METAL_F0"])
    bump = float(opts["TISSUE_BUMP"]) * (1 - metal) + float(opts["METAL_BUMP"]) * metal
    return dict(
        spec_weight=spec_weight,
        roughness=(r_tissue + metal * (r_metal - r_tissue)).clamp(0.02, 1),
        f0=(f0_tissue + metal * (f0_metal - f0_tissue)).clamp(0.02, 0.95),
        metallic=metal,
        bump=bump,
        material=probs.argmax(1, keepdim=True),
        fov=fov,
        lit=lit,
    )


def tilt_normals(normals: torch.Tensor, slope: torch.Tensor, amount) -> torch.Tensor:
    """Tilt normals by an image-space slope field [B,2,H,W] (x, y), scaled by amount."""
    tilt = torch.cat((slope, torch.zeros_like(slope[:, :1])), 1) * amount
    tilt = tilt - (tilt * normals).sum(1, keepdim=True) * normals  # stay in the tangent plane
    return F.normalize(normals - tilt, dim=1, eps=1e-6)


def _grad(x: torch.Tensor) -> torch.Tensor:
    gx = F.pad(x[..., :, 2:] - x[..., :, :-2], (1, 1, 0, 0), mode="replicate") * 0.5
    gy = F.pad(x[..., 2:, :] - x[..., :-2, :], (0, 0, 1, 1), mode="replicate") * 0.5
    return torch.cat((gx, gy), 1)


def _fill(x: torch.Tensor, valid: torch.Tensor, sigma: float) -> torch.Tensor:
    """Replace invalid pixels by a normalized blur of the valid ones."""
    from utilities.material_highlights import wide_blur

    filled = wide_blur(x * valid, sigma) / wide_blur(valid, sigma).clamp_min(1e-4)
    return torch.where(valid > 0.5, x, filled)


def _clipped(rgb: torch.Tensor, level: float = 0.8) -> torch.Tensor:
    """[B,1,H,W] bool: the frame's own (near-)clipped highlights."""
    return rgb.amin(1, keepdim=True) > level


REF_POWER = 12.0  # power mean ~ local maximum
REF_MARGIN = 0.02  # reference this far above the local peak
CHROMA_EDGE = 3.0  # chromaticity edges this many times the median are albedo borders


def smooth_along_isolines(x: torch.Tensor, length: torch.Tensor, scale_px: float, taps: int = 4) -> torch.Tensor:
    """Gaussian smoothing of x [B,1,H,W] along its iso-lines (across the local
    gradient, from the structure tensor), sigma length [B] in 448-px pixels.

    A ridge crest (a fold, a vessel ridge) faces the scope along its whole
    length, but its shading wobbles with albedo and noise: highlights would
    break into dots. Smoothing along the crest keeps it uniform, across it
    keeps it sharp.
    """
    from utilities.material_highlights import _blur

    b, _, h, w = x.shape
    g = _grad(_blur(x, 1.0 * scale_px))
    jxx = _blur(g[:, :1].square(), 3.0 * scale_px)
    jyy = _blur(g[:, 1:].square(), 3.0 * scale_px)
    jxy = _blur(g[:, :1] * g[:, 1:], 3.0 * scale_px)
    theta = 0.5 * torch.atan2(2 * jxy, jxx - jyy) + torch.pi / 2  # iso-line direction
    tx, ty = theta.cos(), theta.sin()
    ys, xs = torch.meshgrid(
        torch.arange(h, device=x.device, dtype=x.dtype), torch.arange(w, device=x.device, dtype=x.dtype), indexing="ij"
    )
    sigma = (length.float() * scale_px).view(b, 1, 1, 1)
    step = sigma / taps * 2  # taps on each side out to 2 sigma
    acc, norm = torch.zeros_like(x), torch.zeros_like(x)
    for k in range(-taps, taps + 1):
        wk = float(torch.exp(torch.tensor(-0.5 * (2.0 * k / taps) ** 2)))
        u = xs + k * step * tx
        v = ys + k * step * ty
        grid = torch.cat(((2 * (u + 0.5) / w - 1), (2 * (v + 0.5) / h - 1)), 1).permute(0, 2, 3, 1)
        acc = acc + wk * F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
        norm = norm + wk
    return acc / norm


def shading_normals(
    rgb: torch.Tensor, fov: torch.Tensor, view: torch.Tensor, shade_sigma, ref_sigma, gain, scale_px: float,
    ridge_length=None,
):
    """Tissue normals [B,3,H,W] from shading under a light at the lens, and
    their confidence [B,1,H,W].

    Lambertian tissue lit from the camera: shading = albedo * cos(slant) / r^2.
    Relative to the brightest tissue nearby (a patch facing the scope at a
    similar distance and albedo), cos(slant) = (shading / reference)^gain;
    the surface tilts away down the shading gradient. The red channel is the
    shading proxy (vessels absorb green / blue, barely red; where red clips,
    green scaled by the local red / green ratio stands in). The frame's own
    highlights and everything outside the field of view are filled from
    their surroundings first, or their rims would read as steep slopes.

    Where red clips and green is bright too (pale, overexposed mucosa) the
    shading is flat and carries no shape: confidence drops there, or the
    highlight would fill the saturated region as a white stencil. A change
    of chromaticity is a change of albedo, not of shape (Retinex): along
    strong chromaticity edges (pale next to pink mucosa, fat next to liver)
    confidence drops too, or the edge is traced by a thin highlight line.

    view: [B,3,H,W] unit vectors surface -> camera. shade_sigma, ref_sigma,
    gain, ridge_length: [B] per image (sigmas in 448-px pixels); ridge_length
    smooths the shading along its iso-lines (smooth_along_isolines).
    """
    from utilities.material_highlights import _blur, wide_blur
    from utilities.specular_rendering import srgb_to_linear

    b, _, h, w = rgb.shape
    lin = srgb_to_linear(rgb.float())
    red, green = lin[:, :1], lin[:, 1:2]
    # Pale tissue clips red first: there red is a flat plateau (it would face
    # the scope everywhere). Use green, scaled by the local red / green ratio.
    red_ok = 1 - _smooth(rgb[:, :1].float(), 0.85, 0.95)
    ratio = _fill(red / green.clamp_min(1e-3), (red_ok > 0.99).float() * fov, 8.0 * scale_px)
    red = red_ok * red + (1 - red_ok) * green * ratio
    pale = _smooth(_blur(rgb[:, 1:2].float(), 2.0 * scale_px), 0.66, 0.84)
    own = F.max_pool2d(_clipped(rgb).float(), 7, 1, 3)
    # The field of view comes from a coarser grid: keep a few pixels off its border.
    e = 2 * max(1, int(round(3 * scale_px))) + 1
    inner = 1 - F.max_pool2d(1 - fov, e, 1, e // 2)
    red = _fill(red, inner * (1 - own), 8.0 * scale_px)
    red = _fill(red, inner, 16.0 * scale_px)
    chroma = rgb.float() / rgb.float().sum(1, keepdim=True).clamp_min(1e-3)
    chroma_edge = _grad(_blur(chroma, 1.5 * scale_px)).square().sum(1, keepdim=True).sqrt() * scale_px
    ref_edge = torch.where(inner > 0.5, chroma_edge, torch.full_like(chroma_edge, float("nan"))).flatten(1)
    ref_edge = torch.nanquantile(ref_edge, 0.5, dim=1).nan_to_num(1.0).clamp_min(1e-4).view(-1, 1, 1, 1)
    albedo_ok = 1 / (1 + (_blur(chroma_edge, 2.0 * scale_px) / (CHROMA_EDGE * ref_edge)).square())
    confidence = (1 - (1 - _blur(red_ok, 2.0 * scale_px)) * pale) * albedo_ok
    if ridge_length is not None:
        red = smooth_along_isolines(red, ridge_length, scale_px)
    out = []
    for i in range(b):  # per-image sigmas
        x = red[i : i + 1]
        shade = _blur(x, float(shade_sigma[i]) * scale_px)
        # Reference on a 4x coarser grid: a soft local maximum (power mean;
        # isotropic, unlike a max filter's square plateaus), a little above
        # the peak so only true shading maxima face the scope.
        down = 4
        r = max(1.0, float(ref_sigma[i]) * scale_px / down)
        coarse = F.avg_pool2d(_blur(x, 2.0 * scale_px), down, ceil_mode=True)
        top = coarse.amax().clamp_min(1e-6)
        ref = wide_blur((coarse / top).pow(REF_POWER), r).clamp_min(1e-30).pow(1 / REF_POWER) * top
        # At least the maximum a few pixels around: next to a brightness step the
        # power mean drops below the bright side, which would then face the
        # scope along the whole step (a thin highlight line).
        ref = torch.maximum(ref, F.max_pool2d(coarse, 3, 1, 1)) * (1 + REF_MARGIN)
        ref = F.interpolate(ref, size=(h, w), mode="bilinear", align_corners=False).clamp_min(1e-4)
        cos = (shade / ref).clamp(0.05, 1).pow(float(gain[i]))
        sin = (1 - cos.square()).clamp_min(0).sqrt()
        g = _grad(shade.clamp_min(1e-4).log())
        d = -g / g.norm(dim=1, keepdim=True).clamp_min(1e-8)
        v = view[i : i + 1]
        t = torch.cat((d, torch.zeros_like(d[:, :1])), 1)
        t = F.normalize(t - (t * v).sum(1, keepdim=True) * v, dim=1, eps=1e-6)
        out.append(F.normalize(cos * v + sin * t, dim=1, eps=1e-6))
    return torch.cat(out), confidence


def texture_slope(rgb: torch.Tensor, fov: torch.Tensor, scale_px: float) -> torch.Tensor:
    """[B,2,H,W] slope of the fine image texture, median magnitude 1 in view.

    Strong edges (vessels, organ borders) are compressed so they do not draw
    highlight contours.
    """
    from utilities.material_highlights import _blur, grey

    g = grey(rgb).clamp_min(1e-3).log()
    height = _blur(g, 0.7 * scale_px) - _blur(g, 2.0 * scale_px)
    slope = _grad(height)
    mag = slope.norm(dim=1, keepdim=True)
    inview = torch.where(fov > 0.5, mag, torch.full_like(mag, float("nan"))).flatten(1)
    med = torch.nanquantile(inview, 0.5, dim=1).nan_to_num(1.0).clamp_min(1e-6).view(-1, 1, 1, 1)
    slope = slope / (1 + (mag / (3 * med)).square()).sqrt()
    return slope / med


def fov_fade(fov: torch.Tensor, width_px: float) -> torch.Tensor:
    """[B,1,H,W] 0 at the field-of-view border, 1 from width_px inside."""
    from utilities.material_highlights import _blur

    return _smooth(_blur(fov, max(width_px / 2, 0.5)), 0.5, 0.98) * fov


def camera_highlight_color(rgb: torch.Tensor, fov: torch.Tensor, fallback: torch.Tensor,
                           prob: float, min_area: float) -> torch.Tensor:
    """[B,3] linear colour (max 1) of the frame's own clipped highlights, else fallback.

    Each scope / processor renders a saturated highlight with its own tint
    (white balance, sensor channel clipping): the frame shows it.
    """
    from utilities.specular_rendering import srgb_to_linear

    own = (_clipped(rgb, 0.9) & (fov > 0.5)).float()
    area = own.mean((1, 2, 3))
    color = (srgb_to_linear(rgb.float()) * own).sum((2, 3)) / own.sum((2, 3)).clamp_min(1)
    color = color / color.amax(1, keepdim=True).clamp_min(1e-6)
    use = (area >= min_area) & (torch.rand(rgb.shape[0], device=rgb.device) < prob)
    return torch.where(use[:, None], color, fallback)


def optics_blur(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Per-image Gaussian blur, sigma [B] in pixels of x."""
    from utilities.material_highlights import _blur

    return torch.cat([_blur(x[i : i + 1], float(s)) if float(s) > 0.05 else x[i : i + 1]
                      for i, s in enumerate(sigma)])


def concentration_power(radiance: torch.Tensor, level: torch.Tensor, max_area: torch.Tensor,
                        visible: float) -> torch.Tensor:
    """Per-image exponent g [B] such that level * u^(1+g), u = radiance / level,
    is above `visible` on at most max_area of the frame (g = 0 if it already is)."""
    from utilities.material_highlights import core_area_gain

    level = level.clamp_min(1e-8)
    # core_area_gain at level 1 returns 1 / (the max_area-quantile of radiance).
    q = (1.0 / core_area_gain(radiance / level.view(-1, 1, 1, 1), max_area, 1.0)).clamp(1e-6, 1 - 1e-6)
    need = torch.log((visible / level).clamp(max=1 - 1e-6)) / torch.log(q)
    return (need - 1).clamp(0, 8)


def concentrate(radiance: torch.Tensor, stokes: torch.Tensor, level: torch.Tensor, power: torch.Tensor):
    """Scale radiance (and its Stokes vector) by u^power, u = luminance / level in [0, 1]."""
    lum = (radiance * radiance.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    u = (lum / level.clamp_min(1e-8).view(-1, 1, 1, 1)).clamp(0, 1)
    f = u.clamp_min(1e-12).pow(power.view(-1, 1, 1, 1))
    return radiance * f, stokes * f


def headlight_positions(b: int, offset_range, device) -> torch.Tensor:
    """[B,3] light positions (mean-depth units) next to the lens, in the image plane."""
    lo, hi = (float(v) for v in offset_range)
    r = lo + (hi - lo) * torch.rand(b, device=device)
    phi = 2 * torch.pi * torch.rand(b, device=device)
    return torch.stack((r * phi.cos(), r * phi.sin(), torch.zeros_like(r)), 1)


def relief_slope(rgb: torch.Tensor, fov: torch.Tensor, sigma_px: float) -> torch.Tensor:
    """[B,2,H,W] gradient of a micro-relief height in [-1, 1] (per pixel).

    SurgAware's albedo_height: the high-pass of the log luminance, fine bright
    texture (fat lobules, vessels' walls, the film) reads as slightly raised.
    Normalised by its 99th percentile in view; the frame's own clipped
    highlights and the scope border carry no relief.
    """
    from utilities.material_highlights import _blur
    from utilities.specular_rendering import srgb_to_linear

    lum = (srgb_to_linear(rgb.float()) * rgb.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    g = (lum + 1e-3).log()
    hp = g - _blur(g, sigma_px)
    keep = (fov > 0.5) & ~_clipped(rgb, 0.9)
    inview = torch.where(keep, hp.abs(), torch.full_like(hp, float("nan"))).flatten(1)
    q = torch.nanquantile(inview[:, :: max(1, inview.shape[1] // 200000)], 0.99, dim=1)
    height = (hp / q.nan_to_num(1.0).clamp_min(1e-6).view(-1, 1, 1, 1)).clamp(-1, 1) * keep
    return _grad(height)


def scope_irradiance(rgb: torch.Tensor, fov: torch.Tensor, sigma_px: float, albedo: torch.Tensor) -> torch.Tensor:
    """[B,1,H,W] irradiance from the scope light, read from the frame.

    With the light at the lens, the brightest nearby tissue (a local power
    mean of the linear luminance) is about albedo * E / pi: E = pi * ref / albedo.
    The frame's own clipped highlights and the scope border are left out.
    """
    from utilities.material_highlights import wide_blur
    from utilities.specular_rendering import srgb_to_linear

    lum = (srgb_to_linear(rgb.float()) * rgb.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    keep = ((fov > 0.5) & ~_clipped(rgb, 0.9)).float()
    p = 4.0
    ref = (wide_blur(lum.pow(p) * keep, sigma_px) / wide_blur(keep, sigma_px).clamp_min(1e-4)).clamp_min(0).pow(1 / p)
    return torch.pi * ref / albedo.view(-1, 1, 1, 1)


def smooth_field(b: int, h: int, w: int, cell: float, device) -> torch.Tensor:
    """[B,1,H,W] smooth random field in [0, 1], features ~cell pixels."""
    return F.interpolate(
        torch.rand(b, 1, max(2, round(h / cell)), max(2, round(w / cell)), device=device),
        size=(h, w), mode="bicubic", align_corners=False,
    ).clamp(0, 1)
