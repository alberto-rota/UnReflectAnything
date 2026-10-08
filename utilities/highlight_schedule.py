"""
Synthetic-highlight parameter resolution for the training loop (v2).

`build_render_kwargs` turns the config into the keyword arguments of
`HighlightRender.forward` for one batch. It owns three concerns that used to be
inline in `engine.run_epoch`:

1. **Frozen evaluation** (`FREEZE_VAL_HIGHLIGHTS`): validation/test pin the
   highlight distribution to `VAL_*` values and seed the RNG per batch so the
   eval metric is comparable across runs and epochs.
2. **v2 supervision knobs**: `HIGHLIGHT_COMPOSITE`, `LIGHT_COLOR_JITTER`,
   `NUM_LIGHTS`, `HIGHLIGHT_BLOOM` (see CHANGELOG.md). Defaults reproduce v1.
3. **Curriculum** (`HIGHLIGHT_CURRICULUM`): linear ramp from an easy highlight
   distribution to the configured one over the first N epochs (training only).

Everything here is pure config → kwargs; no tensors are created.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, Optional, Sequence, Tuple, Union

Number = Union[int, float]
Range = Union[Number, Sequence[Number]]


def _cfg_get(config, key: str, default=None):
    """DotMap/dict-safe get that treats an empty DotMap as missing."""
    val = config.get(key, default) if hasattr(config, "get") else default
    if val is None:
        return default
    if hasattr(val, "toDict") and len(val) == 0 and not isinstance(default, dict):
        return default
    return val


def _as_dict(val) -> Dict[str, Any]:
    if val is None:
        return {}
    if hasattr(val, "toDict"):
        return dict(val.toDict())
    if isinstance(val, dict):
        return dict(val)
    return {}


def _lerp(a: float, b: float, t: float) -> float:
    return float(a) + (float(b) - float(a)) * float(t)


def _scale_range(value: Range, scale: float) -> Range:
    """Multiply a scalar or [min, max] range by `scale`."""
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return [float(value[0]) * scale, float(value[1]) * scale]
    return float(value) * scale


def curriculum_progress(config, epoch: int) -> float:
    """
    Progress t in [0, 1] of the highlight curriculum at `epoch` (0-indexed).
    Returns 1.0 when no curriculum is configured or it has finished.
    """
    cur = _as_dict(_cfg_get(config, "HIGHLIGHT_CURRICULUM", None))
    n = int(cur.get("EPOCHS", 0) or 0)
    if n <= 0:
        return 1.0
    return max(0.0, min(1.0, float(epoch) / float(n)))


def apply_curriculum(config, epoch: int, params: Dict[str, Any]) -> Dict[str, Any]:
    """
    Ramp the highlight parameters in `params` from their easy start values to
    their configured values as the curriculum progresses.

    Recognised `HIGHLIGHT_CURRICULUM` keys (all optional):
        EPOCHS                : ramp length in epochs (0/missing = disabled)
        INTENSITY_START       : multiplier on INTENSITY at epoch 0 (e.g. 0.5)
        ROUGHNESS_SCALE_START : multiplier on SURFACE_ROUGHNESS at epoch 0
        LARGE_PROB_START      : LARGE_HIGHLIGHTS.PROB at epoch 0 (e.g. 0.0)
        NUM_LIGHTS_MAX_START  : max light count at epoch 0 (e.g. 1)
        BLOOM_STRENGTH_START  : bloom strength at epoch 0 (e.g. 0.0)
    """
    cur = _as_dict(_cfg_get(config, "HIGHLIGHT_CURRICULUM", None))
    t = curriculum_progress(config, epoch)
    if not cur or t >= 1.0:
        return params
    out = dict(params)
    if "INTENSITY_START" in cur and cur["INTENSITY_START"] is not None:
        out["intensity"] = _scale_range(
            params["intensity"], _lerp(float(cur["INTENSITY_START"]), 1.0, t)
        )
    if "ROUGHNESS_SCALE_START" in cur and cur["ROUGHNESS_SCALE_START"] is not None:
        out["surface_roughness"] = _scale_range(
            params["surface_roughness"],
            _lerp(float(cur["ROUGHNESS_SCALE_START"]), 1.0, t),
        )
    if "LARGE_PROB_START" in cur and "large_highlight_prob" in params:
        out["large_highlight_prob"] = _lerp(
            float(cur["LARGE_PROB_START"]), float(params["large_highlight_prob"]), t
        )
    if "NUM_LIGHTS_MAX_START" in cur and cur["NUM_LIGHTS_MAX_START"] is not None:
        nl = params.get("num_lights", 1)
        start = int(cur["NUM_LIGHTS_MAX_START"])
        if isinstance(nl, (list, tuple)) and len(nl) == 2:
            hi = int(round(_lerp(start, int(nl[1]), t)))
            out["num_lights"] = [int(nl[0]), max(int(nl[0]), hi)]
        else:
            out["num_lights"] = max(1, int(round(_lerp(start, int(nl), t))))
    if "BLOOM_STRENGTH_START" in cur and cur["BLOOM_STRENGTH_START"] is not None:
        out["bloom_strength"] = _lerp(
            float(cur["BLOOM_STRENGTH_START"]),
            float(params.get("bloom_strength", 0.0)),
            t,
        )
    return out


def build_render_kwargs(
    config, epoch: int, is_training: bool, batch_idx: int
) -> Tuple[Dict[str, Any], bool, Optional[int]]:
    """
    Assemble `HighlightRender.forward` kwargs for one batch.

    Returns:
        render_kwargs : dict of keyword arguments (everything except rgb/light_pos)
        freeze_val_hl : True when the eval highlight distribution is frozen and
                        the caller must seed/restore the torch RNG around the render
        val_seed      : per-batch seed to use when freeze_val_hl (else None)
    """
    freeze_val_hl = (not is_training) and bool(
        _cfg_get(config, "FREEZE_VAL_HIGHLIGHTS", False)
    )
    val_seed: Optional[int] = None

    if freeze_val_hl:
        params: Dict[str, Any] = dict(
            highlight_falloff=_cfg_get(config, "VAL_HIGHLIGHT_FALLOFF", 0.0),
            highlight_density=_cfg_get(config, "VAL_HIGHLIGHT_DENSITY", 0.0),
            surface_roughness=_cfg_get(
                config, "VAL_SURFACE_ROUGHNESS", config.SURFACE_ROUGHNESS
            ),
            intensity=_cfg_get(config, "VAL_INTENSITY", config.INTENSITY),
            # v2 knobs pinned for eval; composite mode follows training so the
            # eval domain matches the deployment domain.
            light_color_jitter=float(_cfg_get(config, "VAL_LIGHT_COLOR_JITTER", 0.0)),
            num_lights=_cfg_get(config, "VAL_NUM_LIGHTS", 1),
        )
        bloom = _as_dict(_cfg_get(config, "VAL_HIGHLIGHT_BLOOM", None))
        val_seed = int(_cfg_get(config, "VAL_HIGHLIGHT_SEED", 1234)) + int(batch_idx)
        lhl = _as_dict(_cfg_get(config, "VAL_LARGE_HIGHLIGHTS", None))
    else:
        params = dict(
            highlight_falloff=_cfg_get(config, "HIGHLIGHT_FALLOFF", 0.0),
            highlight_density=_cfg_get(config, "HIGHLIGHT_DENSITY", 0.0),
            surface_roughness=config.SURFACE_ROUGHNESS,
            intensity=config.INTENSITY,
            light_color_jitter=float(_cfg_get(config, "LIGHT_COLOR_JITTER", 0.0)),
            num_lights=_cfg_get(config, "NUM_LIGHTS", 1),
        )
        bloom = _as_dict(_cfg_get(config, "HIGHLIGHT_BLOOM", None))
        lhl = _as_dict(_cfg_get(config, "LARGE_HIGHLIGHTS", None))

    params["composite_mode"] = str(_cfg_get(config, "HIGHLIGHT_COMPOSITE", "over"))
    params["rendering_model"] = str(
        _cfg_get(config, "HIGHLIGHT_RENDERER", "blinn_phong")
    )
    if params["rendering_model"] in ("ggx", "ggx_material"):
        pbr = _as_dict(_cfg_get(config, "PBR_HIGHLIGHTS", None))
        if freeze_val_hl:
            pbr.update(_as_dict(_cfg_get(config, "VAL_PBR_HIGHLIGHTS", None)))
        params.update(
            pbr_roughness=pbr.get("ROUGHNESS", [0.12, 0.4]),
            pbr_f0=float(pbr.get("F0", 0.04)),
            pbr_light_radius=pbr.get("LIGHT_RADIUS", [0.02, 0.12]),
            pbr_material_variation=float(pbr.get("MATERIAL_VARIATION", 0.2)),
            pbr_shadow_steps=int(pbr.get("SHADOW_STEPS", 0)),
        )
    if params["rendering_model"] == "ggx_material":
        # Material-aware highlights (utilities/material_highlights.py). Keys are
        # DEFAULT_MATERIAL_OPTIONS names; VAL_PBR_MATERIALS overrides for eval.
        materials = _as_dict(_cfg_get(config, "PBR_MATERIALS", None))
        if freeze_val_hl:
            materials.update(_as_dict(_cfg_get(config, "VAL_PBR_MATERIALS", None)))
        params["material_options"] = materials
        # Endoscopic rows (SURGICAL datasets): headlight + wet tissue
        # (utilities/surgical_highlights.py). Keys are SURGICAL_DEFAULT_OPTIONS
        # / DEFAULT_MATERIAL_OPTIONS names; VAL_PBR_SURGICAL overrides for eval.
        surgical = _as_dict(_cfg_get(config, "PBR_SURGICAL", None))
        if freeze_val_hl:
            surgical.update(_as_dict(_cfg_get(config, "VAL_PBR_SURGICAL", None)))
        params["surgical_options"] = surgical
    params["bloom_sigma"] = float(bloom.get("SIGMA", 0.0) or 0.0)
    params["bloom_strength"] = float(bloom.get("STRENGTH", 0.0) or 0.0)
    params["light_sampling_ranges"] = dict(
        dist_to_camera=tuple(config.LIGHT_DISTANCE_RANGE),
        left_right_angle=tuple(config.LIGHT_LEFT_RIGHT_ANGLE),
        above_below_angle=tuple(config.LIGHT_ABOVE_BELOW_ANGLE),
    )

    # Small, sharp, high-gradient specular blobs (normal perturbation). Training
    # only: their RNG is not torch-seedable, so they would break a frozen eval.
    geo = _as_dict(_cfg_get(config, "GEOMETRIC_HIGHLIGHTS", None))
    if not freeze_val_hl and int(geo.get("N_BLOBS", 0) or 0) > 0:
        params.update(
            n_blobs=int(geo.get("N_BLOBS", 0)),
            avg_blob_size=float(geo.get("AVG_BLOB_SIZE", 0.05)),
            size_unit=str(geo.get("SIZE_UNIT", "fraction")),
            size_spread=float(geo.get("SIZE_SPREAD", 0.8)),
            elongation_bias=float(geo.get("ELONGATION_BIAS", 0.6)),
            roughness_strength=float(geo.get("ROUGHNESS_STRENGTH", 1.5)),
        )

    # Large contiguous saturated highlights. Drawn from the torch RNG, so they
    # ARE reproducible under frozen eval (VAL_LARGE_HIGHLIGHTS).
    if float(lhl.get("PROB", 0.0) or 0.0) > 0.0:
        params.update(
            large_highlight_prob=float(lhl.get("PROB", 0.0)),
            large_highlight_count=int(lhl.get("COUNT", 1)),
            large_highlight_size=lhl.get("SIZE", [0.12, 0.38]),
            large_highlight_elongation=float(lhl.get("ELONGATION", 0.5)),
            large_highlight_core_frac=float(lhl.get("CORE_FRAC", 0.22)),
            large_highlight_peak=lhl.get("PEAK", [0.9, 1.5]),
            large_highlight_edge_wobble=float(lhl.get("EDGE_WOBBLE", 0.25)),
        )

    if is_training:
        params = apply_curriculum(config, epoch, params)
        # A curriculum can ramp PROB from 0; the renderer treats prob<=0 as off.

    dataset_highlights_enabled = bool(
        _cfg_get(config, "DATASET_HIGHLIGHT_ENABLED", True)
    )
    params.update(
        return_dataset_highlights=dataset_highlights_enabled,
        dataset_highlight_dilation=(
            config.DATASET_HIGHLIGHT_DILATION if dataset_highlights_enabled else None
        ),
        dataset_highlight_threshold=(
            config.DATASET_HIGHLIGHT_THRESHOLD if dataset_highlights_enabled else None
        ),
        dataset_highlight_use_luminance=bool(
            _cfg_get(config, "DATASET_HIGHLIGHT_USE_LUMINANCE", True)
        ),
    )
    clean_probability = float(_cfg_get(config, "TRAIN_CLEAN_PROBABILITY", 0.0))
    if not 0.0 <= clean_probability <= 1.0:
        raise ValueError("TRAIN_CLEAN_PROBABILITY must be between 0 and 1")
    if is_training and clean_probability > 0.0:
        seed = int(_cfg_get(config, "SEED", 0))
        key = f"clean-batch/{seed}/{epoch}/{batch_idx}".encode()
        draw = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
        if draw < clean_probability:
            params.update(
                intensity=0.0,
                large_highlight_prob=0.0,
            )
    return params, freeze_val_hl, val_seed
