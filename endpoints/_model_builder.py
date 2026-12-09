"""Minimal config loading, model construction, and inference I/O for inference-only use.

Used by endpoints/model_.py and endpoints/inference_.py. Model construction
delegates to utilities.config so the packaged model matches training exactly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import torch
import yaml
from dotmap import DotMap


def _merge_config(base: dict, overrides: dict) -> dict:
    """Merge nested config values without importing the training config stack."""
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = _merge_config(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_config_yaml(path: Path) -> dict:
    """Load a config and its optional local base before flattening parameters."""
    with open(path, "r") as f:
        config_yaml = yaml.safe_load(f)
    if not isinstance(config_yaml, dict):
        raise ValueError(f"Invalid config file: {path}")
    base_name = config_yaml.get("BASE_CONFIG")
    if not base_name:
        return config_yaml
    base_path = (path.parent / str(base_name)).resolve()
    if base_path == path.resolve():
        raise ValueError(f"Config cannot inherit from itself: {path}")
    base = _load_config_yaml(base_path)
    base_params = base.get("parameters", base)
    parameters = dict(base_params)
    replace = set(config_yaml.get("REPLACE_PARAMETERS", []))
    for key, value in config_yaml.get("parameters", {}).items():
        parameters[key] = (
            value if key in replace else _merge_config(parameters.get(key, {}), value)
        )
    return {"parameters": parameters}


def load_config_minimal(
    config: Optional[Union[dict, Any]] = None,
    config_path: Optional[Union[str, Path]] = None,
) -> DotMap:
    """Load config from in-memory dict/DotMap or from a YAML path.

    Expects the same YAML shape as training configs: top-level "parameters"
    with keys whose values are dicts with "value". No logger, no utilities.
    """
    if config is not None:
        if isinstance(config, DotMap):
            out = config
        elif isinstance(config, dict):
            out = DotMap(config)
        else:
            out = DotMap(getattr(config, "toDict", lambda: dict(config))())
        out.USE_TORCH_COMPILE = False
        return out

    path = Path(config_path).expanduser().resolve()
    config_yaml = _load_config_yaml(path)
    parameters = config_yaml.get("parameters", config_yaml)
    config_dict = {
        k: v.get("value") if isinstance(v, dict) else v
        for k, v in parameters.items()
        if v is not None
    }
    out = DotMap(config_dict)
    out.USE_TORCH_COMPILE = False
    return out


def create_model_from_config_minimal(
    config: DotMap,
    device: torch.device,
    verbose: bool = False,
) -> torch.nn.Module:
    """Build the UnReflect model from config, exactly as training builds it.

    Delegates to ``utilities.config.create_model_from_config`` so the packaged
    model can never drift from the training-time architecture (v2 adds the
    unmix composite, the LaMa core generator and its fill mode, sky
    suppression and composite feathering, all read from the config). Always
    single device and never ``torch.compile``d.
    """
    from utilities.config import DISTRIBUTE_SINGLEGPU, create_model_from_config

    config = DotMap(config.toDict() if hasattr(config, "toDict") else dict(config))
    config.DISTRIBUTE = DISTRIBUTE_SINGLEGPU
    config.USE_TORCH_COMPILE = False
    model = create_model_from_config(config, torch.device(device), verbose=verbose)
    if verbose:
        nparams = sum(p.numel() for p in model.parameters())
        print(f"Model {model.__class__.__name__} created with {nparams:,} parameters.")
    return model


# ---------------------------------------------------------------------------
# Minimal inference I/O (no utilities.inference import)
# ---------------------------------------------------------------------------


def list_image_paths_minimal(
    root: Path,
    extensions: Sequence[str],
    verbose: bool = False,
) -> List[Path]:
    """Collect image files under ``root`` matching the given extensions.

    Same behavior as utilities.inference.list_image_paths but without
    importing utilities. Used by endpoints/inference_.py.
    """
    lower_exts = tuple(ext.lower() for ext in extensions)
    files = [
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in lower_exts
    ]
    if not files:
        raise RuntimeError(f"No images found under {root}")
    sorted_files = sorted(files)
    if verbose:
        print(f"Discovered {len(sorted_files)} images under {root}")
    return sorted_files


def save_diffuse_batch_minimal(
    diffuse_batch: torch.Tensor,
    batch_paths: Sequence[Path],
    input_root: Path,
    output_root: Path,
    original_sizes: Optional[List[Tuple[int, int]]] = None,
    resize_output: bool = True,
) -> None:
    """Write diffuse predictions to disk preserving directory structure.

    Same behavior as utilities.inference.save_diffuse_batch but without
    importing utilities. diffuse_batch: [B, 3, H, W].
    """
    from torchvision.transforms import functional as TF

    diffuse_batch = diffuse_batch.clamp_(0.0, 1.0).cpu()
    for idx, (tensor, input_path) in enumerate(zip(diffuse_batch, batch_paths)):
        relative_path = input_path.relative_to(input_root)
        output_path = output_root / relative_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if resize_output and original_sizes is not None:
            original_size = original_sizes[idx]
            tensor = TF.resize(tensor, original_size, antialias=True)

        image = TF.to_pil_image(tensor)
        image.save(output_path)
