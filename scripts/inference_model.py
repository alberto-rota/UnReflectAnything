"""Build a trained model for inference from a training config and a checkpoint."""

from pathlib import Path

import torch

from utilities.config import _load_config_yaml, create_model_from_config, load_and_process_config
from utilities.model import load_warm_start


def load_inference_model(
    config: str,
    weights: str,
    ema: bool = False,
    device: str = "cuda",
    fill: str = "tokens",
    fill_threshold: float = 0.5,
):
    """(model in eval mode, processed config, forward(rgb) -> outputs under bf16 autocast).

    fill: "tokens" (as trained) or "lama" (generator fills the whole lost
    region, no token inpainter / diffuse decoder; models.set_fill_mode).
    """
    params = _load_config_yaml(Path(config).resolve())["parameters"]
    flat = {k: v.get("value") for k, v in params.items() if v is not None}
    flat.update(NO_WANDB=True, MLCP_ENABLED=False, INIT_WEIGHTS=None)
    cfg = load_and_process_config(config_path=config, config=flat)
    model = create_model_from_config(cfg, device).eval()
    state = torch.load(weights, map_location="cpu", mmap=True, weights_only=False)
    state_dict = state.get("model_state_dict", state)
    if ema:
        state_dict = {**state_dict, **state["ema_state_dict"]["shadow"]}
    load_warm_start(model, state_dict)
    del state, state_dict
    if fill != "tokens":
        model.set_fill_mode(fill, fill_threshold)
    flags = {
        "inpaint_mask_threshold": cfg.INPAINT_MASK_THRESHOLD,
        "inpaint_mask_dilation": cfg.INPAINT_MASK_DILATION,
        "inpaint_feed_raw_mask": cfg.get("INPAINT_FEED_RAW_MASK", False),
        "inpaint_soft_composite": bool(cfg.get("INPAINT_SOFT_COMPOSITE", False)),
        "inpaint_composite_feather": int(cfg.get("INPAINT_COMPOSITE_FEATHER", 0) or 0),
    }

    def forward(rgb):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model({"rgb": rgb, **flags})

    return model, cfg, forward
