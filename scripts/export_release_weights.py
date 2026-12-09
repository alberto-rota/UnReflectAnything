"""Export a training checkpoint as a release checkpoint for the pip package.

Writes {"model_state_dict", "config", "release"}: EMA weights merged into the
model state (optional), and the fully resolved training config with every
local-file reference removed, so `unreflectanything.model()` builds the exact
training architecture from the checkpoint alone (endpoints/model_.py reads the
embedded config first).

    uv run python scripts/export_release_weights.py \
        config/train_v2_r12a.yaml \
        DATA/results/flowing-moon-30/models/checkpoint_epoch_4.pt \
        weights/release_v2/unreflectanything_v2.pt --ema --name r12a-flowing-moon-30-ep4
"""

import argparse
import hashlib
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from inference_model import load_inference_model  # noqa: E402

# Training-only settings that must not travel in a release config.
DROP_KEYS = ("INIT_WEIGHTS", "RESUME", "RESULTS_DIR", "WANDB_ENTITY", "WANDB_PROJECT")


def _sanitize(cfg: dict) -> dict:
    for key in DROP_KEYS:
        cfg.pop(key, None)
    model = cfg.get("MODEL", {})
    for params in (model.get("DECODERS") or {}).values():
        if isinstance(params, dict):
            params["FROM_PRETRAINED"] = ""
    if isinstance(model.get("TOKEN_INPAINTER"), dict):
        model["TOKEN_INPAINTER"]["FROM_PRETRAINED"] = ""
    core = (model.get("UNMIX") or {}).get("CORE_GENERATOR")
    if isinstance(core, dict):
        core["WEIGHTS"] = None  # big-lama seed file; the checkpoint has the generator
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("config")
    ap.add_argument("checkpoint")
    ap.add_argument("output")
    ap.add_argument("--ema", action="store_true", help="merge the EMA shadow weights")
    ap.add_argument("--name", default="", help="release name stored in the checkpoint")
    args = ap.parse_args()

    model, cfg, _ = load_inference_model(args.config, args.checkpoint, ema=args.ema, device="cpu")
    state = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}
    config = _sanitize(cfg.toDict())
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": state,
            "config": config,
            "release": {
                "name": args.name,
                "source_checkpoint": str(Path(args.checkpoint).resolve().relative_to(ROOT)),
                "source_config": args.config,
                "ema": args.ema,
                "fill_mode": getattr(model, "fill_mode", "tokens"),
            },
        },
        out,
    )
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    nparams = sum(v.numel() for v in state.values())
    print(f"wrote {out} ({out.stat().st_size / 1e9:.2f} GB, {len(state)} tensors, "
          f"{nparams:,} values, fill_mode={getattr(model, 'fill_mode', 'tokens')}) sha256 {sha}")


if __name__ == "__main__":
    main()
