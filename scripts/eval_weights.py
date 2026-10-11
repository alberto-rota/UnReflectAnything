"""Score trained weights on the frozen validation set under a chosen recipe.

    .venv/bin/python scripts/eval_weights.py <config.yaml> [<arm>] --weights W --out OUT.csv

<config.yaml> is a training config; with <arm>, the sweep layout
(<config dir>/<arm>.yaml merged onto it, as sweep_agent.py does). The
validation loop, masks and metrics are the recipe's, so weights from different
runs are graded on identical pixels. No W&B, no MLCP, no checkpoint writes.
Writes the per-batch validation metrics to OUT.csv.

--identity scores the input itself as the diffuse prediction (the
do-nothing baseline under the same masks); --weights still sets the model
whose other outputs (highlight mask etc.) are logged.

--lama PATH replaces the white-core fill of an unmix model with a frozen
LaMa inpainter (TorchScript big-lama.pt): LaMa fills every pixel with inpaint
weight > --lama-threshold of the model's unmixed image, then the model's own
weight blends it in. --lama-grow G (px) grows that hole and the blend weight
by G so LaMa also replaces the unmixing's fringe. --lama-core T instead hands
LaMa only the core (inpaint weight >= T), with the model's output as context.
--save-images DIR writes input | model fill | output |
GT | inpaint weight strips every --save-every batches.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("arm", nargs="?")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--identity", action="store_true")
    # Score a training checkpoint's EMA weights (ema_state_dict.shadow over model_state_dict).
    parser.add_argument("--ema", action="store_true")
    parser.add_argument("--lama")
    parser.add_argument("--lama-threshold", type=float, default=0.01)
    parser.add_argument("--lama-grow", type=int, default=0)
    parser.add_argument("--lama-core", type=float, default=0.0)
    parser.add_argument("--save-images")
    parser.add_argument("--save-every", type=int, default=20)
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]

    import torch
    from dotenv import load_dotenv

    load_dotenv()
    from engine import Engine
    from sweep_agent import build_experiment_config
    from utilities.config import (
        _load_config_yaml,
        create_datasets_from_config,
        create_model_from_config,
        load_and_process_config,
    )
    from utilities.model import load_warm_start

    if args.arm:
        flat = build_experiment_config(args.config, args.arm)
    else:
        params = _load_config_yaml(Path(args.config).resolve())["parameters"]
        flat = {k: v.get("value") for k, v in params.items() if v is not None}
    flat.update(NO_WANDB=True, MLCP_ENABLED=False, INIT_WEIGHTS=None)
    config = load_and_process_config(config_path=args.config, config=flat)

    device = "cuda"
    model = create_model_from_config(config, device)
    state = torch.load(args.weights, map_location="cpu", mmap=True, weights_only=False)
    weights = state.get("model_state_dict", state)
    if args.ema:
        weights = {**weights, **state["ema_state_dict"]["shadow"]}
    load_warm_start(model, weights)
    if args.identity:
        forward = model.forward

        def identity_forward(model_input, *a, **kw):
            out = forward(model_input, *a, **kw)
            if isinstance(model_input, dict):  # not the teacher-token pass
                out["diffuse"] = model_input["rgb"]
            return out

        model.forward = identity_forward
    if args.lama:
        lama = torch.jit.load(args.lama, map_location=device).eval()
        forward = model.forward

        def lama_forward(model_input, *a, **kw):
            out = forward(model_input, *a, **kw)
            if isinstance(model_input, dict):  # not the teacher-token pass
                if "inpaint_weight" not in out:
                    raise RuntimeError("--lama needs an unmix model (MODEL.UNMIX)")
                # LaMa's FFTs need fp32 at non-power-of-two sizes.
                with torch.autocast(device_type="cuda", enabled=False):
                    weight = out["inpaint_weight"].float()
                    unmixed = out["diffuse_unmixed"].float()
                    if args.lama_core > 0:
                        # LaMa only where the inpaint weight says nothing is left
                        # (>= --lama-core); the model's own output is its context.
                        unmixed = out["diffuse"].float()
                        weight = (weight >= args.lama_core).float()
                    hole = (weight > args.lama_threshold).float()
                    if args.lama_grow > 0:
                        # Hand LaMa the unmixing's fringe around the hole too.
                        g = args.lama_grow
                        hole = torch.nn.functional.max_pool2d(hole, 2 * g + 1, stride=1, padding=g)
                        ramp = torch.nn.functional.avg_pool2d(hole, g + 1 - g % 2, stride=1, padding=g // 2)
                        weight = torch.maximum(weight, ramp)
                    fill = lama(unmixed.clamp(0, 1), hole).clamp(0, 1)
                    out["diffuse_model_fill"] = out["diffuse"]
                    out["diffuse"] = weight * fill + (1 - weight) * unmixed
            return out

        model.forward = lama_forward
    if args.save_images:
        from torchvision.utils import save_image

        from utilities import engine_helpers

        out_dir = Path(args.save_images)
        out_dir.mkdir(parents=True, exist_ok=True)
        compute = engine_helpers.compute_eval_metrics
        seen = [0]

        def compute_and_save(pred, gt, *a, **kw):
            if seen[0] % args.save_every == 0:
                tiles = [
                    gt["rgb_highlighted"],
                    pred.get("diffuse_model_fill", pred["diffuse"]),
                    pred["diffuse"],
                    gt["diffuse"],
                    pred.get("inpaint_weight", torch.zeros_like(gt["diffuse"][:, :1])),
                ]
                h, w = gt["diffuse"].shape[-2:]
                tiles = [
                    torch.nn.functional.interpolate(t[:1].float(), size=(h, w)).expand(-1, 3, -1, -1)
                    for t in tiles
                ]
                save_image(torch.cat(tiles, dim=-1).clamp(0, 1), out_dir / f"{seen[0]:03d}.png")
            seen[0] += 1
            return compute(pred, gt, *a, **kw)

        engine_helpers.compute_eval_metrics = compute_and_save
    engine = Engine(
        model=model,
        dataset=create_datasets_from_config(config),
        config=config,
        no_wandb=True,
    )
    with torch.no_grad():
        engine.run_epoch(phase="Validation")
    engine.metrics["Validation"].to_csv(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
