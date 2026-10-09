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
    load_warm_start(model, state.get("model_state_dict", state))
    if args.identity:
        forward = model.forward

        def identity_forward(model_input, *a, **kw):
            out = forward(model_input, *a, **kw)
            if isinstance(model_input, dict):  # not the teacher-token pass
                out["diffuse"] = model_input["rgb"]
            return out

        model.forward = identity_forward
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
