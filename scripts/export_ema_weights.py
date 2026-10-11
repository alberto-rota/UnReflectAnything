"""Write a training checkpoint's EMA weights as a warm-start file (INIT_WEIGHTS).

    .venv/bin/python scripts/export_ema_weights.py <checkpoint.pt> <out.pt>

The EMA shadow (trainable tensors) overlays model_state_dict; frozen tensors
come from model_state_dict. Optimizer, schedulers and the rest are dropped.
"""

import argparse
import os

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("out")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", mmap=True, weights_only=False)
    weights = dict(state["model_state_dict"])
    shadow = state["ema_state_dict"]["shadow"]
    missing = [k for k in shadow if k not in weights]
    if missing:
        raise KeyError(f"EMA keys not in the model: {missing[:5]}")
    weights.update(shadow)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(
        {
            "model_state_dict": weights,
            "epoch": state.get("epoch"),
            "source": os.path.abspath(args.checkpoint),
            "ema_updates": state["ema_state_dict"].get("updates"),
        },
        args.out,
    )
    print(f"{len(shadow)} EMA tensors over {len(weights)} -> {args.out}")


if __name__ == "__main__":
    main()
