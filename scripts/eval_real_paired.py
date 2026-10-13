"""Score a checkpoint on the real paired benchmarks (SHIQ, PSD): evaluation only.

    python scripts/eval_real_paired.py <config.yaml> <weights.pt> <out_dir> \\
        [--ema] [--datasets SHIQ,PSD] [--n 0] [--size SHIQ=448,PSD=896]

Writes <out_dir>/metrics.csv (one row per dataset) and <out_dir>/<NAME>.jpg
(input | output | ground truth | detector | highlight mask). Same code as the
in-training RealPaired/* metrics (utilities/real_paired_eval.py); --n 0 = all
pairs. Launch through scripts/launch_capped.sh on the shared GB10.
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

import numpy as np
import pandas as pd
import torch
from PIL import Image

from utilities import real_paired_eval
from utilities.config import _load_config_yaml, create_model_from_config, load_and_process_config
from utilities.model import load_warm_start

p = argparse.ArgumentParser()
p.add_argument("config")
p.add_argument("weights")
p.add_argument("out")
p.add_argument("--ema", action="store_true", help="use the checkpoint's EMA weights")
p.add_argument("--datasets", default="SHIQ,PSD")
p.add_argument("--n", type=int, default=0, help="pairs per dataset (0 = all)")
p.add_argument("--size", default="SHIQ=448,PSD=896", help="model input short side per dataset")
p.add_argument("--panels", type=int, default=12)
a = p.parse_args()

params = _load_config_yaml(Path(a.config).resolve())["parameters"]
flat = {k: v.get("value") for k, v in params.items() if v is not None}
flat.update(NO_WANDB=True, MLCP_ENABLED=False, INIT_WEIGHTS=None)
cfg = load_and_process_config(config_path=a.config, config=flat)
model = create_model_from_config(cfg, "cuda").eval()
state = torch.load(a.weights, map_location="cpu", mmap=True, weights_only=False)
weights = state.get("model_state_dict", state)
if a.ema:
    weights = {**weights, **state["ema_state_dict"]["shadow"]}
load_warm_start(model, weights)
del state, weights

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


sizes = dict(kv.split("=") for kv in a.size.split(","))
os.makedirs(a.out, exist_ok=True)
rows = []
for name in a.datasets.split(","):
    pairs = real_paired_eval.pick(real_paired_eval.list_pairs(name), a.n)
    if not pairs:
        print(f"no {name} pairs under $DATASET_DIR/EVAL_ONLY/{name}/test")
        continue
    scores, shown = real_paired_eval.evaluate(
        forward,
        pairs,
        float(cfg.INPAINT_MASK_THRESHOLD),
        int(sizes.get(name, 448)),
        torch.device("cuda"),
        panels=a.panels,
    )
    rows.append({"dataset": name, "pairs": len(pairs), **scores})
    if shown:
        width = max(t.shape[-1] for t in shown)
        grid = torch.cat(
            [torch.nn.functional.interpolate(t[None], size=(round(t.shape[1] * width / t.shape[2]), width), mode="area")[0] for t in shown],
            -2,
        )
        Image.fromarray((grid.permute(1, 2, 0).numpy() * 255).astype(np.uint8)).save(
            os.path.join(a.out, f"{name}.jpg"), quality=88
        )

df = pd.DataFrame(rows)
df.to_csv(os.path.join(a.out, "metrics.csv"), index=False)
pd.set_option("display.width", 200)
print(df.round(4).to_string(index=False))
