"""Score a checkpoint on the real paired benchmarks (SHIQ, PSD): evaluation only.

    python scripts/eval_real_paired.py <config.yaml> <weights.pt> <out_dir> \\
        [--ema] [--datasets SHIQ,PSD] [--n 0] [--fill tokens|lama]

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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference_model import load_inference_model

p = argparse.ArgumentParser()
p.add_argument("config")
p.add_argument("weights")
p.add_argument("out")
p.add_argument("--ema", action="store_true", help="use the checkpoint's EMA weights")
p.add_argument("--datasets", default="SHIQ,PSD")
p.add_argument("--n", type=int, default=0, help="pairs per dataset (0 = all)")
p.add_argument("--panels", type=int, default=12)
p.add_argument("--fill", default="tokens", choices=["tokens", "lama"], help="lost-region fill at inference")
p.add_argument("--fill-threshold", type=float, default=0.5, help="--fill lama: inpaint weight the generator fills")
a = p.parse_args()

model, cfg, forward = load_inference_model(a.config, a.weights, a.ema, fill=a.fill, fill_threshold=a.fill_threshold)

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
        int(cfg.MODEL.RGB_ENCODER.IMAGE_SIZE),  # short side; square windows of the decoders' fixed size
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
