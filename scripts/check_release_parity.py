"""Check a release checkpoint through the pip API against the research loader.

Runs the same images through
  (a) scripts/inference_model.load_inference_model(config, source checkpoint) -
      the loader every gate used - and
  (b) unreflectanything.model(weights=<release checkpoint>) - what pip users,
      the HF Space and the CLI run,
both in fp32, and reports the max / mean absolute difference of the diffuse
output. Saves input | research | pip strips to OUT for a visual check.

    python scripts/check_release_parity.py OUT RELEASE.pt CONFIG SOURCE.pt [--ema] [--images ...]
"""

import argparse
import gc
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

cap = float(os.environ.get("URA_MAX_GPU_MEMORY_GB", "40"))
if torch.cuda.is_available():
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, cap / total))


def load(paths, size):
    ims = []
    for p in paths:
        im = np.asarray(Image.open(p).convert("RGB"), np.float32) / 255
        t = torch.from_numpy(im).permute(2, 0, 1)[None]
        ims.append(F.interpolate(t, size=(size, size), mode="bilinear", antialias=True, align_corners=False))
    return torch.cat(ims)


def run(forward, rgb):
    outs = []
    with torch.no_grad():
        for i in range(rgb.shape[0]):
            outs.append(forward(rgb[i : i + 1].cuda()).float().clamp(0, 1).cpu())
    return torch.cat(outs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("release")
    ap.add_argument("config")
    ap.add_argument("source")
    ap.add_argument("--ema", action="store_true")
    ap.add_argument("--images", nargs="*", default=[])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    images = args.images or sorted(str(p) for p in (ROOT / "mgmt/sample_images").glob("*.png"))[:6]

    from inference_model import load_inference_model

    model, cfg, _ = load_inference_model(args.config, args.source, ema=args.ema)
    size = int(cfg.MODEL.RGB_ENCODER.IMAGE_SIZE)
    flags = {
        "inpaint_mask_threshold": cfg.INPAINT_MASK_THRESHOLD,
        "inpaint_mask_dilation": cfg.INPAINT_MASK_DILATION,
        "inpaint_feed_raw_mask": cfg.get("INPAINT_FEED_RAW_MASK", False),
        "inpaint_soft_composite": bool(cfg.get("INPAINT_SOFT_COMPOSITE", False)),
        "inpaint_composite_feather": int(cfg.get("INPAINT_COMPOSITE_FEATHER", 0) or 0),
    }
    rgb = load(images, size)
    ref = run(lambda x: model({"rgb": x, **flags})["diffuse"], rgb)
    del model
    gc.collect(); torch.cuda.empty_cache()

    import unreflectanything

    pip_model = unreflectanything.model(weights=args.release, device="cuda", verbose=True)
    print(f"pip model: fill_mode={getattr(pip_model._model, 'fill_mode', '?')} "
          f"thr={pip_model._mask_threshold} dil={pip_model._mask_dilation} "
          f"feather={pip_model._inpaint_composite_feather} image_size={pip_model.image_size}")
    out = run(lambda x: pip_model(x), rgb)

    diff = (out - ref).abs()
    changed = (ref - rgb).abs().amax(1) > 1 / 255
    print(f"{len(images)} images @ {size}px: max |pip - research| = {diff.max():.2e}, "
          f"mean = {diff.mean():.2e}; pixels the model changed: {changed.float().mean() * 100:.2f}%")
    for i, p in enumerate(images):
        strip = torch.cat([rgb[i], ref[i], out[i]], dim=2).permute(1, 2, 0).numpy()
        Image.fromarray((strip * 255).round().astype(np.uint8)).save(f"{args.out}/{i:02d}_{Path(p).stem}.jpg", quality=92)
    print(f"strips (input | research | pip) in {args.out}")


if __name__ == "__main__":
    main()
