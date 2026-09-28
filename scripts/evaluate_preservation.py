"""Paired source-preservation and deterministic added-glare probe (not real diffuse GT)."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from endpoints.model_ import UnReflectModel
from scripts.visual_review import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.2)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "DATA/visual_review_v2/manifest.json"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads(args.manifest.read_text())
    torch.set_num_threads(4)
    torch.manual_seed(manifest["seed"])
    model = UnReflectModel(weights_path=args.weights, device="cpu")
    model.to("cuda").eval()
    model._device = torch.device("cuda")
    rows = []
    for case in manifest["cases"]:
        path = ROOT / case["source"]
        assert sha256(path) == case["sha256"]
        with Image.open(path) as image:
            image = ImageOps.contain(
                ImageOps.exif_transpose(image).convert("RGB"),
                (896, 896),
                Image.Resampling.LANCZOS,
            )
            w, h = image.size
            original = (
                torch.from_numpy(np.array(image).copy())
                .permute(2, 0, 1)[None]
                .float()
                .cuda()
                / 255
            )
        seed = int.from_bytes(hashlib.sha256(case["id"].encode()).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        cx, cy = rng.uniform(0.25, 0.75, 2)
        yy, xx = torch.meshgrid(
            torch.linspace(0, 1, h, device="cuda"),
            torch.linspace(0, 1, w, device="cuda"),
            indexing="ij",
        )
        glare = (
            0.8
            * torch.exp(-0.5 * (((xx - cx) / 0.09) ** 2 + ((yy - cy) / 0.09) ** 2))[
                None, None
            ]
        )
        glare = torch.where(glare > 0.01, glare, 0)
        support = (glare > 0.05).float()
        corrupted = (original + glare).clamp(0, 1)
        outputs = []
        coverages = []
        for image in (original, corrupted):
            padded = F.pad(image, (0, 896 - w, 0, 896 - h), mode="replicate")
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(
                    padded, threshold=args.threshold, dilation=15, return_dict=True
                )
            mask = out["highlight_mask"][..., :h, :w].float()
            prediction = out["diffuse"][..., :h, :w].float().clamp(0, 1)
            outputs.append(prediction * mask + image * (1 - mask))
            coverages.append(float(mask.mean()))

        def region_mae(a, b):
            return float(
                ((a - b).abs() * support).sum() / (3 * support.sum()).clamp_min(1)
            )

        before = region_mae(corrupted, original)
        after = region_mae(outputs[1], original)
        rows.append(
            {
                "id": case["id"],
                "source_edit_mae": float((outputs[0] - original).abs().mean()),
                "source_mask_fraction": coverages[0],
                "corrupt_mask_fraction": coverages[1],
                "added_glare_input_mae": before,
                "added_glare_output_mae": after,
                "added_glare_improvement": before - after,
            }
        )
        if not args.quiet:
            print(case["id"], rows[-1], flush=True)
    keys = [k for k in rows[0] if k != "id"]
    report = {
        "weights_sha256": sha256(args.weights),
        "manifest_sha256": sha256(args.manifest),
        "threshold": args.threshold,
        "dilation": 15,
        "size": 896,
        "amp": True,
        "probe": "Additive Gaussian .8 peak, .09 normalized sigma; source fidelity, not real diffuse ground truth",
        "mean": {k: float(np.mean([r[k] for r in rows])) for k in keys},
        "cases": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("MEAN", report["mean"])


if __name__ == "__main__":
    main()
