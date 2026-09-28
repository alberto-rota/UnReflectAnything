"""Compare original-token decoding with the inpainted and refined repair path."""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from endpoints.model_ import UnReflectModel
from scripts.visual_review import as_image, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--initial-decoder", type=Path)
    parser.add_argument("--dilation", type=int, default=3)
    parser.add_argument("--local-prior-baseline", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "DATA/visual_review_v2/manifest.json"
    )
    parser.add_argument(
        "--cases", nargs="+", default=["coco_03", "ade20k_04", "div2k_03"]
    )
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    cases = {c["id"]: c for c in manifest["cases"]}
    if set(args.cases) - cases.keys():
        parser.error("Unknown case IDs")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(manifest["seed"])
    torch.set_num_threads(4)
    model = UnReflectModel(
        weights_path=args.weights, config_path=args.config, device="cpu"
    )
    model.to("cuda").eval()
    inner = model._model
    if args.local_prior_baseline:
        from token_inpainters import _iterative_mean_prior

        def replace_with_prior(module, inputs, output):
            tokens, holes = inputs
            hw = int(tokens.shape[1] ** 0.5)
            return _iterative_mean_prior(
                tokens,
                holes,
                hw,
                hw,
                k=module._prior_kernel,
                iters=module._prior_fill_iters,
            )

        inner.token_inpaint.register_forward_hook(replace_with_prior)
    initial_decoder = None
    if args.initial_decoder:
        initial_decoder = copy.deepcopy(inner.decoders["diffuse"])
        initial_decoder.load_state_dict(
            torch.load(args.initial_decoder, map_location="cpu", weights_only=True),
            strict=True,
        )
        initial_decoder.eval()
    report = {
        "weights": str(args.weights.resolve()),
        "weights_sha256": sha256(args.weights),
        "manifest_sha256": sha256(args.manifest),
        "threshold": 0.2,
        "dilation": args.dilation,
        "initial_decoder_sha256": sha256(args.initial_decoder)
        if args.initial_decoder
        else None,
        "size": 896,
        "amp": True,
        "local_prior_baseline": args.local_prior_baseline,
        "raw_mask": bool(model._inpaint_feed_raw_mask),
        "cases": [],
    }
    for name in args.cases:
        case = cases[name]
        source = ROOT / case["source"]
        assert sha256(source) == case["sha256"], source
        with Image.open(source) as im:
            image = ImageOps.contain(
                ImageOps.exif_transpose(im).convert("RGB"),
                (896, 896),
                Image.Resampling.LANCZOS,
            )
            w, h = image.size
            x = (
                torch.from_numpy(np.array(image).copy()).permute(2, 0, 1)[None].float()
                / 255
            )
        x = F.pad(x, (0, 896 - w, 0, 896 - h), mode="replicate").cuda()
        batch = {
            "rgb": x,
            "inpaint_mask_threshold": 0.2,
            "inpaint_mask_dilation": args.dilation,
            "inpaint_feed_raw_mask": model._inpaint_feed_raw_mask,
        }
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = inner(batch)
            clean = inner.decoders["diffuse"](out["tokens_input"])
            if initial_decoder is not None:
                initial_clean = initial_decoder(out["tokens_input"])[
                    ..., :h, :w
                ].float()
                initial_inpaint = initial_decoder(out["tokens_completed"])[
                    ..., :h, :w
                ].float()
        report["effective_dilation"] = batch["inpaint_mask_dilation"]
        original = x[..., :h, :w]
        clean = clean[..., :h, :w].float()
        base = out.get("diffuse_base", out["diffuse"])[..., :h, :w].float()
        final = out["diffuse"][..., :h, :w].float()
        mask = out["highlight_mask"][..., :h, :w].float()

        def masked_mae(a, b):
            return float(((a - b).abs() * mask).sum() / (3 * mask.sum()).clamp_min(1))

        row = {
            "id": name,
            "mask_fraction": float(mask.mean()),
            "clean_decoder_mae": float((clean - original).abs().mean()),
            "clean_decoder_masked_mae": masked_mae(clean, original),
            "inpaint_decoder_masked_mae": masked_mae(base, original),
            "inpaint_vs_clean_masked_mae": masked_mae(base, clean),
            "refiner_masked_change": masked_mae(final, base),
            "final_masked_mae": masked_mae(final, original),
            "clean_decoder_rgb_mean": clean.mean((0, 2, 3)).tolist(),
        }
        holes = out["patch_mask"].flatten(1).bool()
        row["token_stats"] = []
        for original_tokens, predicted_tokens in zip(
            out["tokens_input"], out["tokens_inpainted"]
        ):
            a, b = original_tokens[holes].float(), predicted_tokens[holes].float()
            row["token_stats"].append(
                {
                    "original_rms": float(a.square().mean().sqrt()),
                    "predicted_rms": float(b.square().mean().sqrt()),
                    "mae": float((a - b).abs().mean()),
                    "cosine": float(F.cosine_similarity(a, b, dim=-1).mean()),
                }
            )
        report["cases"].append(row)
        views = {
            "Input": original,
            "Clean tokens decoded": clean,
            "Inpainted tokens decoded": base,
            "Final composite": final * mask + original * (1 - mask),
            "Repair mask": mask,
        }
        if initial_decoder is not None:
            row.update(
                {
                    "initial_clean_mae": float((initial_clean - original).abs().mean()),
                    "initial_clean_masked_mae": masked_mae(initial_clean, original),
                    "initial_inpaint_masked_mae": masked_mae(initial_inpaint, original),
                }
            )
            views["Initial decoder clean"] = initial_clean
            views["Initial decoder inpainted"] = initial_inpaint
        canvas = Image.new("RGB", (384 * len(views), 420), "#202020")
        draw = ImageDraw.Draw(canvas)
        for i, (title, tensor) in enumerate(views.items()):
            view = as_image(tensor[0].clamp(0, 1)).convert("RGB")
            view.save(args.output / f"{name}_{i}.png")
            view = ImageOps.contain(view, (384, 384))
            canvas.paste(
                view, (384 * i + (384 - view.width) // 2, 30 + (384 - view.height) // 2)
            )
            draw.text((384 * i + 5, 8), title, fill="white")
        canvas.save(args.output / f"{name}_panel.jpg")
        print(json.dumps(row), flush=True)
    (args.output / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
