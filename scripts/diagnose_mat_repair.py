"""Compare trained MAT against an oracle token replacement on the same image.

Usage: python scripts/diagnose_mat_repair.py [checkpoint] [image]
Writes an annotated comparison image to tmp/mat_diagnosis.png.
"""

import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utilities.config import create_model_from_config
from utilities.masking import patch_masks


def main():
    os.environ.setdefault("WEIGHTS_DIR", "weights")
    checkpoint = Path(
        sys.argv[1]
        if len(sys.argv) > 1
        else "DATA/results/expert-river-1196/models/full_model_weights.pt"
    )
    path = Path(
        sys.argv[2]
        if len(sys.argv) > 2
        else "DATA/datasets/COCO/val2017/000000000139.jpg"
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    model = create_model_from_config(data["config"], device, verbose=False)
    if "--initial" not in sys.argv:
        model.load_state_dict(data["model_state_dict"], strict=True)
    del data
    model.eval()
    rgb = (
        to_tensor(Image.open(path).convert("RGB").resize((448, 448)))
        .unsqueeze(0)
        .to(device)
    )
    yy, xx = torch.meshgrid(
        torch.arange(448, device=device),
        torch.arange(448, device=device),
        indexing="ij",
    )
    alpha = (0.9 * torch.exp(-((yy - 224) ** 2 + (xx - 224) ** 2) / (2 * 55**2))).view(
        1, 1, 448, 448
    )
    source = rgb * (1 - alpha) + alpha
    changed = (source - rgb).abs().amax(1, keepdim=True)
    hole = changed > 0.2
    patch_hole, _ = patch_masks(hole, torch.ones_like(hole), 16)
    with torch.inference_mode():
        t_clean = model.extract_tokens(rgb)
        t_corrupt = model.extract_tokens(source)
        teacher_rgb = model.decoders["diffuse"](t_clean)
        source_decoded = torch.where(hole, model.decoders["diffuse"](t_corrupt), source)
        oracle_tokens = [
            torch.where(patch_hole.unsqueeze(-1), a, b)
            for a, b in zip(t_clean, t_corrupt)
        ]
        oracle_raw = model.decoders["diffuse"](oracle_tokens)
        oracle = torch.where(hole, oracle_raw, source)
        mat = model(
            {
                "rgb": source,
                "inpaint_mask_override": hole,
                "inpaint_mask_threshold": 0.2,
            }
        )
        highlight_logits = []
        highlight_activations = {}
        activation_hooks = []
        for name, module in model.decoders["highlight"].named_modules():
            if name in (
                "reassemble_layers.0",
                "fusion_blocks.0",
                "rgb_head.0",
                "rgb_head.5",
                "rgb_head.9",
                "rgb_head.13",
            ):
                activation_hooks.append(
                    module.register_forward_hook(
                        lambda _module, _inputs, output, key=name: (
                            highlight_activations.__setitem__(
                                key, output.detach().float()
                            )
                        )
                    )
                )
        hook = (
            model.decoders["highlight"]
            .rgb_head[-1]
            .register_forward_pre_hook(
                lambda _module, inputs: highlight_logits.append(
                    inputs[0].detach().float()
                )
            )
        )
        predicted = model(
            {"rgb": source, "inpaint_mask_threshold": 0.2, "inpaint_mask_dilation": 1}
        )
        hook.remove()
        for activation_hook in activation_hooks:
            activation_hook.remove()

    def quality(name, pred, mask):
        err = (pred.float() - rgb).square()
        mse = (err * mask).sum() / (mask.sum() * 3).clamp_min(1)
        l1 = ((pred.float() - rgb).abs() * mask).sum() / (mask.sum() * 3).clamp_min(1)
        return {
            name + "/psnr": round(float(-10 * torch.log10(mse.clamp_min(1e-12))), 3),
            name + "/l1": round(float(l1), 4),
        }

    stats = {
        "image": str(path),
        "hole_fraction": round(float(hole.float().mean()), 4),
        "patch_fraction": round(float(patch_hole.float().mean()), 4),
        "predicted_pixel_fraction": round(
            float(predicted["highlight_mask"].float().mean()), 4
        ),
        "predicted_patch_fraction": round(
            float(predicted["patch_mask"].float().mean()), 4
        ),
        "predicted_score_mean": round(float(predicted["highlight"].float().mean()), 4),
        "predicted_score_max": round(float(predicted["highlight"].float().max()), 4),
        "predicted_score_p95": round(
            float(torch.quantile(predicted["highlight"].float(), 0.95)), 4
        ),
        "predicted_logit_mean": round(float(highlight_logits[0].mean()), 3),
        "predicted_logit_max": round(float(highlight_logits[0].max()), 3),
        "highlight_activations": {
            name: [
                round(float(value.abs().mean()), 3),
                round(float(value.abs().max()), 3),
            ]
            for name, value in highlight_activations.items()
        },
        **quality("input_in_hole", source, hole),
        **quality("teacher_decoder_in_hole", teacher_rgb, hole),
        **quality("corrupt_token_decoder_in_hole", source_decoded, hole),
        **quality("oracle_tokens_in_hole", oracle, hole),
        **quality("trained_mat_oracle_hole", mat["diffuse"], hole),
        **quality("predicted_mask_full", predicted["diffuse"], torch.ones_like(hole)),
    }
    for idx, (filled, teacher) in enumerate(zip(mat["tokens_completed"], t_clean)):
        err = (filled.float() - teacher.float()).abs().mean(-1)
        stats[f"token_layer_{idx}_l1_hole"] = round(float(err[patch_hole].mean()), 4)
        stats[f"token_layer_{idx}_teacher_std"] = round(float(teacher.float().std()), 4)
        stats[f"token_layer_{idx}_filled_std_hole"] = round(
            float(filled.float()[patch_hole].std()), 4
        )
        stats[f"token_layer_{idx}_cosine_hole"] = round(
            float(
                F.cosine_similarity(
                    filled.float()[patch_hole], teacher.float()[patch_hole], dim=-1
                ).mean()
            ),
            4,
        )
        stats[f"token_layer_{idx}_input_l1_hole"] = round(
            float(
                (t_corrupt[idx].float()[patch_hole] - teacher.float()[patch_hole])
                .abs()
                .mean()
            ),
            4,
        )
        stats[f"token_layer_{idx}_input_cosine_hole"] = round(
            float(
                F.cosine_similarity(
                    t_corrupt[idx].float()[patch_hole],
                    teacher.float()[patch_hole],
                    dim=-1,
                ).mean()
            ),
            4,
        )

    names = [
        "Clean target",
        "Highlighted input",
        "Oracle tokens",
        "MAT, oracle hole",
        "MAT, predicted hole",
        "Clean DPT decode",
    ]
    tensors = [rgb, source, oracle, mat["diffuse"], predicted["diffuse"], teacher_rgb]
    canvas = Image.new("RGB", (448 * 3, (448 + 28) * 2))
    draw = ImageDraw.Draw(canvas)
    for index, (name, value) in enumerate(zip(names, tensors)):
        picture = Image.fromarray(
            (value[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(
                "uint8"
            )
        )
        x, y = (index % 3) * 448, (index // 3) * (448 + 28)
        canvas.paste(picture, (x, y + 28))
        draw.text((x + 5, y + 7), name, fill="white")
    output = Path("tmp/mat_diagnosis.png")
    output.parent.mkdir(exist_ok=True)
    canvas.save(output)
    print(json.dumps(stats, indent=2))
    print("panel:", output)


if __name__ == "__main__":
    main()
