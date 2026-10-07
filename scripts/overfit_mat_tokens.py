"""Can the trained MAT recover one small synthetic hole in DINO token space?

Runs on a single COCO image, without a geometry model or data augmentation.
The RGB decoder is evaluated only at the end, so optimization isolates MAT.
"""

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from dotmap import DotMap
from PIL import Image
from torchvision.transforms.functional import to_tensor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utilities.config import _load_config_yaml, create_model_from_config
from utilities.masking import patch_masks
from loss_utils import TokenInpaintLoss
from token_inpainters import TokenInpainter_MATObserved, TokenInpainter_MATResidual


def main():
    os.environ.setdefault("WEIGHTS_DIR", "weights")
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    variant = sys.argv[2] if len(sys.argv) > 2 else "replacement"
    if variant not in ("replacement", "residual", "observed"):
        raise ValueError("variant must be replacement, residual or observed")
    params = _load_config_yaml(Path("config/train_top_mat_probe.yaml"))["parameters"]
    cfg = DotMap({key: val["value"] for key, val in params.items()})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model_from_config(cfg, device, verbose=False)
    checkpoint = torch.load(
        "DATA/results/expert-river-1196/models/full_model_weights.pt",
        map_location="cpu",
        weights_only=False,
        mmap=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    del checkpoint
    model.eval()
    rgb = (
        to_tensor(
            Image.open("DATA/datasets/COCO/val2017/000000000139.jpg")
            .convert("RGB")
            .resize((448, 448))
        )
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
    hole = (source - rgb).abs().amax(1, keepdim=True) > 0.2
    pm, _ = patch_masks(hole, torch.ones_like(hole), 16)
    with torch.no_grad():
        teacher = [x.detach().float() for x in model.extract_tokens(rgb)]
        corrupted = [x.detach().float() for x in model.extract_tokens(source)]
    if variant in ("residual", "observed"):
        cls = (
            TokenInpainter_MATObserved
            if variant == "observed"
            else TokenInpainter_MATResidual
        )
        mat = cls(
            dim=1024,
            depth=14,
            heads=16,
            hidden_dim=256,
            window_sizes=[7] * 5,
            gradient_checkpointing=True,
        ).to(device)
        mat.load_state_dict(model.token_inpaint.state_dict())
        torch.nn.init.zeros_(mat.output_proj.weight)
        torch.nn.init.zeros_(mat.output_proj.bias)
        print(
            f"{variant} MAT: transferred context backbone, reset correction head",
            flush=True,
        )
    else:
        mat = model.token_inpaint
    mat.train()
    objective = TokenInpaintLoss()
    opt = torch.optim.AdamW(mat.parameters(), lr=1e-4)
    for step in range(steps + 1):
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            filled = [mat(x, pm, layer_idx=i) for i, x in enumerate(corrupted)]
        loss = objective([x.float() for x in filled], teacher, pm)
        if step % 25 == 0 or step == steps:
            with torch.no_grad():
                cos = [
                    round(
                        float(F.cosine_similarity(f.float()[pm], t[pm], dim=-1).mean()),
                        3,
                    )
                    for f, t in zip(filled, teacher)
                ]
                l1 = [
                    round(float((f.float()[pm] - t[pm]).abs().mean()), 3)
                    for f, t in zip(filled, teacher)
                ]
                print(
                    "step",
                    step,
                    "loss",
                    round(float(loss), 4),
                    "cos",
                    cos,
                    "l1",
                    l1,
                    flush=True,
                )
        if step == steps:
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mat.parameters(), 1.0)
        opt.step()
    mat.eval()
    with torch.inference_mode():
        pred_tokens = [mat(x, pm, layer_idx=i) for i, x in enumerate(corrupted)]
        pred = model.decoders["diffuse"](pred_tokens)
        oracle = model.decoders["diffuse"](
            [torch.where(pm.unsqueeze(-1), t, x) for t, x in zip(teacher, corrupted)]
        )
        for name, output in (("trained", pred), ("teacher", oracle)):
            mse = ((output.float() - rgb).square() * hole).sum() / (3 * hole.sum())
            print(
                name,
                "in-hole PSNR",
                round(float(-10 * torch.log10(mse)), 3),
                flush=True,
            )


if __name__ == "__main__":
    main()
