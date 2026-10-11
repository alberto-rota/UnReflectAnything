import torch
import torch.nn.functional as F

from models import ContextCopyAttention, MaskMultiScaleRefiner, guided_radiance
from utilities.engine_visualization import core_zoom_panel
from utilities.texture_losses import TextureLoss, texture_ratio


def _stripes(h=96, w=96, period=6):
    x = torch.arange(w).float()
    row = 0.5 + 0.3 * torch.sin(2 * torch.pi * x / period)
    return row.view(1, 1, 1, w).expand(1, 3, h, w).clone()


def _core(h=96, w=96, y0=32, y1=64, x0=32, x1=64):
    m = torch.zeros(1, 1, h, w)
    m[..., y0:y1, x0:x1] = 1.0
    return m


def test_context_attention_starts_as_identity_and_only_writes_the_hole():
    torch.manual_seed(0)
    block = ContextCopyAttention(16, heads=2, head_dim=8)
    feats = torch.randn(2, 16, 12, 12)
    hole = torch.zeros(2, 1, 12, 12)
    hole[:, :, 4:8, 4:8] = 1.0
    assert torch.equal(block(feats, hole), feats)  # zero-initialised output
    torch.nn.init.normal_(block.to_out.weight)
    out = block(feats, hole)
    changed = (out - feats).abs().sum(1, keepdim=True) > 0
    assert changed[hole > 0.5].all()
    assert not changed[hole < 0.5].any()


def test_context_attention_copies_values_from_visible_positions():
    # One visible value everywhere outside the hole: any attention mix of it is it.
    block = ContextCopyAttention(4, heads=1, head_dim=4)
    with torch.no_grad():
        block.to_v.weight.copy_(torch.eye(4))
        block.to_v.bias.zero_()
        block.to_out.weight.copy_(torch.eye(4))
    feats = torch.zeros(1, 4, 8, 8)
    feats[:, 0] = 1.0  # constant channel 0 outside the hole
    hole = torch.zeros(1, 1, 8, 8)
    hole[..., 2:5, 2:5] = 1.0
    feats[..., 2:5, 2:5] = 0.0
    normed = block.norm(feats)[0, :, 0, 0]  # what a visible position carries
    out = block(feats, hole)
    assert torch.allclose(out[0, :, 3, 3], normed, atol=1e-5)


def test_refiner_with_context_attention_matches_plain_refiner_at_init():
    torch.manual_seed(0)
    plain = MaskMultiScaleRefiner(channels=8, depth=1)
    torch.manual_seed(0)
    copy = MaskMultiScaleRefiner(
        channels=8, depth=1, context_attention={"heads": 2, "head_dim": 8}
    )
    copy.load_state_dict(plain.state_dict(), strict=False)
    for module in (plain.head, copy.head):  # non-zero head so the output is not trivially 0
        torch.nn.init.normal_(module.weight, std=0.1)
    copy.head.load_state_dict(plain.head.state_dict())
    src, coarse = torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32)
    mask = _core(32, 32, 8, 24, 8, 24)
    assert torch.allclose(plain(src, coarse, mask), copy(src, coarse, mask), atol=1e-6)


def test_guided_radiance_keeps_constant_radiance_and_removes_unseen_ripple():
    x = torch.full((1, 3, 32, 32), 0.4)
    flat = torch.full((1, 3, 32, 32), 0.2)
    assert torch.allclose(guided_radiance(x, flat, 4, 1e-4), flat, atol=1e-5)
    # Ripple in the radiance over an input that has none is smoothed away ...
    torch.manual_seed(0)
    noisy = flat + 0.05 * torch.randn_like(flat)
    assert (guided_radiance(x, noisy, 4, 1e-4) - flat).abs().mean() < 0.3 * (noisy - flat).abs().mean()
    # ... while a radiance edge that the input shares is kept.
    x[..., 12:20, 12:20] = 0.9
    square = (x - 0.4).clamp_min(0)
    assert (guided_radiance(x, square, 4, 1e-4) - square).abs().max() < 0.02


def test_texture_ratio_is_one_for_the_target_and_low_for_a_flat_fill():
    target = _stripes()
    core = _core()
    assert abs(texture_ratio(target, target, core) - 1.0) < 1e-5
    flat = target.clone()
    flat[..., 32:64, 32:64] = 0.5
    assert texture_ratio(flat, target, core) < 0.15  # only the blurred core rim
    assert texture_ratio(target, target, torch.zeros_like(core)) is None


def test_texture_loss_prefers_continued_texture_over_a_flat_blob():
    torch.manual_seed(0)
    loss = TextureLoss(ring=12, ring_gap=4, min_core=16)
    target = _stripes()
    weight = _core()
    flat = target.clone()
    flat[..., 32:64, 32:64] = 0.5
    good = loss(target, weight, target)
    bad = loss(flat, weight, target)
    for key in ("TexturePerceptual", "TextureGram", "TextureContinuation"):
        assert bad[key] > good[key] + 1e-3, key
    assert good["TexturePerceptual"] < 1e-4
    # Continuation needs no clean target.
    free = loss(flat, weight, None)
    assert free["TexturePerceptual"] == 0 and free["TextureContinuation"] > 0
    # Gradients reach the prediction inside the core.
    pred = flat.clone().requires_grad_(True)
    total = sum(loss(pred, weight, target).values())
    total.backward()
    assert pred.grad[..., 32:64, 32:64].abs().sum() > 0


def test_texture_loss_is_zero_without_a_core():
    loss = TextureLoss()
    out = loss(torch.rand(2, 3, 64, 64), torch.zeros(2, 1, 64, 64), torch.rand(2, 3, 64, 64))
    assert all(float(v) == 0.0 for v in out.values())
    assert not any(k.startswith("_vgg") for k in loss.state_dict())


def test_core_zoom_panel_crops_the_largest_core():
    source = torch.rand(1, 3, 128, 128)
    weight = torch.zeros(1, 1, 128, 128)
    weight[..., 10:14, 10:14] = 1.0  # small
    weight[..., 60:100, 50:90] = 1.0  # largest
    panel = core_zoom_panel(
        {"rgb_highlighted": source, "diffuse": source},
        {"inpaint_weight": weight, "diffuse": source},
        tile=64,
    )
    assert panel.shape == (3, 64, 256)
    assert panel[:, :, 192:].mean() > 0.1  # weight tile shows the core
    assert core_zoom_panel({"rgb_highlighted": source}, {"inpaint_weight": weight * 0, "diffuse": source}) is None


def test_context_attention_runs_under_bf16_autocast():
    block = ContextCopyAttention(16, heads=2, head_dim=8)
    torch.nn.init.normal_(block.to_out.weight)
    feats = torch.randn(1, 16, 8, 8)
    hole = torch.zeros(1, 1, 8, 8)
    hole[..., 2:5, 2:5] = 1.0
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = block(feats, hole)
    assert out.shape == feats.shape and torch.isfinite(out).all()


def test_texture_loss_downsamples_large_crops():
    loss = TextureLoss(ring=8, ring_gap=2, min_core=16, max_side=48)
    target = _stripes(128, 128, period=8)
    weight = _core(128, 128, 20, 108, 20, 108)
    flat = target.clone()
    flat[..., 20:108, 20:108] = 0.5
    out = loss(flat, weight, target)
    assert all(torch.isfinite(v) for v in out.values())
    assert out["TextureGram"] > loss(target, weight, target)["TextureGram"]


def test_copy_head_trains_queries_and_keys_through_a_zero_output():
    torch.manual_seed(0)
    block = ContextCopyAttention(16, heads=2, head_dim=8, copy_rgb_scale=4)
    feats = torch.randn(1, 16, 8, 8)
    hole = torch.zeros(1, 1, 8, 8)
    hole[..., 2:5, 2:5] = 1.0
    out, (rgb, mask) = block(feats, hole, return_copy=True)
    assert torch.equal(out, feats)  # zero output projection: features untouched
    assert rgb.shape == (1, 3, 32, 32) and mask.shape == (1, 1, 32, 32)
    assert mask[..., 8:20, 8:20].eq(1).all() and mask.sum() == 144
    assert (rgb * (1 - mask)).abs().sum() == 0
    (rgb * mask).mean().backward()
    for layer in (block.to_q, block.to_k, block.to_v, block.to_rgb):
        assert layer.weight.grad.abs().sum() > 0
    assert block(feats, hole) is not None  # plain call still returns features only


def test_refiner_returns_the_copy_at_input_size():
    torch.manual_seed(0)
    refiner = MaskMultiScaleRefiner(
        channels=8, depth=1, context_attention={"heads": 2, "head_dim": 8, "copy_head": True}
    )
    src, coarse = torch.rand(1, 3, 30, 30), torch.rand(1, 3, 30, 30)
    mask = _core(30, 30, 8, 24, 8, 24)
    residual, aux = refiner(src, coarse, mask, return_aux=True)
    assert residual.shape == (1, 3, 30, 30)
    assert aux["context_copy"].shape == (1, 3, 30, 30)
    assert aux["context_copy_mask"].shape == (1, 1, 30, 30)
    assert aux["context_copy_mask"].sum() > 0
    assert torch.equal(refiner(src, coarse, mask), residual)


def test_context_attention_lr_gets_its_own_param_group():
    from dotmap import DotMap

    from utilities.engine_initializers import optimizers

    model = torch.nn.Module()
    model.pixel_refiner = MaskMultiScaleRefiner(
        channels=8, depth=1, context_attention={"heads": 2, "head_dim": 8, "copy_head": True}
    )

    def config(attention_lr):
        return DotMap(
            {
                "OPTIMIZER_BOOTSTRAP_NAME": "AdamW",
                "WEIGHT_DECAY": 0.0,
                "MODEL": {
                    "RGB_ENCODER": {"RGB_ENCODER_LR": 0.0},
                    "TOKEN_INPAINTER": {"TOKEN_INPAINTER_LR": 0.0},
                    "PIXEL_REFINER": {
                        "ENABLED": True,
                        "LR": 1e-4,
                        "CONTEXT_ATTENTION": {"ENABLED": True, "LR": attention_lr},
                    },
                    "DECODERS": {},
                },
            }
        )

    groups = optimizers(model, config(1e-3))["optimizer"].param_groups
    assert [g["lr"] for g in groups] == [1e-4, 1e-3]
    attention = set(map(id, model.pixel_refiner.context_attention.parameters()))
    assert {id(p) for p in groups[1]["params"]} == attention
    assert not attention & {id(p) for p in groups[0]["params"]}
    groups = optimizers(model, config(None))["optimizer"].param_groups
    assert len(groups) == 1  # no LR: the attention trains with the refiner


def test_top_k_copy_matches_full_attention_and_commits_at_one():
    torch.manual_seed(0)
    block = ContextCopyAttention(16, heads=2, head_dim=8, copy_rgb_scale=2)
    torch.nn.init.normal_(block.to_out.weight)
    feats = torch.randn(1, 16, 8, 8)
    hole = torch.zeros(1, 1, 8, 8)
    hole[..., 2:5, 2:5] = 1.0
    soft, (soft_rgb, _) = block(feats, hole, return_copy=True)
    block.top_k = 64 - 9  # every visible key: same as the full softmax
    full, (full_rgb, _) = block(feats, hole, return_copy=True)
    assert torch.allclose(soft, full, atol=1e-5) and torch.allclose(soft_rgb, full_rgb, atol=1e-5)
    # top-1: each head copies exactly one visible value.
    q = torch.randn(1, 2, 5, 8)
    k, v = torch.randn(1, 2, 7, 8), torch.randn(1, 2, 7, 8)
    block.top_k = 1
    out = block._top_k_attention(q, k, v, chunk=2)
    best = (q @ k.transpose(-1, -2)).argmax(-1)  # [1, 2, 5]
    assert torch.allclose(out, torch.gather(v, 2, best[..., None].expand(-1, -1, -1, 8)))
