"""JEPA features: LoRA latent student, context token loss, block masks, MAT layer embedding (CPU)."""

import types
from unittest.mock import patch

import pytest
import torch
from transformers.models.dinov3_vit.configuration_dinov3_vit import DINOv3ViTConfig
from transformers.models.dinov3_vit.modeling_dinov3_vit import DINOv3ViTModel

import models
from latent_student import LatentStudent, build_latent_student
from loss_utils import TokenInpaintLoss
from losses import UnReflectLoss
from token_inpainters import TokenInpainter_MAT
from utilities.masking import jepa_block_mask

SIZE = 64  # 4x4 patch grid


def _tiny_encoder(selected=(1, 3)):
    """A real models.DINOv3 wrapper around a random 4-block HF DINOv3."""
    torch.manual_seed(0)
    hf_config = DINOv3ViTConfig(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=64,
        patch_size=16,
        image_size=SIZE,
        num_register_tokens=4,
    )
    backbone = DINOv3ViTModel(hf_config).eval()
    processor = types.SimpleNamespace(image_mean=None, image_std=None, size=None)
    with patch.object(models.AutoModel, "from_pretrained", return_value=backbone), patch.object(
        models.AutoImageProcessor, "from_pretrained", return_value=processor
    ):
        return models.DINOv3(
            {
                "model_name": "tiny",
                "image_size": SIZE,
                "return_selected_layers": list(selected),
                "return_last_hidden_state": False,
            }
        )


def _perturb(student, value=0.05):
    with torch.no_grad():
        for adapter in student.adapters.values():
            adapter.up.weight.fill_(value)


def test_student_equals_frozen_encoder_at_init():
    encoder = _tiny_encoder()
    student = LatentStudent(encoder, rank=4, alpha=4)
    assert student.depth == 3  # block 4 never reaches layer 3
    x = encoder.preprocess_image(torch.rand(2, 3, SIZE, SIZE))
    with torch.no_grad():
        base = encoder(x)["selected_hidden_states"]
        mine = student(x)
    assert len(mine) == len(base) == 2
    for a, b in zip(mine, base):
        assert a.shape == b.shape == (2, 16, 32)
        torch.testing.assert_close(a, b)


def test_adapters_only_act_inside_the_student_pass():
    encoder = _tiny_encoder()
    student = LatentStudent(encoder, rank=4, alpha=4)
    x = encoder.preprocess_image(torch.rand(1, 3, SIZE, SIZE))
    with torch.no_grad():
        before = encoder(x)["selected_hidden_states"]
        _perturb(student)
        after = encoder(x)["selected_hidden_states"]
        adapted = student(x)
    for a, b in zip(before, after):
        torch.testing.assert_close(a, b)
    assert not torch.allclose(adapted[-1], after[-1])


@pytest.mark.parametrize("checkpointing", [True, False])
def test_gradients_reach_only_the_adapters(checkpointing):
    encoder = _tiny_encoder()
    for p in encoder.parameters():
        p.requires_grad = False
    student = LatentStudent(encoder, rank=4, alpha=4, gradient_checkpointing=checkpointing)
    _perturb(student)
    x = encoder.preprocess_image(torch.rand(1, 3, SIZE, SIZE))
    sum(t.square().sum() for t in student(x)).backward()
    grads = [a.down.weight.grad for a in student.adapters.values()]
    assert all(g is not None and g.abs().sum() > 0 for g in grads)
    assert all(p.grad is None for p in encoder.parameters())


def test_student_state_dict_holds_only_adapters():
    encoder = _tiny_encoder()
    student = LatentStudent(encoder, rank=4, targets=("q_proj", "up_proj"), blocks=[0, 2])
    keys = set(student.state_dict())
    assert keys == {
        f"adapters.{b}_{t}.{side}.weight"
        for b in (0, 2)
        for t in ("q_proj", "up_proj")
        for side in ("down", "up")
    }
    with pytest.raises(ValueError):
        LatentStudent(encoder, blocks=[3])  # outside the student depth
    assert build_latent_student(encoder, {"enabled": False}) is None


def _tiny_model(student_cfg):
    encoder = _tiny_encoder(selected=(1, 2, 3, 4))
    decoder = lambda channels: {  # noqa: E731
        "feature_dim": 32,
        "reassemble_out_channels": [8] * 4,
        "fusion_hidden_size": 8,
        "output_image_size": [SIZE, SIZE],
        "output_channels": channels,
    }
    with patch.object(models, "DINOv3", type(encoder)):
        return models.UnReflect_Model_TokenInpainter(
            dinov3=encoder,
            decoders={"highlight": decoder(1), "diffuse": decoder(3)},
            token_inpainter_cfg={
                "token_inpainter_class": "TokenInpainter_Prior",
                "token_inpainter_module": "token_inpainters",
                "depth": 1,
                "heads": 4,
                "drop": 0.0,
                "local_prior_kernel": 3,
                "use_layer_embedding": True,
                "num_layers": 4,
            },
            latent_student_cfg=student_cfg,
        ).eval()


def test_model_routes_frozen_tokens_to_detector_and_student_tokens_to_inpainter():
    model = _tiny_model({"enabled": True, "rank": 4})
    assert any(k.startswith("latent_student.adapters.") for k in model.state_dict())
    assert not any(k.startswith("latent_student.") and "dinov3" in k for k in model.state_dict())
    rgb = torch.rand(1, 3, SIZE, SIZE)
    hole = torch.zeros(1, 1, SIZE, SIZE, dtype=torch.bool)
    hole[..., :16, :16] = True
    request = {"rgb": rgb, "inpaint_mask_override": hole}
    with torch.no_grad():
        first = model(dict(request))
        _perturb(model.latent_student)
        second = model(dict(request))
    # Detector reads the frozen tokens; the inpainter input follows the student.
    torch.testing.assert_close(first["highlight"], second["highlight"])
    for a, b in zip(first["tokens_base"], second["tokens_base"]):
        torch.testing.assert_close(a, b)
    for a, b in zip(first["tokens_input"], first["tokens_base"]):
        torch.testing.assert_close(a, b)  # identity at init
    assert not torch.allclose(second["tokens_input"][-1], second["tokens_base"][-1])
    # Teacher extraction is the frozen encoder.
    with torch.no_grad():
        teacher = model(rgb, just_extract_tokens=True)
    for a, b in zip(teacher, second["tokens_base"]):
        torch.testing.assert_close(a, b)


def test_model_without_student_is_unchanged():
    model = _tiny_model(None)
    assert model.latent_student is None
    with torch.no_grad():
        out = model({"rgb": torch.rand(1, 3, SIZE, SIZE)})
    assert "tokens_base" not in out


def test_layer_normalisation_removes_feature_scale():
    torch.manual_seed(0)
    pred = [torch.randn(2, 16, 8)]
    target = [torch.randn(2, 16, 8)]
    mask = torch.ones(2, 16, dtype=torch.bool)
    loss = TokenInpaintLoss(normalize_layers=True)
    small = loss(pred, target, mask)
    large = loss([pred[0] * 10], [target[0] * 10], mask)
    torch.testing.assert_close(small, large)
    raw = TokenInpaintLoss()
    assert raw([pred[0] * 10], [target[0] * 10], mask) > raw(pred, target, mask)


def test_context_token_loss_grades_only_teacher_tokens_outside_the_hole():
    b, n, c = 1, 16, 8
    teacher = [torch.randn(b, n, c)]
    completed = [teacher[0].clone()]
    hole = torch.zeros(b, n, dtype=torch.bool)
    hole[:, :4] = True
    valid = torch.ones(b, n, dtype=torch.bool)
    valid[:, -4:] = False  # unknown dataset highlight: no teacher
    completed[0][:, :4] += 3.0  # wrong in the hole: TokenInpaint, not context
    completed[0][:, -4:] += 3.0  # wrong without a teacher: ignored
    loss = UnReflectLoss(weight_token_context=1.0, weight_seam=0.0)
    image = torch.rand(b, 3, 16, 16)
    pixel = torch.ones(b, 1, 16, 16)
    out = loss(
        {"diffuse": image, "tokens_completed": completed},
        {"diffuse": image, "rgb_highlighted": image, "tokens_teacher": teacher},
        pixel,
        pixel.bool(),
        valid,
        hole,
    )
    assert out["TokenContext"] < 1e-6
    assert out["TokenInpaint"] > 0
    completed[0][:, 6] += 1.0  # a context token with a teacher
    out = loss(
        {"diffuse": image, "tokens_completed": completed},
        {"diffuse": image, "rgb_highlighted": image, "tokens_teacher": teacher},
        pixel,
        pixel.bool(),
        valid,
        hole,
    )
    assert out["TokenContext"] > 0


def test_jepa_block_mask_is_patch_aligned_and_bounded():
    gen = torch.Generator().manual_seed(0)
    mask = jepa_block_mask(
        64, 224, 224, 16, prob=1.0, num_blocks=[1, 4], block_scale=[0.02, 0.08], generator=gen
    )
    assert mask.shape == (64, 1, 224, 224) and mask.dtype == torch.bool
    patches = mask.unflatten(-1, (14, 16)).unflatten(-3, (14, 16))
    per_patch = patches.float().mean(dim=(-3, -1))
    assert torch.all((per_patch == 0) | (per_patch == 1))
    coverage = mask.float().mean(dim=(1, 2, 3))
    assert coverage.min() > 0 and coverage.max() <= 4 * 0.08 + 0.05
    none = jepa_block_mask(8, 64, 64, 16, prob=0.0, generator=gen)
    assert not none.any()


def test_mat_layer_embedding_starts_at_identity():
    torch.manual_seed(0)
    kwargs = dict(dim=16, hidden_dim=16, heads=4, depth=5, drop=0.0)
    plain = TokenInpainter_MAT(**kwargs).eval()
    embedded = TokenInpainter_MAT(**kwargs, use_layer_embedding=True, num_layers=4).eval()
    missing, unexpected = embedded.load_state_dict(plain.state_dict(), strict=False)
    assert missing == ["layer_embed"] and not unexpected
    tokens = torch.randn(1, 56 * 56, 16)
    hole = torch.zeros(1, 56 * 56, dtype=torch.bool)
    hole[:, 20 * 56 + 20 : 20 * 56 + 27] = True
    with torch.no_grad():
        torch.testing.assert_close(embedded(tokens, hole, layer_idx=2), plain(tokens, hole))
        embedded.layer_embed[2].fill_(1.0)
        assert not torch.allclose(embedded(tokens, hole, layer_idx=2), plain(tokens, hole))
        torch.testing.assert_close(embedded(tokens, hole, layer_idx=1), plain(tokens, hole))


def test_block_masks_refuse_inpainters_that_observe_the_hole():
    from utilities.masking import check_jepa_block_masks as _check_jepa_block_masks
    from token_inpainters import TokenInpainter_MATObserved, TokenInpainter_Prior

    cfg = {"JEPA_BLOCK_MASKS": {"ENABLED": True}, "TRAIN_INPAINT_MASK_OVERRIDE": True}
    owner = lambda inp: types.SimpleNamespace(token_inpaint=inp)  # noqa: E731
    prior = TokenInpainter_Prior(dim=16, depth=1, heads=4)
    with pytest.raises(ValueError):
        _check_jepa_block_masks(dict(cfg, INPAINT_FEED_RAW_MASK=False), owner(prior))
    _check_jepa_block_masks(dict(cfg, INPAINT_FEED_RAW_MASK=True), owner(prior))
    observed = TokenInpainter_MATObserved(dim=16, hidden_dim=16, heads=4, depth=5)
    with pytest.raises(ValueError):
        _check_jepa_block_masks(cfg, owner(observed))
    mat = TokenInpainter_MAT(dim=16, hidden_dim=16, heads=4, depth=5)
    _check_jepa_block_masks(cfg, owner(mat))
    with pytest.raises(ValueError):
        _check_jepa_block_masks(dict(cfg, TRAIN_INPAINT_MASK_OVERRIDE=False), owner(mat))
