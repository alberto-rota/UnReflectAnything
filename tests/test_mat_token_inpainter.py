import unittest
from unittest.mock import patch
from pathlib import Path

import torch
from torch import nn

from token_inpainters import (
    SwinTransformerBlock,
    TokenInpainter_MAT,
    TokenInpainter_MATResidual,
    TokenInpainter_MATObserved,
)


class MaskAwareAttentionTests(unittest.TestCase):
    def test_invalid_keys_do_not_affect_valid_queries(self):
        torch.manual_seed(1)
        block = SwinTransformerBlock(
            dim=16, num_heads=4, window_size=4, shift_size=0
        ).eval()
        x = torch.randn(1, 16, 16)  # [B, H*W, C], 4x4 grid
        mask = torch.ones(1, 16, 1)
        hole = torch.zeros(1, 4, 4, dtype=torch.bool)
        hole[:, 1:3, 1:3] = True
        mask[hole.view(1, 16)] = 0
        changed = x.clone()
        changed[hole.view(1, 16)] = 1000
        output, propagated = block(x, (4, 4), mask)
        changed_output, _ = block(changed, (4, 4), mask)
        valid = ~hole.view(16)
        torch.testing.assert_close(output[0, valid], changed_output[0, valid])
        # One window covers the grid, and it contains a valid token.
        self.assertTrue(torch.all(propagated > 0))

    def test_shifted_window_mask_blocks_the_rolled_region(self):
        # A token at (0, 0) and a token at (7, 7) land in the same rolled window
        # when the shift is half of 4. The attention mask must keep the far
        # token from changing the corner query.
        torch.manual_seed(1)
        block = SwinTransformerBlock(
            dim=16, num_heads=4, window_size=4, shift_size=2
        ).eval()
        x = torch.randn(1, 64, 16)  # [B, 8*8, C]
        mask = torch.ones(1, 64, 1)
        output, _ = block(x, (8, 8), mask)
        changed = x.clone()
        changed[:, -1] = 1000
        changed_output, _ = block(changed, (8, 8), mask)
        torch.testing.assert_close(output[:, 0], changed_output[:, 0])

    def test_fully_missing_window_is_finite(self):
        block = SwinTransformerBlock(dim=16, num_heads=4, window_size=4, shift_size=0)
        x = torch.randn(1, 64, 16)
        mask = torch.zeros(1, 64, 1)
        mask[:, 0] = 1
        out, updated = block(x, (8, 8), mask)
        self.assertTrue(torch.isfinite(out).all())
        # The opposite window never sees the single valid token.
        self.assertEqual(float(updated[0, -1]), 0.0)
        self.assertEqual(float(updated[0, 0]), 1.0)


class TokenPipelineTests(unittest.TestCase):
    def test_top_mask_inversion_alone_copies_the_corrupted_hole_in_mat(self):
        model = TokenInpainter_MAT(dim=16, hidden_dim=16, heads=4, depth=5)
        tokens = torch.randn(1, 28 * 28, 16)
        edit_hole = torch.zeros(1, 28 * 28, dtype=torch.bool)
        edit_hole[:, 200:210] = True
        # Literal TOP-style inversion makes the edit hole KNOWN to MAT, whose
        # final output unconditionally copies known input tokens.
        inverted = model(tokens, ~edit_hole)
        torch.testing.assert_close(inverted[edit_hole], tokens[edit_hole])

    def test_observed_mat_uses_hole_tokens_without_editing_context(self):
        torch.manual_seed(23)
        model = TokenInpainter_MATObserved(
            dim=16, hidden_dim=16, heads=4, depth=5
        ).eval()
        tokens = torch.randn(1, 28 * 28, 16)
        hole = torch.zeros(1, 28 * 28, dtype=torch.bool)
        hole.view(1, 28, 28)[:, 8:14, 8:14] = True
        torch.testing.assert_close(model(tokens, hole), tokens)

        # Set a nonzero correction head to inspect what MAT itself conditions
        # on. The direct residual skip is subtracted off below.
        nn.init.normal_(model.output_proj.weight, std=0.01)
        baseline = model(tokens, hole)
        different_hole = tokens.clone()
        different_hole[hole] += torch.randn_like(different_hole[hole])
        from_hole = model(different_hole, hole)
        correction = baseline - tokens
        changed_correction = from_hole - different_hole
        self.assertGreater(
            (correction[hole] - changed_correction[hole]).abs().mean().item(), 1e-4
        )
        different_context = tokens.clone()
        different_context[~hole] += torch.randn_like(different_context[~hole])
        from_context = model(different_context, hole)
        torch.testing.assert_close(
            correction[hole], (from_context - different_context)[hole]
        )
        torch.testing.assert_close(from_hole[~hole], different_hole[~hole])
        torch.testing.assert_close(from_context[~hole], different_context[~hole])

    def test_residual_mat_starts_at_corrupt_input_then_learns_correction(self):
        model = TokenInpainter_MATResidual(
            dim=16, hidden_dim=16, heads=4, depth=5
        ).train()
        tokens = torch.randn(1, 28 * 28, 16)
        hole = torch.zeros(1, 28 * 28, dtype=torch.bool)
        hole.view(1, 28, 28)[:, 7:14, 7:14] = True
        output = model(tokens, hole)
        torch.testing.assert_close(output, tokens)
        target = tokens.clone()
        target[hole] += 0.3
        (output[hole] - target[hole]).square().mean().backward()
        self.assertGreater(model.output_proj.weight.grad.abs().sum().item(), 0)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        optimizer.step()
        updated = model(tokens, hole)
        torch.testing.assert_close(updated[~hole], tokens[~hole])
        self.assertFalse(torch.allclose(updated[hole], tokens[hole]))

    def test_masked_input_cannot_leak_and_empty_full_masks_are_finite(self):
        torch.manual_seed(4)
        for side in (28, 56):
            model = TokenInpainter_MAT(dim=16, hidden_dim=16, heads=4, depth=5).eval()
            tokens = torch.randn(1, side * side, 16)
            hole = torch.zeros(1, side * side, dtype=torch.bool)
            hole.view(1, side, side)[
                :, side // 4 : 3 * side // 4, side // 4 : 3 * side // 4
            ] = True
            changed = tokens.clone()
            changed[hole] = 1000
            torch.testing.assert_close(model(tokens, hole), model(changed, hole))
            visible = torch.zeros_like(hole)
            torch.testing.assert_close(model(tokens, visible), tokens)
            missing = torch.ones_like(hole)
            self.assertTrue(torch.isfinite(model(tokens, missing)).all())
            torch.testing.assert_close(model(tokens, missing), model(changed, missing))

    def test_checkpointed_mat_has_finite_parameter_gradients(self):
        model = TokenInpainter_MAT(
            dim=16, hidden_dim=16, heads=4, depth=5, gradient_checkpointing=True
        ).train()
        tokens = torch.randn(1, 28 * 28, 16)
        hole = torch.zeros(1, 28 * 28, dtype=torch.bool)
        hole[:, : 28 * 14] = True
        model(tokens, hole)[hole].square().mean().backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_training_config_inherits_v2_and_selects_mat(self):
        from utilities.config import _load_config_yaml

        params = _load_config_yaml(Path("config/train_v2.yaml"))["parameters"]
        model = params["MODEL"]["value"]
        self.assertEqual(
            model["TOKEN_INPAINTER"]["TOKEN_INPAINTER_CLASS"], "TokenInpainter_MAT"
        )
        self.assertEqual(
            model["TOKEN_INPAINTER"]["TOKEN_INPAINTER_MODULE"], "token_inpainters"
        )
        self.assertEqual(model["TOKEN_INPAINTER"]["DEPTH"], 14)
        self.assertEqual(
            model["DECODERS"]["diffuse"]["FROM_PRETRAINED"], "diffuse_decoder.pt"
        )
        self.assertEqual(params["INPAINT_MASK_THRESHOLD"]["value"], 0.2)
        self.assertEqual(params["INPAINT_MASK_DILATION"]["value"], 3)
        self.assertFalse(params["INPAINT_SOFT_COMPOSITE"]["value"])
        self.assertTrue(params["INPAINT_FEED_RAW_MASK"]["value"])

    def test_known_tokens_are_copied_and_the_hole_is_not_a_prior(self):
        model = TokenInpainter_MAT(
            dim=32, hidden_dim=32, heads=4, depth=5, drop=0
        ).eval()
        tokens = torch.randn(1, 56 * 56, 32)
        hole = torch.zeros(1, 56 * 56, dtype=torch.bool)
        hole.view(1, 56, 56)[:, 16:40, 16:40] = True
        pred = model(tokens, hole, layer_idx=1)
        torch.testing.assert_close(pred[~hole], tokens[~hole])
        self.assertFalse(torch.allclose(pred[hole], tokens[hole]))
        self.assertGreater(torch.count_nonzero(model.output_proj.weight).item(), 0)

    def test_56_grid_contract_and_backward(self):
        model = TokenInpainter_MAT(dim=32, hidden_dim=32, heads=4, depth=6, drop=0)
        tokens = torch.randn(1, 56 * 56, 32)
        hole = torch.zeros(1, 56 * 56, dtype=torch.bool)
        hole[:, 20 * 56 + 20 : 20 * 56 + 27] = True
        pred = model(tokens, hole, layer_idx=2)
        self.assertEqual(pred.shape, tokens.shape)
        pred[hole].square().mean().backward()
        self.assertIsNotNone(model.output_proj.weight.grad)
        self.assertIsNotNone(model.conv_first.conv.weight.grad)

    def test_large_hole_interior_follows_visible_context(self):
        torch.manual_seed(0)
        model = TokenInpainter_MAT(
            dim=32, hidden_dim=32, heads=4, depth=5, drop=0
        ).eval()
        tokens = torch.randn(1, 56 * 56, 32)
        hole = torch.zeros(1, 56 * 56, dtype=torch.bool)
        grid = hole.view(1, 56, 56)
        grid[:, 8:48, 8:48] = True
        hole = grid.view(1, -1)
        center = 28 * 56 + 28
        first = model(tokens, hole)
        shifted = tokens.clone()
        shifted[:, 0] = 5
        second = model(shifted, hole)
        self.assertFalse(torch.allclose(first[:, center], second[:, center]))

    def test_hole_tokens_follow_visible_context(self):
        torch.manual_seed(0)
        model = TokenInpainter_MAT(
            dim=32, hidden_dim=32, heads=4, depth=5, drop=0
        ).eval()
        tokens = torch.randn(1, 56 * 56, 32)
        hole = torch.zeros(1, 56 * 56, dtype=torch.bool)
        hole[:, 20 * 56 + 20 : 20 * 56 + 27] = True
        first = model(tokens, hole)
        shifted = tokens.clone()
        shifted[:, 20 * 56 + 19] = shifted[:, 20 * 56 + 19] + 5
        second = model(shifted, hole)
        self.assertFalse(torch.allclose(first[hole], second[hole]))

    def test_model_forward_composites_only_holes_and_decodes(self):
        import models

        class FakeEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = {"image_size": 64}
                self.feature_dim = 16

            def preprocess_image(self, rgb):
                return rgb

            def forward(self, rgb):
                pooled = (
                    torch.nn.functional.avg_pool2d(rgb, 16).flatten(2).transpose(1, 2)
                )
                features = torch.nn.functional.pad(pooled, (0, 13))
                return {"selected_hidden_states": [features] * 4}

        with patch.object(models, "DINOv3", FakeEncoder):
            model = models.UnReflect_Model_TokenInpainter(
                dinov3=FakeEncoder(),
                decoders={
                    "highlight": {
                        "feature_dim": 16,
                        "reassemble_out_channels": [8] * 4,
                        "fusion_hidden_size": 8,
                        "output_image_size": [64, 64],
                        "output_channels": 1,
                    },
                    "diffuse": {
                        "feature_dim": 16,
                        "reassemble_out_channels": [8] * 4,
                        "fusion_hidden_size": 8,
                        "output_image_size": [64, 64],
                        "output_channels": 3,
                    },
                },
                token_inpainter_cfg={
                    "token_inpainter_class": "TokenInpainter_MAT",
                    "token_inpainter_module": "token_inpainters",
                    "hidden_dim": 16,
                    "heads": 4,
                    "depth": 5,
                    "drop": 0,
                },
            )
        rgb = torch.rand(1, 3, 64, 64)
        mask = torch.zeros(1, 1, 64, 64)
        mask[:, :, 16:32, 16:32] = 1
        out = model(
            {"rgb": rgb, "inpaint_mask_override": mask, "inpaint_mask_dilation": 1}
        )
        self.assertEqual(out["diffuse"].shape, rgb.shape)
        self.assertEqual(out["highlight"].shape, mask.shape)
        torch.testing.assert_close(out["highlight"], out["highlight_logits"].sigmoid())
        self.assertTrue(out["patch_mask"][0, 0, 1, 1].bool())
        outside = torch.ones_like(mask, dtype=torch.bool)
        outside[:, :, 16:32, 16:32] = False
        torch.testing.assert_close(
            out["diffuse"][outside.expand_as(rgb)], rgb[outside.expand_as(rgb)]
        )

        exact = torch.zeros(1, 1, 64, 64, dtype=torch.bool)
        exact[:, :, 20:21, 20:21] = True
        held = model(
            {
                "rgb": rgb,
                "inpaint_mask_override": exact,
                "inpaint_mask_dilation": 9,
            }
        )
        self.assertEqual(int(held["highlight_mask"].sum().item()), 1)
        visible = ~out["patch_mask"].flatten(1).bool()
        for original, completed in zip(out["tokens_input"], out["tokens_completed"]):
            torch.testing.assert_close(original[visible], completed[visible])
        out["tokens_completed"][0][~visible].sum().backward()
        self.assertIsNotNone(model.token_inpaint.output_proj.weight.grad)

        # An ideal detector must give the same masks/tokens/RGB as training's
        # pre-resolved GT override, including dilation and hard replacement.
        from utilities.masking import inpaint_pixel_mask

        class FixedHighlight(nn.Module):
            def forward(self, _tokens):
                return mask * 0.5

        model.decoders["highlight"] = FixedHighlight()
        model.eval()
        predicted = model({"rgb": rgb, "inpaint_mask_dilation": 3})
        oracle = model(
            {
                "rgb": rgb,
                "inpaint_mask_dilation": 3,
                "inpaint_mask_override": inpaint_pixel_mask(mask * 0.5, 0.2, 3),
            }
        )
        torch.testing.assert_close(predicted["patch_mask"], oracle["patch_mask"])
        torch.testing.assert_close(predicted["diffuse"], oracle["diffuse"])
        selected = predicted["patch_mask"].flatten(1).bool()
        for filled, completed, expected in zip(
            predicted["tokens_inpainted"],
            predicted["tokens_completed"],
            oracle["tokens_completed"],
        ):
            torch.testing.assert_close(completed, expected)
            torch.testing.assert_close(completed[selected], filled[selected])

        # Inference without an explicit feed_raw flag still passes True=hole
        # to a MAT subclass, rather than the legacy Prior's inverted mask.
        residual = TokenInpainter_MATResidual(dim=16, hidden_dim=16, heads=4, depth=5)
        model.token_inpaint = residual
        model.token_inpainter_class_name = "TokenInpainter_MATResidual"
        with patch.object(residual, "forward", wraps=residual.forward) as called:
            residual_output = model({"rgb": rgb, "inpaint_mask_override": exact})
        torch.testing.assert_close(
            called.call_args_list[0].args[1],
            residual_output["patch_mask"].flatten(1).bool(),
        )

    def test_rgb_loss_trains_mat_through_frozen_decoder(self):
        import models
        from losses import UnReflectLoss

        class FakeEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = {"image_size": 64}
                self.feature_dim = 16

            def preprocess_image(self, rgb):
                return rgb

            def forward(self, rgb):
                pooled = (
                    torch.nn.functional.avg_pool2d(rgb, 16).flatten(2).transpose(1, 2)
                )
                features = torch.nn.functional.pad(pooled, (0, 13))
                return {"selected_hidden_states": [features] * 4}

        with patch.object(models, "DINOv3", FakeEncoder):
            model = models.UnReflect_Model_TokenInpainter(
                dinov3=FakeEncoder(),
                decoders={
                    "highlight": {
                        "feature_dim": 16,
                        "reassemble_out_channels": [8] * 4,
                        "fusion_hidden_size": 8,
                        "output_image_size": [64, 64],
                        "output_channels": 1,
                    },
                    "diffuse": {
                        "feature_dim": 16,
                        "reassemble_out_channels": [8] * 4,
                        "fusion_hidden_size": 8,
                        "output_image_size": [64, 64],
                        "output_channels": 3,
                    },
                },
                token_inpainter_cfg={
                    "token_inpainter_class": "TokenInpainter_MAT",
                    "token_inpainter_module": "token_inpainters",
                    "hidden_dim": 16,
                    "heads": 4,
                    "depth": 5,
                    "drop": 0,
                },
                detach_inpainted_tokens_for_decoder=False,
            )
        for parameter in model.decoders["diffuse"].parameters():
            parameter.requires_grad_(False)
        rgb = torch.rand(1, 3, 64, 64)
        hole = torch.zeros(1, 1, 64, 64, dtype=torch.bool)
        hole[..., 16:48, 16:48] = True
        prediction = model({"rgb": rgb, "inpaint_mask_override": hole})
        objective = UnReflectLoss(
            weight_diffuse_inhole=1.0,
            weight_diffuse_loss=0.0,
            weight_highlight_loss=0.0,
            weight_token_inpaint=0.0,
            weight_image_reconstruction=0.0,
        )
        patch_hole = model.patch_size
        from utilities.masking import patch_masks

        pm, pv = patch_masks(hole, torch.ones_like(hole), patch_hole)
        loss = objective(
            prediction,
            {"diffuse": rgb, "rgb_highlighted": rgb},
            torch.ones_like(hole),
            hole,
            pv,
            pm,
        )
        self.assertGreater(loss["DiffuseInHole"].item(), 0)
        loss["total"].backward()
        self.assertGreater(
            model.token_inpaint.output_proj.weight.grad.abs().sum().item(), 0
        )
        self.assertTrue(
            all(p.grad is None for p in model.decoders["diffuse"].parameters())
        )

    def test_soft_glow_keeps_the_original_token(self):
        import models

        class FakeEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = {"image_size": 64}
                self.feature_dim = 16

            def preprocess_image(self, rgb):
                return rgb

            def forward(self, rgb):
                pooled = (
                    torch.nn.functional.avg_pool2d(rgb, 16).flatten(2).transpose(1, 2)
                )
                features = torch.nn.functional.pad(pooled, (0, 13))
                return {"selected_hidden_states": [features] * 4}

        with patch.object(models, "DINOv3", FakeEncoder):
            model = models.UnReflect_Model_TokenInpainter(
                dinov3=FakeEncoder(),
                decoders={
                    "highlight": {
                        "feature_dim": 16,
                        "reassemble_out_channels": [8] * 4,
                        "fusion_hidden_size": 8,
                        "output_image_size": [64, 64],
                        "output_channels": 1,
                    },
                    "diffuse": {
                        "feature_dim": 16,
                        "reassemble_out_channels": [8] * 4,
                        "fusion_hidden_size": 8,
                        "output_image_size": [64, 64],
                        "output_channels": 3,
                    },
                },
                token_inpainter_cfg={
                    "token_inpainter_class": "TokenInpainter_MAT",
                    "token_inpainter_module": "token_inpainters",
                    "hidden_dim": 16,
                    "heads": 4,
                    "depth": 5,
                    "drop": 0,
                },
            )
        rgb = torch.rand(1, 3, 64, 64)
        glow = torch.full((1, 1, 64, 64), 0.25)
        out = model(
            {
                "rgb": rgb,
                "inpaint_mask_override": glow,
                "inpaint_mask_dilation": 1,
                "inpaint_mask_threshold": 0.2,
                "inpaint_soft_composite": True,
            }
        )
        # (0.25 - 0.2) / 0.8 = 0.0625. The completed token stays near the original.
        blend = (0.25 - 0.2) / (1.0 - 0.2)
        for original, filled, completed in zip(
            out["tokens_input"], out["tokens_inpainted"], out["tokens_completed"]
        ):
            expected = blend * filled + (1.0 - blend) * original  # [1, N, C]
            torch.testing.assert_close(completed, expected)

    def _feather_model(self, feather):
        import models

        class FakeEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.config = {"image_size": 64}
                self.feature_dim = 16

            def preprocess_image(self, rgb):
                return rgb

            def forward(self, rgb):
                pooled = (
                    torch.nn.functional.avg_pool2d(rgb, 16).flatten(2).transpose(1, 2)
                )
                features = torch.nn.functional.pad(pooled, (0, 13))
                return {"selected_hidden_states": [features] * 4}

        dec = lambda ch: {
            "feature_dim": 16,
            "reassemble_out_channels": [8] * 4,
            "fusion_hidden_size": 8,
            "output_image_size": [64, 64],
            "output_channels": ch,
        }
        with patch.object(models, "DINOv3", FakeEncoder):
            return models.UnReflect_Model_TokenInpainter(
                dinov3=FakeEncoder(),
                decoders={"highlight": dec(1), "diffuse": dec(3)},
                token_inpainter_cfg={
                    "token_inpainter_class": "TokenInpainter_MAT",
                    "token_inpainter_module": "token_inpainters",
                    "hidden_dim": 16,
                    "heads": 4,
                    "depth": 5,
                    "drop": 0,
                },
                inpaint_composite_feather=feather,
            ).eval()

    def _feather_forward(self, model):
        torch.manual_seed(0)
        rgb = torch.rand(1, 3, 64, 64)
        hole = torch.zeros(1, 1, 64, 64)
        hole[..., 24:40, 24:40] = 1.0
        with torch.no_grad():
            out = model(
                {
                    "rgb": rgb,
                    "inpaint_mask_override": hole,
                    "inpaint_mask_dilation": 1,
                    "inpaint_mask_threshold": 0.2,
                }
            )
        return rgb, hole.bool(), out

    def test_composite_feather_ramps_outside_the_hole_only(self):
        rgb, hole, out = self._feather_forward(self._feather_model(3))
        weight = out["composite_weight"]
        # Interior fully replaced; a 3 px ring blends; everything beyond is the source.
        self.assertTrue(torch.all(weight[hole] == 1.0))
        ring = torch.zeros_like(hole)
        ring[..., 21:43, 21:43] = True
        ring &= ~hole
        self.assertTrue(torch.all((weight[ring] > 0) & (weight[ring] < 1)))
        far = ~torch.zeros_like(hole)
        far[..., 21:43, 21:43] = False
        self.assertTrue(torch.all(weight[far] == 0))
        torch.testing.assert_close(
            out["diffuse"][far.expand_as(rgb)], rgb[far.expand_as(rgb)]
        )
        # Weight falls off monotonically away from the hole edge.
        row = weight[0, 0, 32, 18:25]
        self.assertTrue(torch.all(row[1:] >= row[:-1]))

    def test_composite_without_feather_is_hard(self):
        rgb, hole, out = self._feather_forward(self._feather_model(0))
        self.assertNotIn("composite_weight", out)
        outside = (~hole).expand_as(rgb)
        torch.testing.assert_close(out["diffuse"][outside], rgb[outside])

    def test_supervision_hole_follows_rgb_change(self):
        from losses import UnReflectLoss
        from loss_utils import specular_inpaint_targets

        clean = torch.zeros(1, 3, 8, 8)
        highlighted = clean.clone()
        highlighted[:, :, 2:4, 2:4] = 1
        highlighted[:, :, 0, 0] = 0.1
        dataset = torch.zeros(1, 1, 8, 8)
        dataset[:, :, 6, 6] = 1
        supervision = torch.ones(1, 1, 8, 8)
        supervision[:, :, 6, 6] = 0
        target, hole = specular_inpaint_targets(
            clean, highlighted, dataset, supervision, 0.2
        )
        self.assertEqual(tuple(target.shape), (1, 1, 8, 8))
        self.assertTrue(hole[0, 0, 2, 2].item())
        self.assertFalse(hole[0, 0, 0, 0].item())
        # Real highlights are holes too; only their supervision is excluded.
        self.assertTrue(hole[0, 0, 6, 6].item())
        self.assertEqual(target[0, 0, 2, 2].item(), 1.0)
        self.assertEqual(target[0, 0, 6, 6].item(), 1.0)
        self.assertAlmostEqual(target[0, 0, 0, 0].item(), 0.1)

        wide = clean.clone()
        wide = wide + 0.5
        wide[:, :, 1:3, 1:3] = 1
        wide_target, wide_hole = specular_inpaint_targets(
            clean, wide, dataset, supervision, 0.2
        )
        # Never discard labels while leaving synthetic corruption in the input.
        self.assertEqual(int(wide_hole.sum().item()), 64)
        self.assertTrue(bool(wide_target[0, 0, 1:3, 1:3].eq(1).all()))

        pred = torch.zeros(1, 1, 8, 8)
        pred[:, :, 6, 6] = 1
        loss_fn = UnReflectLoss(
            weight_highlight_loss=1.0,
            weight_highlight_false_positive=1.0,
            highlight_fp_threshold=0.2,
            highlight_fp_dilation=1,
            weight_token_inpaint=0.0,
            weight_specular_loss=0.0,
            weight_diffuse_loss=0.0,
            weight_image_reconstruction=0.0,
        )
        dummy = torch.zeros(1, 1, dtype=torch.bool)
        losses = loss_fn(
            {"highlight": pred},
            {"highlight": target},
            supervision,
            hole,
            dummy,
            dummy,
        )
        self.assertEqual(float(losses["HighlightFalsePositive"]), 0.0)


if __name__ == "__main__":
    unittest.main()
