import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from loss_utils import (
    MaskedL1Loss,
    SSIMLoss,
    TokenInpaintLoss,
    paired_specular_targets,
    specular_inpaint_targets,
)
from utilities.masking import inpaint_pixel_mask, patch_masks


class SupervisionMaskTests(unittest.TestCase):
    def test_renderer_composition_and_dataset_exclusion_on_both_paths(self):
        from highlight_render import HighlightRender

        # Exercise the real renderer with supplied geometry, no MoGe download.
        render = HighlightRender.__new__(HighlightRender)
        torch.nn.Module.__init__(render)
        render.n_rel, render.F0 = 1.5, 0.4
        rgb = torch.full((1, 3, 32, 32), 0.2)
        rgb[..., 10, 10] = 0.9301  # Just above threshold, soft score < 0.01.
        original = rgb.clone()
        depth = torch.ones(1, 1, 32, 32)
        normals = torch.zeros_like(rgb)
        normals[:, 2] = -1
        intrinsic = torch.tensor(
            [[[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]]]
        )
        with patch.object(
            render, "compute_geometry", return_value=(depth, normals, intrinsic)
        ):
            result = render(
                rgb,
                light_pos=torch.tensor([[0.0, 0.0, -1.0]]),
                surface_roughness=8,
                intensity=1.5,
                composite_mode="over",
                return_dataset_highlights=True,
                dataset_highlight_threshold=0.93,
                dataset_highlight_dilation=3,
                dataset_highlight_use_luminance=False,
            )
        alpha = (1.5 * result["highlight"]).clamp(0, 1)
        self.assertGreater(alpha.max().item(), 0)
        torch.testing.assert_close(result["rgb_highlighted"], rgb * (1 - alpha) + alpha)
        torch.testing.assert_close(rgb, original)
        valid = result["pixel_supervision_mask"]
        self.assertEqual((valid == 0).sum().item(), 9)
        self.assertEqual(valid[..., 0, 0].item(), 1)
        clean = render(
            rgb,
            intensity=0,
            return_dataset_highlights=True,
            dataset_highlight_threshold=0.93,
            dataset_highlight_dilation=3,
            dataset_highlight_use_luminance=False,
        )
        torch.testing.assert_close(clean["pixel_supervision_mask"], valid)
        torch.testing.assert_close(clean["rgb_highlighted"], rgb)

    def test_mixed_patch_is_hidden_but_has_no_teacher(self):
        synthetic = torch.zeros(1, 1, 32, 32)
        synthetic[..., 1, 1] = 1
        synthetic[..., 1, 20] = 1
        dataset = torch.zeros_like(synthetic)
        dataset[..., 10, 10] = 1  # Same patch, different pixel than synthetic.
        valid = dataset == 0
        rgb = torch.zeros(1, 3, 32, 32)
        target, hole = specular_inpaint_targets(
            rgb, rgb, dataset, valid, 0.1, synthetic_highlight=synthetic
        )
        holes, teachers = patch_masks(hole, valid, 16)
        self.assertEqual(holes.tolist(), [[True, True, False, False]])
        self.assertEqual((holes & teachers).tolist(), [[False, True, False, False]])
        self.assertTrue(hole[..., 10, 10].item())

    def test_dilated_exclusion_invalidates_entire_boundary_patch(self):
        hole = torch.ones(1, 1, 32, 32, dtype=torch.bool)
        dataset = torch.zeros_like(hole, dtype=torch.float)
        dataset[..., 15, 15] = 1
        valid = ~inpaint_pixel_mask(dataset, 0.0, 3)
        _, teachers = patch_masks(hole, valid, 16)
        self.assertFalse(teachers.any())  # Exclusion touches all four patches.

    def test_render_map_does_not_depend_on_underlying_brightness(self):
        clean = torch.full((2, 3, 16, 16), 0.85)
        clean[0] = 0.0
        synthetic = torch.full((2, 1, 16, 16), 0.4)
        alpha = (1.5 * synthetic).clamp(0, 1)
        highlighted = clean * (1 - alpha) + alpha
        target, hole = specular_inpaint_targets(
            clean,
            highlighted,
            torch.zeros_like(synthetic),
            torch.ones_like(synthetic),
            0.1,
            synthetic_highlight=synthetic,
        )
        torch.testing.assert_close(target, synthetic)
        self.assertTrue(hole.all())  # Bright RGB changes <0.1 but has the same lobe.

    def test_rgb_change_score_keeps_small_changes_as_visible_context(self):
        clean = torch.empty(2, 3, 32, 32)
        clean[0].fill_(0.0)
        clean[1].fill_(0.9)
        synthetic = torch.zeros(2, 1, 32, 32)
        synthetic[..., 4:20, 4:20] = 0.5
        highlighted = clean * (1 - synthetic) + synthetic
        dataset = torch.zeros_like(synthetic)
        dataset[..., 25, 25] = 0.5
        valid = torch.ones_like(synthetic)
        valid[..., 25, 25] = 0
        target, hole = specular_inpaint_targets(
            clean,
            highlighted,
            dataset,
            valid,
            0.2,
            synthetic_highlight=synthetic,
            synthetic_score_mode="rgb_change",
        )
        self.assertAlmostEqual(target[0, 0, 10, 10].item(), 0.5)
        self.assertAlmostEqual(target[1, 0, 10, 10].item(), 0.05, places=5)
        self.assertTrue(hole[0, 0, 10, 10])
        self.assertFalse(hole[1, 0, 10, 10])
        self.assertTrue(hole[:, 0, 25, 25].all())  # Real cores still hidden.
        self.assertEqual(hole[..., 0, 0].sum().item(), 0)
        patch_hole, patch_valid = patch_masks(hole, valid, 16)
        self.assertFalse((patch_hole & patch_valid)[:, -1].any())
        torch.testing.assert_close(hole, inpaint_pixel_mask(target, 0.2, 1))

    def test_unknown_dataset_highlights_are_not_repair_targets(self):
        clean = torch.full((1, 3, 32, 32), 0.2)
        clean[..., 3:10, 3:10] = 1.0  # Bright object or existing highlight.
        highlighted = clean.clone()
        highlighted[..., 19:24, 19:24] = 0.9
        real = torch.zeros(1, 1, 32, 32)
        real[..., 3:10, 3:10] = 1
        valid = real == 0
        target, hole = specular_inpaint_targets(
            clean,
            highlighted,
            real,
            valid,
            0.2,
            synthetic_score_mode="rgb_change",
            include_dataset_highlights=False,
        )
        self.assertFalse(bool(hole[..., 3:10, 3:10].any()))
        self.assertEqual(float(target[..., 3:10, 3:10].sum()), 0)
        self.assertTrue(bool(hole[..., 19:24, 19:24].all()))
        patch_hole, patch_valid = patch_masks(hole, valid, 16)
        self.assertTrue(bool((patch_hole & patch_valid)[0, 3]))

    def test_unknown_bright_pixels_have_zero_detector_loss_gradient(self):
        from losses import UnReflectLoss

        logits = torch.zeros(1, 1, 16, 16, requires_grad=True)
        gt = torch.zeros_like(logits)
        gt[..., 10:12, 10:12] = 0.8
        valid = torch.ones_like(logits)
        valid[..., 2:8, 2:8] = 0
        loss = UnReflectLoss(
            weight_highlight_loss=1.0,
            hlreg_use_logits_bce=True,
            hlreg_mask_dataset_highlights=True,
            hlreg_w_dice=0,
            weight_token_inpaint=0,
            weight_image_reconstruction=0,
        )(
            {"highlight": logits.sigmoid(), "highlight_logits": logits},
            {"highlight": gt},
            valid,
            gt.bool(),
            torch.zeros(1, 1, dtype=torch.bool),
            torch.zeros(1, 1, dtype=torch.bool),
        )["total"]
        loss.backward()
        self.assertEqual(float(logits.grad[..., 2:8, 2:8].abs().sum()), 0)
        self.assertGreater(float(logits.grad[..., 10:12, 10:12].abs().sum()), 0)

    def test_supervision_and_inference_apply_identical_dilation(self):
        synthetic = torch.zeros(1, 1, 32, 32)
        synthetic[..., 15, 15] = 0.8
        rgb = torch.zeros(1, 3, 32, 32)
        target, hole = specular_inpaint_targets(
            rgb,
            rgb,
            synthetic * 0,
            torch.ones_like(synthetic),
            0.1,
            synthetic_highlight=synthetic,
            dilation=3,
        )
        torch.testing.assert_close(hole, inpaint_pixel_mask(target, 0.1, 3))
        self.assertEqual(hole.sum().item(), 9)
        torch.testing.assert_close(inpaint_pixel_mask(hole, 0.1, 9), hole)

    def test_token_loss_gradient_only_on_valid_holes(self):
        pred = torch.randn(1, 4, 8, requires_grad=True)
        teacher = torch.randn_like(pred)
        valid_hole = torch.tensor([[False, True, False, False]])
        fn = TokenInpaintLoss()
        loss = fn([pred], [teacher], valid_hole)
        modified = teacher.clone()
        modified[~valid_hole] = 1000
        torch.testing.assert_close(loss, fn([pred], [modified], valid_hole))
        loss.backward()
        self.assertEqual(pred.grad[~valid_hole].abs().sum().item(), 0)
        self.assertGreater(pred.grad[valid_hole].abs().sum().item(), 0)

    def test_empty_token_loss_supports_backward(self):
        pred = torch.randn(1, 4, 8, requires_grad=True)
        loss = TokenInpaintLoss()(
            [pred], [torch.randn_like(pred)], torch.zeros(1, 4, dtype=torch.bool)
        )
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertEqual(pred.grad.abs().sum().item(), 0)

    def test_rgb_losses_ignore_existing_highlights(self):
        pred = torch.rand(1, 3, 32, 32, requires_grad=True)
        target = torch.rand_like(pred)
        valid = torch.ones(1, 1, 32, 32)
        valid[..., 8:24, 8:24] = 0
        altered = target.clone()
        altered[..., 8:24, 8:24] = 1000
        for fn in (MaskedL1Loss(), SSIMLoss()):
            torch.testing.assert_close(
                fn(pred, target, valid), fn(pred, altered, valid)
            )
        loss = MaskedL1Loss()(pred, target, valid) + 1 - SSIMLoss()(pred, target, valid)
        loss.backward()
        self.assertEqual(pred.grad[..., 8:24, 8:24].abs().sum().item(), 0)

    def test_validation_metrics_exclude_unknown_real_highlight_targets(self):
        from utilities.engine_helpers import compute_eval_metrics

        pred = torch.zeros(1, 3, 32, 32)
        gt = torch.zeros_like(pred)
        valid = torch.ones(1, 1, 32, 32)
        hole = torch.zeros_like(valid)
        hole[..., 8:24, 8:24] = 1
        valid[..., 8:16, 8:16] = 0  # Unknown existing highlights.
        pred[..., 16:24, 16:24] = 0.1  # Valid synthetic error remains visible.
        first = compute_eval_metrics(
            {"diffuse": pred}, {"diffuse": gt}, "Validation", valid, hole
        )
        gt[..., 8:16, 8:16] = 1.0
        second = compute_eval_metrics(
            {"diffuse": pred}, {"diffuse": gt}, "Validation", valid, hole
        )
        for key in ("PSNR/diffuse", "MSE/diffuse", "MSE/diffuse_inmask"):
            self.assertIn(key, first)
            self.assertAlmostEqual(first[key], second[key], places=5)
        self.assertGreater(first["MSE/diffuse_inmask"], 0)

    def test_logit_bce_recovers_gradient_after_sigmoid_saturation(self):
        from losses import UnReflectLoss

        logits = torch.full((1, 1, 16, 16), -126.0, requires_grad=True)
        target = torch.zeros_like(logits)
        target[..., 4:12, 4:12] = 0.8
        fn = UnReflectLoss(
            weight_highlight_loss=1.0,
            hlreg_use_logits_bce=True,
            hlreg_w_dice=0.0,
            weight_token_inpaint=0.0,
            weight_image_reconstruction=0.0,
        )
        mask = torch.ones_like(logits)
        empty = torch.zeros(1, 1, dtype=torch.bool)
        losses = fn(
            {"highlight": torch.sigmoid(logits), "highlight_logits": logits},
            {"highlight": target},
            mask,
            mask.bool(),
            empty,
            empty,
        )
        losses["total"].backward()
        self.assertGreater(logits.grad[..., 4:12, 4:12].abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[..., 0, 0].item(), 0.0)

    def test_top_render_recipe_and_clean_batch_keep_real_exclusions(self):
        from dotmap import DotMap
        from utilities.config import _load_config_yaml
        from utilities.highlight_schedule import build_render_kwargs

        params = _load_config_yaml(Path("config/train_top_mat.yaml"))["parameters"]
        self.assertEqual(params["SYNTHETIC_MASK_SCORE"]["value"], "rgb_change")
        self.assertFalse(params["TRAIN_DATASET_HIGHLIGHTS_AS_HOLES"]["value"])
        self.assertTrue(params["HLREG_MASK_DATASET_HIGHLIGHTS"]["value"])
        self.assertEqual(params["INPAINT_MASK_THRESHOLD"]["value"], 0.2)
        self.assertEqual(
            params["MODEL"]["value"]["TOKEN_INPAINTER"]["TOKEN_INPAINTER_CLASS"],
            "TokenInpainter_MATResidual",
        )
        self.assertTrue(params["HLREG_USE_LOGITS_BCE"]["value"])
        head = params["MODEL"]["value"]["DECODERS"]["highlight"]
        self.assertEqual(head["DECODER_LR"], 5e-5)
        self.assertEqual(head["NUM_FUSION_BLOCKS_TRAINABLE"], 0)
        self.assertTrue(head["TRAIN_RGB_HEAD"])
        self.assertFalse(
            params["MODEL"]["value"]["DETACH_INPAINTED_TOKENS_FOR_DECODER"]
        )
        self.assertGreater(params["WEIGHT_DIFFUSE_INHOLE"]["value"], 0)
        config = DotMap({k: v["value"] for k, v in params.items()})
        train, _, _ = build_render_kwargs(config, 0, True, 0)
        val, _, _ = build_render_kwargs(config, 0, False, 0)
        for kwargs in (train, val):
            self.assertEqual(kwargs["surface_roughness"], 8)
            self.assertEqual(kwargs["intensity"], 1.5)
            self.assertEqual(kwargs["composite_mode"], "over")
            self.assertEqual(kwargs["highlight_density"], 0)
            self.assertEqual(kwargs["highlight_falloff"], 0.55)
            self.assertEqual(kwargs["num_lights"], 1)
            self.assertEqual(kwargs["bloom_strength"], 0)
            self.assertEqual(kwargs["light_color_jitter"], 0)
            self.assertEqual(kwargs.get("large_highlight_prob", 0), 0)
        config.TRAIN_CLEAN_PROBABILITY = 1.0
        clean, _, _ = build_render_kwargs(config, 0, True, 0)
        self.assertEqual(clean["intensity"], 0)
        self.assertTrue(clean["return_dataset_highlights"])
        self.assertEqual(clean["dataset_highlight_threshold"], 0.93)


    def test_paired_targets_hole_specular_and_skip_non_diffuse(self):
        diffuse = torch.full((1, 3, 32, 32), 0.4)
        rgb = diffuse.clone()
        rgb[..., 4:8, 4:8] = 0.9  # Highlight on a diffuse surface.
        diffuse[..., 20:28, 20:28] = 0.0  # Window: no diffuse base.
        rgb[..., 20:28, 20:28] = 0.8
        clean, score, hole, valid = paired_specular_targets(
            rgb, diffuse, inpaint_threshold=0.2, dilation=1, non_diffuse_dilation=3
        )
        self.assertTrue(hole[..., 4:8, 4:8].all())
        torch.testing.assert_close(clean[..., 4:8, 4:8], diffuse[..., 4:8, 4:8])
        self.assertFalse(valid[..., 19:29, 19:29].any())
        self.assertFalse(hole[..., 19:29, 19:29].any())
        torch.testing.assert_close(clean[..., 20:28, 20:28], rgb[..., 20:28, 20:28])
        self.assertEqual(score[..., 20:28, 20:28].max().item(), 0.0)
        self.assertTrue(valid[..., 0, 0].item() and not hole[..., 0, 0].item())


if __name__ == "__main__":
    unittest.main()
