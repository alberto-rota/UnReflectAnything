import unittest

import torch

from dataset.wrappers import DATASET_DEFAULTS
from highlight_render import HighlightRender
from utilities import surgical_highlights as sh
from utilities.config import load_and_process_config
from utilities.highlight_schedule import build_render_kwargs
from utilities.material_prior import DMS46_CLASSES


class StubPrior:
    """Stands in for the DMS46 segmenter: everyday classes on tissue."""

    def __init__(self, probs):
        self.probs = probs

    def __call__(self, rgb, native=False):
        return self.probs[: rgb.shape[0]].to(rgb.device)


def scope_image(b=2, h=96, w=96):
    """Reddish wet tissue in a circular field of view, black outside, text on the border."""
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    inside = (yy.square() + xx.square()) < 0.85**2
    rgb = torch.stack((0.6 + 0.1 * xx, 0.25 + 0.05 * yy, 0.2 + 0 * xx), 0)
    rgb = rgb + 0.02 * torch.randn(3, h, w, generator=torch.Generator().manual_seed(0))
    rgb = torch.where(inside, rgb, torch.zeros_like(rgb)).clamp(0, 1)
    rgb[:, 2:5, 2:30] = 1.0  # overlay text on the black border
    return rgb.expand(b, -1, -1, -1).clone(), inside


class SurgicalHighlightTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.b, self.h, self.w = 2, 96, 96
        self.rgb, self.inside = scope_image(self.b, self.h, self.w)
        self.renderer = HighlightRender.__new__(HighlightRender)
        torch.nn.Module.__init__(self.renderer)
        self.renderer.n_rel, self.renderer.F0 = 1.5, 0.4
        # A dome facing the scope: normals tilt outwards from the centre.
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, self.h), torch.linspace(-1, 1, self.w), indexing="ij")
        self.depth = (2.0 + 0.3 * (xx.square() + yy.square())).expand(self.b, 1, -1, -1).clone()
        n = torch.stack((0.5 * xx, 0.5 * yy, -torch.ones_like(xx)), 0)
        self.normal = torch.nn.functional.normalize(n, dim=0).expand(self.b, -1, -1, -1).clone()
        self.k = torch.tensor([[80.0, 0.0, 47.5], [0.0, 80.0, 47.5], [0.0, 0.0, 1.0]]).repeat(self.b, 1, 1)
        probs = torch.zeros(self.b, len(DMS46_CLASSES), self.h, self.w)
        probs[:, DMS46_CLASSES.index("food")] = 1  # what DMS46 calls tissue
        self.renderer.material_prior = lambda path, device: StubPrior(probs)

    def render(self, surgical, seed=0, **options):
        torch.manual_seed(seed)
        return self.renderer(
            self.rgb,
            geometry=(self.depth, self.normal, self.k),
            rendering_model="ggx_material",
            num_lights=[1, 4],
            return_dataset_highlights=False,
            surgical=surgical,
            surgical_options=options or None,
        )

    def test_scope_border_and_overlay_are_outside_the_view(self):
        fov = sh.endoscope_fov(self.rgb)
        self.assertEqual(float(fov[:, 0, 2:5, 2:30].amax()), 0.0)  # text
        self.assertEqual(float(fov[:, 0, :2, :].amax()), 0.0)  # border
        # A few-pixel rim is trimmed on purpose (vignetting ring, JPEG ringing).
        core = torch.nn.functional.avg_pool2d(self.inside[None, None].float(), 9, 1, 4)[0, 0] > 0.999
        self.assertEqual(float(fov[:, 0][:, core].amin()), 1.0)

    def test_surgical_rows_get_one_headlight_inside_the_view(self):
        out = self.render(torch.ones(self.b, dtype=torch.bool), EXPOSURE=8.0)
        self.assertTrue(bool(out["has_highlight"].all()))
        self.assertEqual(out["n_lights"].tolist(), [1] * self.b)
        change = (out["rgb_highlighted"] - self.rgb).abs().amax(1)
        self.assertGreater(float(change.amax()), 0.2)
        border = ~torch.nn.functional.max_pool2d(self.inside[None, None].float(), 9, 1, 4)[0, 0].bool()
        self.assertLess(float(change[:, border].amax()), 1e-3)
        # The light sits next to the lens: |offset| <= LIGHT_OFFSET x mean depth.
        self.assertLess(float(out["light_pos"].norm(dim=1).amax()), 0.15 * 2.3 + 1e-3)

    def test_tissue_is_glossy_even_though_dms46_calls_it_food(self):
        # Lighting gate off: this checks the material decision only.
        out = self.render(torch.ones(self.b, dtype=torch.bool), WET_COVERAGE=1.0, LIT_LEVEL=[0.0, 0.01], LIT_POWER=0.0)
        sw = out["spec_weight"][:, 0]
        core = torch.nn.functional.avg_pool2d(self.inside[None, None].float(), 15, 1, 7)[0, 0] > 0.999
        self.assertGreater(float(sw[:, core].mean()), 0.8)  # x shape confidence (noise reads as faint albedo edges)
        self.assertEqual(float(out["metallic"].amax()), 0.0)

    def test_mixed_batch_keeps_everyday_rows_unchanged(self):
        # No surgical rows: identical to not passing the flag at all.
        everyday = self.render(None, seed=3)
        none = self.render(torch.zeros(self.b, dtype=torch.bool), seed=3)
        torch.testing.assert_close(none["rgb_highlighted"], everyday["rgb_highlighted"], atol=0, rtol=0)
        # Mixed: the everyday group renders first, from the same RNG state, so
        # its row equals rendering it alone; the surgical row gets one light.
        mixed = self.render(torch.tensor([False, True]), seed=3)
        torch.manual_seed(3)
        alone = self.renderer(
            self.rgb[:1], geometry=(self.depth[:1], self.normal[:1], self.k[:1]),
            rendering_model="ggx_material", num_lights=[1, 4], return_dataset_highlights=False,
        )  # fmt: skip
        torch.testing.assert_close(mixed["rgb_highlighted"][:1], alone["rgb_highlighted"], atol=0, rtol=0)
        for key in ("rgb_highlighted", "highlight", "spec_weight", "n_lights", "light_pos"):
            self.assertEqual(mixed[key].shape, everyday[key].shape, key)
        self.assertEqual(int(mixed["n_lights"][1]), 1)

    def test_frozen_eval_scalar_options_render(self):
        # VAL_PBR_SURGICAL / VAL_PBR_MATERIALS pin ranges to scalars.
        pinned = dict(EXPOSURE=8.0, SHADE_SIGMA=1.5, SHADE_GAIN=1.8, BLOOM_SIGMA=3.0, BLOOM_STRENGTH=0.03, MAX_VISIBLE_AREA=0.05)
        out = self.render(torch.ones(self.b, dtype=torch.bool), **pinned)
        self.assertTrue(bool(torch.isfinite(out["rgb_highlighted"]).all()))
        torch.manual_seed(0)
        out = self.renderer(
            self.rgb, geometry=(self.depth, self.normal, self.k), rendering_model="ggx_material", num_lights=2,
            return_dataset_highlights=False, material_options=dict(EXPOSURE=6.0, BLOOM_SIGMA=3.0, BLOOM_STRENGTH=0.03),
        )  # fmt: skip
        self.assertTrue(bool(torch.isfinite(out["rgb_highlighted"]).all()))

    def test_shading_normals_face_the_scope_at_the_brightest_tissue(self):
        # A Lambertian dome lit from the camera: brightest at the centre.
        h = w = 96
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
        cos = (1 - 0.8 * (xx.square() + yy.square())).clamp(0.05, 1)
        rgb = torch.stack((0.7 * cos, 0.3 * cos, 0.25 * cos), 0)[None]
        view = torch.tensor([0.0, 0.0, -1.0]).view(1, 3, 1, 1).expand(1, 3, h, w)
        one = torch.ones(1)
        n, conf = sh.shading_normals(rgb, torch.ones(1, 1, h, w), view, one, one * 40, one, 1.0)
        facing = (n * view).sum(1)[0]
        self.assertGreater(float(facing[44:52, 44:52].mean()), 0.97)
        self.assertLess(float(facing[48, 8]), float(facing[48, 30]))
        # Off-centre normals tilt outwards (towards decreasing shading).
        self.assertGreater(float(n[0, 0, 48, 80]), 0.1)
        self.assertLess(float(n[0, 0, 48, 16]), -0.1)
        self.assertGreater(float(conf.amin()), 0.99)

    def test_isoline_smoothing_keeps_ridges_sharp_across_and_uniform_along(self):
        # A vertical ridge whose crest wobbles (noise along it).
        h = w = 64
        xx = torch.linspace(-1, 1, w).view(1, 1, 1, w).expand(1, 1, h, w)
        ridge = torch.exp(-xx.square() / 0.02)
        noisy = ridge * (1 + 0.2 * torch.randn(1, 1, h, 1, generator=torch.Generator().manual_seed(0)))
        out = sh.smooth_along_isolines(noisy, torch.tensor([6.0]), 1.0)
        crest = slice(31, 33)
        self.assertLess(float(out[0, 0, 8:-8, crest].std()), 0.5 * float(noisy[0, 0, 8:-8, crest].std()))
        # The cross profile keeps its width: nothing leaks sideways.
        torch.testing.assert_close(out[0, 0, 8:-8, 2:8], noisy[0, 0, 8:-8, 2:8], atol=1e-2, rtol=0)

    def test_saturated_pale_tissue_has_no_shape_confidence(self):
        rgb = torch.zeros(1, 3, 64, 64)
        rgb[:, 0], rgb[:, 1], rgb[:, 2] = 0.98, 0.9, 0.8  # red clipped, pale
        rgb[..., 32:] = torch.tensor([0.7, 0.3, 0.25]).view(1, 3, 1, 1)
        view = torch.tensor([0.0, 0.0, -1.0]).view(1, 3, 1, 1).expand(1, 3, 64, 64)
        one = torch.ones(1)
        _, conf = sh.shading_normals(rgb, torch.ones(1, 1, 64, 64), view, one, one * 20, one, 1.0)
        self.assertLess(float(conf[..., :, :20].amax()), 0.05)
        self.assertGreater(float(conf[..., :, 44:].amin()), 0.99)

    def test_concentration_keeps_the_peak_and_caps_the_footprint(self):
        # Odd grid: the peak pixel sits exactly at the level.
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 65), torch.linspace(-1, 1, 65), indexing="ij")
        rad = torch.exp(-(xx.square() + yy.square()) / 0.02)[None, None].expand(1, 3, -1, -1) * 10.0
        level, area = torch.tensor([10.0]), torch.tensor([0.01])
        g = sh.concentration_power(rad, level, area, 0.1)
        self.assertGreater(float(g), 0.0)
        out, _ = sh.concentrate(rad, rad.clone(), level, g)
        torch.testing.assert_close(out.amax(), rad.amax(), rtol=1e-4, atol=1e-4)
        visible = (out[:, 1] > 0.1).float().mean()
        self.assertLessEqual(float(visible), 0.012)
        # Already small enough: untouched.
        self.assertEqual(float(sh.concentration_power(rad, level, torch.tensor([0.9]), 0.1)), 0.0)

    def test_surgical_datasets_are_flagged(self):
        for name in ("CHOLECSEG8K", "HAMLYN", "ENDOVIS18", "HYPERKVASIR", "C3VD", "SCARED", "CHOLEC80"):
            self.assertTrue(DATASET_DEFAULTS[name].get("SURGICAL"), name)
        for name in ("COCO", "HYPERSIM", "SCANNET"):
            self.assertFalse(DATASET_DEFAULTS[name].get("SURGICAL", False), name)

    def test_config_wires_surgical_options(self):
        cfg = load_and_process_config("config/train_v2_material_highlights_r3_surgical.yaml")
        self.assertIn("HYPERKVASIR", cfg.DATASETS)
        self.assertIn("COCO", cfg.DATASETS)  # merged, not replaced
        kw, _, _ = build_render_kwargs(cfg, 99, True, 0)
        self.assertEqual(kw["surgical_options"]["EXPOSURE"], [2.0, 30.0])
        cfg.FREEZE_VAL_HIGHLIGHTS = True
        kw, frozen, _ = build_render_kwargs(cfg, 99, False, 0)
        self.assertTrue(frozen)
        self.assertEqual(kw["surgical_options"]["EXPOSURE"], 8.0)


if __name__ == "__main__":
    unittest.main()
