import unittest

import torch

from highlight_render import HighlightRender
from utilities import material_highlights as mh
from utilities.config import load_and_process_config
from utilities.highlight_schedule import build_render_kwargs
from utilities.material_prior import (
    DMS46_CLASSES,
    MATERIAL_BRDF,
    fill_transparent,
    sample_material_maps,
)
from utilities.specular_rendering import render_specular


def one_hot(name, b, h, w):
    probs = torch.zeros(b, len(DMS46_CLASSES), h, w)
    probs[:, DMS46_CLASSES.index(name)] = 1
    return probs


class StubPrior:
    """Stands in for the DMS46 segmenter: returns fixed class probabilities."""

    def __init__(self, probs):
        self.probs = probs

    def __call__(self, rgb, native=False):
        return self.probs.to(rgb.device)


class MaterialHighlightTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.b, self.h, self.w = 2, 64, 80
        self.renderer = HighlightRender.__new__(HighlightRender)
        torch.nn.Module.__init__(self.renderer)
        self.renderer.n_rel, self.renderer.F0 = 1.5, 0.4
        self.rgb = torch.full((self.b, 3, self.h, self.w), 0.3)
        # Tilted plane facing the camera (OpenCV: normal z < 0 faces the camera).
        self.depth = torch.ones(self.b, 1, self.h, self.w) * torch.linspace(
            2.0, 3.0, self.w
        ).view(1, 1, 1, -1)
        self.normal = torch.zeros_like(self.rgb)
        self.normal[:, 0], self.normal[:, 2] = -0.3, -0.95
        self.normal = torch.nn.functional.normalize(self.normal, dim=1)
        self.k = torch.tensor(
            [[60.0, 0.0, 39.5], [0.0, 60.0, 31.5], [0.0, 0.0, 1.0]]
        ).repeat(self.b, 1, 1)

    def render(self, probs, **options):
        self.renderer.material_prior = lambda path, device: StubPrior(probs)
        return self.renderer(
            self.rgb,
            geometry=(self.depth, self.normal, self.k),
            rendering_model="ggx_material",
            num_lights=1,
            return_dataset_highlights=False,
            material_options=options or None,
        )

    def test_material_table_covers_every_class(self):
        self.assertEqual(set(MATERIAL_BRDF), set(DMS46_CLASSES))
        for name, (p, rough, f0, _) in MATERIAL_BRDF.items():
            self.assertTrue(0 <= p <= 1, name)
            self.assertLessEqual(rough[0], rough[1], name)
            self.assertLessEqual(f0[0], f0[1], name)

    def test_matte_materials_never_get_highlights(self):
        for name in ("stone", "fur", "foliage", "fabric", "sky"):
            out = self.render(one_hot(name, self.b, self.h, self.w))
            torch.testing.assert_close(out["rgb_highlighted"], self.rgb, atol=0, rtol=0)
            self.assertFalse(bool(out["has_highlight"].any()), name)
            self.assertEqual(int(out["n_lights"].sum()), 0)

    def test_glossy_material_gets_a_visible_capped_highlight(self):
        out = self.render(
            one_hot("ceramic", self.b, self.h, self.w),
            GLOSS_SCALE=10.0,  # always glossy
            MAX_VISIBLE_AREA=0.05,
            EXPOSURE=8.0,
        )
        self.assertTrue(bool(out["has_highlight"].all()))
        self.assertGreater(float(out["highlight"].amax()), 0.2)
        lum = (out["specular_radiance"] * torch.tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)).sum(1)
        visible = (lum > mh.DEFAULT_MATERIAL_OPTIONS["VISIBLE_LEVEL"]).float().mean((1, 2))
        self.assertTrue(bool((visible <= 0.05 + 0.02).all()), visible)
        self.assertTrue(bool((out["rgb_highlighted"] >= self.rgb - 1e-6).all()))

    def test_half_glossy_image_lights_only_the_glossy_half(self):
        probs = one_hot("stone", self.b, self.h, self.w)
        probs[..., self.w // 2 :] = one_hot("metal", self.b, self.h, self.w // 2)
        # No lens glare: it legitimately spreads light past material borders.
        out = self.render(probs, GLOSS_SCALE=10.0, GUIDED_RADIUS=0, MASK_OPENING=0, BLOOM_STRENGTH=0)
        change = (out["rgb_highlighted"] - self.rgb).abs().amax(1)
        self.assertEqual(float(change[..., : self.w // 2 - 2].amax()), 0.0)
        self.assertGreater(float(change[..., self.w // 2 :].amax()), 0.0)

    def test_seen_through_holes_in_a_pane_become_glass(self):
        probs = one_hot("glass", 1, 64, 64)
        probs[..., 24:36, 24:36] = 0
        probs[:, DMS46_CLASSES.index("food"), 24:36, 24:36] = 1  # a fish behind the glass
        probs[..., 52:, :] = 0
        probs[:, DMS46_CLASSES.index("fabric"), 52:, :] = 1  # someone in front, reaching the border
        maps = sample_material_maps(probs, gloss_scale=10.0)
        pane, filled = fill_transparent(maps, probs, max_hole=0.1)
        self.assertTrue(bool((filled[..., 26:34, 26:34] > 0.5).all()))
        self.assertEqual(float(filled[..., 54:, :].amax()), 0.0)
        self.assertTrue(bool((maps["spec_weight"][..., 26:34, 26:34] > 0.5).all()))

    def test_kernel_defaults_unchanged_by_optional_maps(self):
        points = torch.randn(1, 3, 16, 16) * 0.1 + torch.tensor([0, 0, 2.0]).view(1, 3, 1, 1)
        normals = torch.nn.functional.normalize(torch.randn(1, 3, 16, 16) - torch.tensor([0, 0, 2.0]).view(1, 3, 1, 1), dim=1)
        depth = points[:, 2:3]
        k = torch.eye(3)[None]
        lights = [(torch.tensor([[0.2, -0.1, 0.0]]), torch.ones(1), torch.ones(1, 3))]
        kw = dict(roughness=0.2, light_radius=0.05, material_variation=0.0)
        a = render_specular(points, normals, depth, k, lights, **kw)
        b = render_specular(
            points, normals, depth, k, lights, **kw,
            spec_weight=torch.ones_like(depth),
            specular_color=torch.ones_like(points),
            max_normal_variance=0.25,
        )  # fmt: skip
        for x, y in zip(a[:2], b[:2]):
            torch.testing.assert_close(x, y, atol=0, rtol=0)

    def test_config_wires_material_options(self):
        cfg = load_and_process_config("config/train_v2_material_highlights_r3.yaml")
        kw, _, _ = build_render_kwargs(cfg, 99, True, 0)
        self.assertEqual(kw["rendering_model"], "ggx_material")
        self.assertEqual(kw["material_options"]["EXPOSURE"], [0.2, 40.0])
        cfg.FREEZE_VAL_HIGHLIGHTS = True
        kw, frozen, _ = build_render_kwargs(cfg, 99, False, 0)
        self.assertTrue(frozen)
        self.assertEqual(kw["material_options"]["EXPOSURE"], 6.0)
        self.assertEqual(kw["num_lights"], 2)


if __name__ == "__main__":
    unittest.main()


def test_gloss_probability_separates_matte_from_glossy():
    import torch

    from utilities.material_prior import DMS46_CLASSES, gloss_probability

    probs = torch.zeros(1, len(DMS46_CLASSES), 1, 2)
    probs[0, DMS46_CLASSES.index("fabric"), 0, 0] = 1
    probs[0, DMS46_CLASSES.index("glass"), 0, 1] = 1
    g = gloss_probability(probs)[0, 0, 0]
    assert g[0] < 0.1 and g[1] > 0.9


def test_sample_targets_ignores_non_finite_scores():
    score = torch.zeros(3, 1, 4, 4)
    score[0, 0, 1, 2] = 1.0
    score[0, 0, 0, 0] = float("nan")
    score[1] = float("nan")
    score[2, 0, 3, 3] = float("inf")
    score[2, 0, 2, 2] = -1.0
    idx = mh.sample_targets(score)
    assert idx[0] == 6
    assert (idx >= 0).all() and (idx < 16).all()
